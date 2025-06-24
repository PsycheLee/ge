/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <condition_variable>
#include <mutex>
#include <future>
#include "graph/ge_context.h"
#include "graph/load/model_manager/model_manager.h"
#include "init/gelib.h"

#include <unistd.h>
#include <sys/wait.h>
#include <iostream>
#include <cstdlib> // for EXIT_SUCCESS, EXIT_FAILURE

#include "external/graph/operator_reg.h"

#include "external/ge/ge_api.h"
#include "graph/utils/tensor_adapter.h"
#include "init_ge.h"
#include "utils/graph_factory.h"
#include "depends/runtime/src/runtime_stub.h"
#include "depends/mmpa/src/mmpa_stub.h"

#include "pne/npu/npu_process_node_engine.h"

#include "graph/utils/tensor_utils.h"
#include "mmpa/mmpa_api.h"
#include "depends/profiler/src/profiling_test_util.h"
#include "register/register_custom_pass.h"
#include "stub/gert_runtime_stub.h"
#include "st/testcase/common_setup.h"

#include <toolchain/log_types.h>
using namespace ge;

namespace {
bool GuardCheckHitFunc(gert::Tensor **tensors, size_t num_tensors, char_t *reason, size_t reason_size)
{
  return true;
}

const std::string cache_dir = "./build_cache_dir";
const char_t *const logprefix_MultiProcess = "[multiprocess]";

class MockMmpaSliceGuardHit : public ge::MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name).find("/proc/self/fd/") != std::string::npos) {
      return static_cast<void*>(0x8888);
    }
    return dlopen(file_name, mode);
  }

  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "GuardCheckFunc") {
      return static_cast<void*>(&GuardCheckHitFunc);
    }
    return dlsym(handle, func_name);
  }

  int32_t DlClose(void *handle) override {
    if (handle == static_cast<void*>(0x8888)) {
      return 0;
    }
    return dlclose(handle);
  }
};
}  // namespace


void DeleteDirectory(const std::string &dir_path) {
  if (mmAccess(dir_path.c_str()) == EN_OK) { // construct the root dir for the user_graph
    system(("rm -rf " + dir_path).c_str());
  }
}

void GenDirectory(const std::string &dir_path) {
  if (mmAccess(dir_path.c_str()) != EN_OK) { // construct the root dir for the user_graph
    system(("mkdir -p " + dir_path).c_str());
  }
}

class CompiledModelCacheTest : public testing::Test {
protected:
  void SetUp() {
    map<string, string> options;
    Status ret = ge::GELib::Initialize(options);
    EXPECT_EQ(ret, SUCCESS);

    CommonSetupUtil::CommonSetup();
    VarManager::Instance(0)->Init(0, 0, 0, 0);
    GetThreadLocalContext().SetSessionOption({});
    GetThreadLocalContext().SetGraphOption({});

    // 开启自动融合、编译guard so 所需的环境变量
    mmSetEnv("EXPERIMENTAL_ENABLE_SLICE_SCHEDULER", "1", 1); // 开启断图调度
    // mmSetEnv("EXPERIMENTAL_ENABLE_AUTOFUSE", "1", 1); // 开启自动融合

    runtime_stub_.GetSlogStub().SetLevel(DLOG_DEBUG);
    runtime_stub_.GetSlogStub().Clear();
    runtime_stub_.GetKernelStub().StubTiling();
    RuntimeStub::Install(nullptr); // gert的rts stub不能在多线程环境下工作，因此使用默认rts stub
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaSliceGuardHit>());
    DeleteDirectory(cache_dir);
    GenDirectory(cache_dir);
  }

  void TearDown() {
      VarManager::Instance(0)->Destory();
      unsetenv("EXPERIMENTAL_ENABLE_AUTOFUSE");
      unsetenv("EXPERIMENTAL_ENABLE_SLICE_SCHEDULER");

      runtime_stub_.GetSlogStub().Clear();
      MmpaStub::GetInstance().Reset();
  }
  gert::GertRuntimeStub runtime_stub_;
};

namespace {
Tensor CreateTensor(const TensorDesc &tensor_desc) {
    int64_t tensor_size = -1;
    TensorUtils::GetTensorSizeInBytes(TensorAdapter::TensorDesc2GeTensorDesc(tensor_desc), tensor_size);
    std::vector<uint8_t> tensor_buffer(tensor_size);
    Tensor tensor(tensor_desc);
    tensor.SetData(std::move(tensor_buffer));
    return tensor;
}

Tensor CreateTensor(const std::vector<int64_t> &dims, Format format = FORMAT_ND, DataType data_type = DT_FLOAT) {
    auto tensor_desc = TensorDesc(Shape(dims), format, data_type);
    tensor_desc.SetOriginShape(Shape(dims));
    tensor_desc.SetOriginFormat(format);
    return CreateTensor(tensor_desc);
}

Status RunGraphAsync(Session &session, uint32_t graph_id, const std::vector<Tensor> &inputs, std::vector<Tensor> &outputs) {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    Status ret = SUCCESS;
    RunAsyncCallback callback = [&](Status status, std::vector<ge::Tensor> &output_tensors) {
        std::unique_lock<std::mutex> lk(mu);
        ret = status;
        outputs = std::move(output_tensors);
        done = true;
        std::cout << "callback" << std::endl;
        lk.unlock();
        cv.notify_one();
    };

    auto run_ret = session.RunGraphAsync(graph_id, inputs, callback);
    if (run_ret != SUCCESS) {
      return run_ret;
    }
    std::cout << "run success" << std::endl;

    std::unique_lock<std::mutex> lk(mu);
    if (!cv.wait_for
         (lk, std::chrono::seconds(15), [&]() { return done; })) {
        std::cout << "Wait failure" << std::endl;
        return FAILED;
    }
    std::cout << "finish wait" << std::endl;
    return ret;
}

bool CheckLogExist(gert::GertRuntimeStub &runtime_stub, const std::vector<std::string> &expect_log_list) {
  for(auto &log : expect_log_list) {
    std::cout << log << std::endl;
    EXPECT_NE(runtime_stub.GetSlogStub().FindLog(-1, log.c_str()), -1);
  }
  return true;
}

template <typename Func, typename... Args>
using invoke_result = typename std::result_of<Func(Args...)>::type;

template <typename Func, typename... Args>
std::map<int, invoke_result<Func, Args...>> ConcurrentProcess(Func&& func, int thread_nums, Args&&... args) {
  using ResultType = invoke_result<Func, Args...>;
  std::map<int, std::future<ResultType>> futureMap;

  for (int i = 0; i < thread_nums; ++i) {
    futureMap.insert(std::make_pair(i,std::async(std::launch::async, std::bind(func, std::forward<Args>(args)...))));
  }
  std::map<int, ResultType> resultMap;
  for (auto& entry : futureMap) {
    ResultType result = entry.second.get();
    resultMap.insert(std::make_pair(entry.first, result));
  }
  return resultMap;
}

Status EXPECT_AddGraph(std::mutex &mutex, Session &session, GraphId graph_id, Graph &recover_ir_graph, std::map<AscendString, AscendString> &graph_options) {
  std::lock_guard<std::mutex> lock(mutex);
  GELOGT(TRACE_RUNNING, "Thread %d AddGraph start session addr is %d", std::this_thread::get_id(), &session);
  Status ret = session.AddGraph(graph_id, recover_ir_graph, graph_options);
  EXPECT_EQ(ret, SUCCESS);
  GELOGT(TRACE_RUNNING, "Thread %d AddGraph end", std::this_thread::get_id());
  return ret;
}
std::vector<Tensor> EXPECT_RunGraphAsync_withStatus(std::mutex &mutex, Session &session, GraphId graph_id, const std::vector<Tensor> &inputs, Status expectStatus) {
  std::lock_guard<std::mutex> lock(mutex);
  GELOGT(TRACE_RUNNING, "Thread %d RunGraphAsync start session addr is %d", std::this_thread::get_id(), &session);
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Status ret = SUCCESS;
  std::vector<Tensor> outputs;
  RunAsyncCallback callback = [&](Status status, std::vector<ge::Tensor> &output_tensors) {
    std::unique_lock<std::mutex> lk(mu);
    ret = status;
    outputs = output_tensors;
    done = true;
    cv.notify_all();
  };

  ret = session.RunGraphAsync(graph_id, inputs, callback);
  if (ret == SUCCESS) {
    std::unique_lock<std::mutex> lk(mu);
    if (!cv.wait_for(lk, std::chrono::seconds(15), [&]() { return done; })) {
      ret = FAILED;
    }
  }
  EXPECT_EQ(ret, expectStatus);
  GELOGT(TRACE_RUNNING, "Thread %d RunGraphAsync end", std::this_thread::get_id());
  return outputs;
}

std::vector<Tensor> EXPECT_RunGraphAsync(std::mutex &mutex, Session &session, GraphId graph_id, const std::vector<Tensor> &inputs) {
  return EXPECT_RunGraphAsync_withStatus(mutex, session, graph_id, inputs, SUCCESS);
}


}  // namespace

/*
┌────────┐  (0,0)   ┌────────┐  (0,0)   ┌────────┐  (0,0)   ┌─────────┐  (0,0)   ┌─────────────┐
│ _arg_0 │ ───────> │  add   │ ───────> │ unique │ ───────> │   mul   │ ───────> │ Node_Output │
└────────┘          └────────┘          └────────┘          └─────────┘          └─────────────┘
                      ∧                                       ∧
                      │ (0,1)                                 │ (0,1)
                      │                                       │
                    ┌────────┐                              ┌─────────┐
                    │ _arg_1 │                              │ const_0 │
                    └────────┘                              └─────────┘

*/
TEST_F(CompiledModelCacheTest, SingleGraph_SingleInstance) {
    auto recover_ir_graph = GraphFactory::BuildDynamicInputGraph();
    GraphId graph_id = 4;
    std::map<AscendString, AscendString> session_options;
    std::map<AscendString, AscendString> graph_options;
    graph_options["ge.graph_compiler_cache_dir"] = AscendString(cache_dir.c_str());
    graph_options["ge.graph_key"] = AscendString(("graph_key" + std::to_string(graph_id)).c_str());
    runtime_stub_.GetSlogStub().SetLevel(DLOG_DEBUG);
    runtime_stub_.GetSlogStub().Clear();

    Session session(session_options);

    EXPECT_EQ(session.AddGraph(graph_id, recover_ir_graph, graph_options), SUCCESS);

    std::vector<Tensor> inputs;
    inputs.emplace_back(CreateTensor({16}));
    inputs.emplace_back(CreateTensor({16}));
    std::vector<Tensor> outputs;
    EXPECT_EQ(session.BuildGraph(graph_id, inputs), SUCCESS);

    EXPECT_EQ(RunGraphAsync(session, graph_id, inputs, outputs), SUCCESS);

    std::vector<std::string> expect_log_list = {
          "GetRemainingNodes completed. infer size:5, uninfer size:2",
          "Start to compile GEP[0] for EP[0]",
          "ExecuteGraphWithStreamAsync GEP[ins_id:0] of EP[0] USER_GRAPH[4]",
          "GetRemainingNodes completed. infer size:4, uninfer size:0",
          "Start to compile GEP[1] for EP[1]",
          "ExecuteGraphWithStreamAsync GEP[ins_id:1] of EP[1] USER_GRAPH[4]"
    };
    CheckLogExist(runtime_stub_, expect_log_list);
    runtime_stub_.GetSlogStub().Clear();

     // tests guard cache hit
      EXPECT_EQ(RunGraphAsync(session, graph_id, inputs, outputs), SUCCESS);
      std::vector<std::string> expect_log_list1 = {
          "ExecuteGraphWithStreamAsync GEP[ins_id:0] of EP[0] USER_GRAPH[4]",
          "ExecuteGraphWithStreamAsync GEP[ins_id:1] of EP[1] USER_GRAPH[4]"
      };
      std::vector<std::string> unexpect_log_list1 = {
          "Start to compile GEP",
          "GetRemainingNodes completed"
      };
      CheckLogExist(runtime_stub_, expect_log_list1);
      // CheckLogNotExist(runtime_stub_, unexpect_log_list1);
    runtime_stub_.GetSlogStub().Clear();

    // todo tests guard cache miss
    runtime_stub_.GetSlogStub().SetLevel(DLOG_ERROR);
    session.RemoveGraph(graph_id);

    runtime_stub_.GetSlogStub().Clear();
}

class SliceSchedulerTestHelper {
 public:
  /* session Options */
  std::map<AscendString, AscendString> session_options;

  /* graph Options */
  std::map<AscendString, AscendString> graph_options;

  /* graph inputs */
  std::vector<Tensor> inputs;

  GraphId graph_id = 9;

  /* expect cmc's save cache log */
  std::vector<std::string> expect_savecache_log_list = {
      "SaveCache:Generated directory: ./build_cache_dir/jit/slicing_hierarchy/graph_key9/",
      "SaveExecutionPoint:Generated directory: ./build_cache_dir/jit/slicing_hierarchy/graph_key9/0/",
      "SaveExecutionPoint:Saved slice_graph.pb to dir: "
      "./build_cache_dir/jit/slicing_hierarchy/graph_key9/0/slice_graph.pb",
      "SaveExecutionPoint:Saved rem_graph.pb to dir: ./build_cache_dir/jit/slicing_hierarchy/graph_key9/0/rem_graph.pb",
      "SaveGuardExecutionPoint:Generated directory: ./build_cache_dir/jit/slicing_hierarchy/graph_key9/0/",
      "SaveGEPListToFile:Write new gep_list.json file in: "
      "./build_cache_dir/jit/slicing_hierarchy/graph_key9/0/gep_list.json",
      "SaveGuardExecutionPoint:Saved gep_list.json file for slice graph id 0",
      "SaveCache:Compiled model cache store success"};

  std::vector<std::string> expect_ExecuteGraph_log_list = {
      "ExecuteGraphWithStreamAsync GEP[ins_id:0] of EP[0] USER_GRAPH[9]",
      "ExecuteGraphWithStreamAsync GEP[ins_id:1] of EP[1] USER_GRAPH[9]"};

  /* expect cmc's restore cache log */
  std::vector<std::string> expect_restorecache_log_list = {
    "Slice graph 0 restoration success.",
    "Slice graph 1 restoration success.",
    "Compiled model cache restoration success, user_graph_id[9].",
  };

  std::vector<std::string> unexpect_restorecache_BuildGraph_log_list = {
      "Build model successfully, graph id = 0, graph_name = Sliced_Graph",
      "Build model successfully, graph id = 1, graph_name = Remaining_Graph"
  };

  std::vector<std::string> expect_restorecache_ExecuteGraph_log_list = {
    "RunGraphAsync:RunGraphAsync finished in Session, graph_id: 9",
    "ExecuteGraphWithStreamAsync GEP[ins_id:0] of EP[0] USER_GRAPH[9]",
    "ExecuteGraphWithStreamAsync GEP[ins_id:1] of EP[1] USER_GRAPH[9]"
  };

  SliceSchedulerTestHelper(GraphId graph_id, std::vector<Tensor> &inputs) : inputs(inputs) {
    sessionOptionsSetter(session_options);
    graphOptionsSetter(graph_options, graph_id);
  }

  void sessionOptionsSetter(std::map<AscendString, AscendString> &session_options) {
    session_options[OPTION_GRAPH_RUN_MODE] = "1";
    session_options[OPTION_EXEC_ENABLE_DUMP_DEBUG] = "1";
    session_options[OPTION_EXEC_DUMP_PATH] = "./";
    session_options[OPTION_EXEC_DUMP_DEBUG_MODE] = "aicore_overflow";
    session_options[VARIABLE_MEMORY_MAX_SIZE] = "12800";
    session_options[JIT_COMPILE.c_str()] = "1";
  }

  void graphOptionsSetter(std::map<AscendString, AscendString> &graph_options, GraphId graph_id) {
    graph_options["ge.graph_compiler_cache_dir"] = AscendString(cache_dir.c_str());
    graph_options["ge.graph_key"] = AscendString(("graph_key" + std::to_string(graph_id)).c_str());
  }

  void AssertConcurrentSaveCache(Graph ir_graph, SliceSchedulerTestHelper &helper, gert::GertRuntimeStub &runtime_stub_) {
    Session session(helper.session_options);
    GraphId graph_id = helper.graph_id;
    std::map<AscendString, AscendString> session_options = helper.session_options;
    std::map<AscendString, AscendString> graph_options = helper.graph_options;
    std::vector<Tensor> inputs = helper.inputs;

    // add graph
    std::mutex mtx;
    std::map<int, Status> addResultMap = ConcurrentProcess(EXPECT_AddGraph, 3, std::ref(mtx), std::ref(session),
                                                           graph_id, std::ref(ir_graph), std::ref(graph_options));
    // build graph
    EXPECT_EQ(session.BuildGraph(graph_id, inputs), SUCCESS);
    // run graph
    std::map<int, std::vector<Tensor>> resultMap =
        ConcurrentProcess(EXPECT_RunGraphAsync, 3, std::ref(mtx), std::ref(session), graph_id, inputs);

    // assert ExecuteGraph_log
    for (auto &log : expect_ExecuteGraph_log_list) {
      std::cout << log << std::endl;
      EXPECT_EQ(runtime_stub_.GetSlogStub().CountLog(-1, log.c_str()), 3);
    }

    session.RemoveGraph(graph_id);

    // assert savecache_log
    for (auto &log : expect_savecache_log_list) {
      std::cout << log << std::endl;
      EXPECT_NE(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }
  }

  void AssertConcurrentRestoreCache(Graph ir_graph, SliceSchedulerTestHelper &helper, gert::GertRuntimeStub &runtime_stub_) {
    Session session(helper.session_options);
    GraphId graph_id = helper.graph_id;
    std::map<AscendString, AscendString> session_options = helper.session_options;
    std::map<AscendString, AscendString> graph_options = helper.graph_options;
    std::vector<Tensor> inputs = helper.inputs;

    // add graph
    std::mutex mtx;
    std::map<int, Status> addResultMap = ConcurrentProcess(EXPECT_AddGraph, 3, std::ref(mtx), std::ref(session),
                                                           graph_id, std::ref(ir_graph), std::ref(graph_options));

    for(auto &log : expect_restorecache_log_list) {
      std::cout << log << std::endl;
      EXPECT_NE(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }

    // build graph
    EXPECT_EQ(session.BuildGraph(graph_id, inputs), SUCCESS);

    // Assert restore cache successed, call build graph do not actually build,
    // so build graph log must not be exist.
    for(auto &log : unexpect_restorecache_BuildGraph_log_list) {
      std::cout << log << std::endl;
      EXPECT_EQ(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }

    // run graph
    std::map<int, std::vector<Tensor>> resultMap =
        ConcurrentProcess(EXPECT_RunGraphAsync, 3, std::ref(mtx), std::ref(session), graph_id, inputs);

    for (auto &log : expect_restorecache_ExecuteGraph_log_list) {
      std::cout << log << std::endl;
      EXPECT_EQ(runtime_stub_.GetSlogStub().CountLog(-1, log.c_str()), 3);
    }
    session.RemoveGraph(graph_id);
  }

  void AssertSaveCache(Graph ir_graph, SliceSchedulerTestHelper &helper, gert::GertRuntimeStub &runtime_stub_) {
    Session session(helper.session_options);
    GraphId graph_id = helper.graph_id;
    std::map<AscendString, AscendString> session_options = helper.session_options;
    std::map<AscendString, AscendString> graph_options = helper.graph_options;
    std::vector<Tensor> inputs = helper.inputs;
    std::vector<Tensor> outputs;
    // add graph
    EXPECT_EQ(session.AddGraph(graph_id, ir_graph, graph_options), SUCCESS);
    // build graph
    EXPECT_EQ(session.BuildGraph(graph_id, inputs), SUCCESS);
    // run graph
    EXPECT_EQ(RunGraphAsync(session, graph_id, inputs, outputs), SUCCESS);

    for (auto &log : expect_ExecuteGraph_log_list) {
      std::cout << log << std::endl;
      EXPECT_NE(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }

    session.RemoveGraph(graph_id);

    for (auto &log : expect_savecache_log_list) {
      std::cout << log << std::endl;
      EXPECT_NE(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }
  }

  void AssertRestoreCache(Graph ir_graph, SliceSchedulerTestHelper &helper, gert::GertRuntimeStub &runtime_stub_) {
    Session session(helper.session_options);
    GraphId graph_id = helper.graph_id;
    std::map<AscendString, AscendString> session_options = helper.session_options;
    std::map<AscendString, AscendString> graph_options = helper.graph_options;
    std::vector<Tensor> inputs = helper.inputs;
    std::vector<Tensor> outputs;

    /* parent process restore cache. */
    EXPECT_EQ(session.AddGraph(graph_id, ir_graph, graph_options), SUCCESS);

    for(auto &log : expect_restorecache_log_list) {
      std::cout << log << std::endl;
      EXPECT_NE(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }

    // build graph
    EXPECT_EQ(session.BuildGraph(graph_id, inputs), SUCCESS);

    // Assert restore cache successed, call build graph do not actually build,
    // so build graph log must not be exist.
    for(auto &log : unexpect_restorecache_BuildGraph_log_list) {
      std::cout << log << std::endl;
      EXPECT_EQ(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }

    // run graph
    EXPECT_EQ(RunGraphAsync(session, graph_id, inputs, outputs), SUCCESS);

    for(auto &log : expect_restorecache_ExecuteGraph_log_list) {
      std::cout << log << std::endl;
      EXPECT_NE(runtime_stub_.GetSlogStub().FindLog(-1, log.c_str()), -1);
    }
    session.RemoveGraph(graph_id);
  }
};


/* test slice scheduler test for DynamicGraph by multiInstance with cache enabled.
   when compiled model cache enable, slice scheduler by multiInstance will be success.
   1, create session options
   2, set graph options with compiler cache config
   3, Add graph with 3 Concurrent
   4, Build Graph
   5, RunGraphAsync with 3 Concurrent
   6, CountLog expect 3 times
   7, Remove Graph
   8, expect Jit compiled cache
*/
TEST_F(CompiledModelCacheTest, TestSliceScheduler_ForDynamicGraph_MultiInstance_cacheEnabled) {
  auto ir_graph = GraphFactory::BuildDynamicInputGraph();

  std::vector<Tensor> inputs;
  inputs.emplace_back(CreateTensor({16}));
  inputs.emplace_back(CreateTensor({16}));

  SliceSchedulerTestHelper helper(9, inputs);
  helper.AssertConcurrentSaveCache(ir_graph, helper, runtime_stub_);

  runtime_stub_.GetSlogStub().Clear();
}

/* test slice scheduler test for DynamicGraph by SingleInstance with cache enabled.
   when compiled model cache enable, slice scheduler by SingleInstance, fork child process should save cache after
   Add/Run/Remove a usergraph, result will be sucdess; after child process end, parent process should restore cache when
   Add graph Jit Executor init.
   1, fork a process
   2, child process create options, Add/Build/Run Graph
   3, expect run graph
   4, remove graph, and expect save cache
   5, parent process start, Add graph and expect restore cache
   6, Build/Run Graph and expect fork and load graph
*/
TEST_F(CompiledModelCacheTest, TestSliceScheduler_ForDynamicGraph_MultiProcess_cacheEnabled) {
  /* fork process */
  pid_t pid = fork();
  ASSERT_NE(pid, -1) << logprefix_MultiProcess << "Fork failed";  // 断言fork成功
  GELOGI("%s fork process pid=%d", logprefix_MultiProcess, pid);

  if (pid == 0) {  // 子进程
    GELOGI("%s child save process, pid=%d", logprefix_MultiProcess, getpid());

    auto ir_graph = GraphFactory::BuildDynamicInputGraph();
    std::vector<Tensor> inputs;
    inputs.emplace_back(CreateTensor({16}));
    inputs.emplace_back(CreateTensor({16}));

    SliceSchedulerTestHelper helper(9, inputs);
    helper.AssertSaveCache(ir_graph, helper, runtime_stub_);

    runtime_stub_.GetSlogStub().Clear();

    _exit(EXIT_SUCCESS);  // 使用_exit以避免调用析构函数等清理操作，因为我们已经在一个新的进程中运行
  } else {                // 父进程
    GELOGI("%s parent Restore Process, pid=%d", logprefix_MultiProcess, getpid());
    int status;
    waitpid(pid, &status, 0);  // 等待子进程结束

    ASSERT_TRUE(WIFEXITED(status)) << logprefix_MultiProcess << " Child did not exit normally";  // 断言子进程正常退出
    ASSERT_EQ(WEXITSTATUS(status), EXIT_SUCCESS)
        << logprefix_MultiProcess << "Child exited with failure";  // 断言子进程退出状态为成功

    GELOGI("%s parent Restore Process start. pid=%d", logprefix_MultiProcess, getpid());

    auto ir_graph = GraphFactory::BuildDynamicInputGraph();
    std::vector<Tensor> inputs;
    inputs.emplace_back(CreateTensor({16}));
    inputs.emplace_back(CreateTensor({16}));

    SliceSchedulerTestHelper helper(9, inputs);
    helper.AssertRestoreCache(ir_graph, helper, runtime_stub_);

    // runtime_stub_.GetSlogStub().Clear();
  }
}

/* test slice scheduler test for DynamicGraph by MultiInstance with cache enabled.
   when compiled model cache enable, slice scheduler by MultiInstance, fork child process should save cache after
   concurrent Add/Run 3 times and remove usergraph, result will be success; after child process end, parent process should restore cache when
   Add graph Jit Executor init.
   1, fork a process
   2, child process create options, concurrent Add 3 times, Build, concurrent Run 3 times Graph
   3, expect run graph
   4, remove graph, and expect save cache
   5, parent process start, concurrent Add 3 times graph and expect restore cache
   6, Build and concurrent Run 3 times Graph and expect fork and load graph
*/
TEST_F(CompiledModelCacheTest, TestSliceScheduler_ForDynamicGraph_MultiProcess_MultiInstance_cacheEnabled) {
  /* fork process */
  pid_t pid = fork();
  ASSERT_NE(pid, -1) << logprefix_MultiProcess << "Fork failed";  // 断言fork成功
  GELOGI("%s fork process pid=%d", logprefix_MultiProcess, pid);

  if (pid == 0) {  // 子进程
    GELOGI("%s child save process, pid=%d", logprefix_MultiProcess, getpid());

    auto ir_graph = GraphFactory::BuildDynamicInputGraph();
    std::vector<Tensor> inputs;
    inputs.emplace_back(CreateTensor({16}));
    inputs.emplace_back(CreateTensor({16}));

    SliceSchedulerTestHelper helper(9, inputs);
    helper.AssertConcurrentSaveCache(ir_graph, helper, runtime_stub_);

    runtime_stub_.GetSlogStub().Clear();

    _exit(EXIT_SUCCESS);  // 使用_exit以避免调用析构函数等清理操作，因为我们已经在一个新的进程中运行
  } else {  // 父进程
    GELOGI("%s parent Restore Process, pid=%d", logprefix_MultiProcess, getpid());
    int status;
    waitpid(pid, &status, 0);  // 等待子进程结束

    ASSERT_TRUE(WIFEXITED(status)) << logprefix_MultiProcess << "Child did not exit normally";  // 断言子进程正常退出
    ASSERT_EQ(WEXITSTATUS(status), EXIT_SUCCESS) << logprefix_MultiProcess << "Child exited with failure";  // 断言子进程退出状态为成功

    GELOGI("%s parent Restore Process start. pid=%d", logprefix_MultiProcess, getpid());

    auto ir_graph = GraphFactory::BuildDynamicInputGraph();

    std::vector<Tensor> inputs;
    inputs.emplace_back(CreateTensor({16}));
    inputs.emplace_back(CreateTensor({16}));

    SliceSchedulerTestHelper helper(9, inputs);
    helper.AssertConcurrentRestoreCache(ir_graph, helper, runtime_stub_);

    runtime_stub_.GetSlogStub().Clear();
  }
}

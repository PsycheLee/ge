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
#include <fstream>
#include "nlohmann/json.hpp"
#include "depends/mmpa/src/mmpa_stub.h"
#include "st/stubs/utils/mock_execution_runtime.h"

#include "dflow/compiler/session/dflow_api.h"
#include "inc/graph/operator_factory_impl.h"
#include "depends/slog/src/slog_stub.h"
#include "common/ge_common/ge_types.h"
#include "graph/ge_local_context.h"
#include "register/optimization_option_registry.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "register/ops_kernel_builder_registry.h"
#include "stub/gert_runtime_stub.h"
#include "local_engine/engine/host_cpu_engine.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_running_env/fake_op.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "init/gelib.h"
#include "ge_running_env/include/ge_running_env/dir_env.h"
#include "init_ge.h"
#include "ge/ge_api.h" // 等GE提供真正的依赖接口

using namespace testing;
namespace dflow {
using ge::Operator;
using ge::GRAPH_SUCCESS;
using ge::SUCCESS;
using ge::FAILED;
using ge::PARAM_INVALID;
using ge::ComputeGraphPtr;
using ge::Node;
using ge::RunContext;
using ge::TensorDesc;

Status InitializeExecutionRuntimeStub(const std::map<std::string, std::string> &options) {
  auto stub = std::make_shared<ge::ExecutionRuntimeStub>();
  ge::ExecutionRuntime::SetExecutionRuntime(stub);
  return stub->Initialize(options);
}

static int32_t g_so_addr = 0;
static void* g_handle = &(g_so_addr);
class MockMmpaDeployer : public ge::MmpaStubApiGe {
  public:
  void *DlOpen(const char *file_name, int32_t mode) {
    if (std::string(file_name) == "libmodel_deployer.so") {
      return g_handle;
    }
    return dlopen(file_name, mode);
  }

  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "InitializeHeterogeneousRuntime") {
      return (void *) &(InitializeExecutionRuntimeStub);
    }
    return dlsym(handle, func_name);
  }

  int32_t DlClose(void *handle) override {
    if (handle == g_handle) {
      return 0;
    }
    return dlclose(handle);
  }

  int32_t RealPath(const CHAR *path, CHAR *realPath, INT32 realPathLen) override {
    strncpy(realPath, path, realPathLen);
    return 0;
  }
};
namespace {
void CreateEngineConfigJson() {
  GELOGI("Begin to create engine config json file.");
  std::string json_file_path = "plugin/nnengine/ge_config";
  std::string dir_path = ge::GetModelPath();
  GELOGI("Base path is %s.", dir_path.c_str());
  dir_path.append(json_file_path);
  std::string cmd = "mkdir -p " + dir_path;
  system(cmd.c_str());
  std::string file_path = dir_path + "/engine_conf.json";
  cmd = "rm -rf " + file_path;
  system(cmd.c_str());
  GELOGI("Begin to write into the config file: %s.", file_path.c_str());
  std::ofstream ofs(file_path, std::ios::out);
  EXPECT_EQ(!ofs, false);
  ofs << "{\n"
         "  \"schedule_units\" : [ {\n"
         "    \"id\" : \"TS_1\",\n"
         "    \"name\" : \"1980_hwts\",\n"
         "    \"ex_attrs\" : \"\",\n"
         "    \"cal_engines\" : [\n"
         "      {\"id\" : \"DNN_VM_GE_LOCAL\", \"name\" : \"GE_LOCAL\", \"independent\" : false, \"attch\" : true, \"skip_assign_stream\" : true },\n"
         "      {\"id\" : \"AIcoreEngine\", \"name\" : \"AICORE\", \"independent\" : false, \"attch\" : false, \"skip_assign_stream\" : false}\n"
         "    ]\n"
         "  } ]\n"
         "}";
  ofs.close();
  GELOGI("Json config file %s has been written.", file_path.c_str());
  std::string base_dir = ge::GetModelPath();
  auto pos = base_dir.find('/', 2);
  base_dir = base_dir.substr(0, pos);
  json_file_path = "/compiler/plugin/nnengine/ge_config";
  base_dir.append(json_file_path);
  cmd = "mkdir -p " + base_dir;
  system(cmd.c_str());
  cmd = "cp " + file_path + " " + base_dir;
  system(cmd.c_str());
}

ge::dflow::FlowGraph BuildFlowGraph() {
  std::string cmd = "mkdir -p temp; cd temp; touch libtest.so";
  (void) system(cmd.c_str());
  std::ofstream cmakefile("./temp/CMakeLists.txt");
  {
    cmakefile << "cmake_minimum_required(VERSION 3.5)\n";
    // Prevent cmake from testing the toolchain
    cmakefile << "set(CMAKE_C_COMPILER_FORCED TRUE)\n";
    cmakefile << "set(CMAKE_CXX_COMPILER_FORCED TRUE)\n";
    cmakefile << "project(test)\n";
    cmakefile << "set(BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})\n";
    cmakefile << "execute_process(\n";
    cmakefile << "\tCOMMAND cp ${BASE_DIR}/libtest.so ${RELEASE_DIR}\n";
    cmakefile << ")\n";
    cmakefile << "unset(CMAKE_C_COMPILER_FORCED)\n";
    cmakefile << "unset(CMAKE_CXX_COMPILER_FORCED)\n";
  }
  {
    auto &global_options_mutex = ge::GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = ge::GetMutableGlobalOptions();
    global_options[ge::OPTION_NUMA_CONFIG] =
        R"({"cluster":[{"cluster_nodes":[{"is_local":true, "item_list":[{"item_id":0}], "node_id":0, "node_type":"ATLAS300"}]}],"item_def":[{"aic_type":"[DAVINCI_V100:10]","item_type":"","memory":"[DDR:80GB]","resource_type":"Ascend"}],"node_def":[{"item_type":"","links_mode":"TCP:128Gb","node_type":"ATLAS300","resource_type":"X86","support_links":"[ROCE]"}]})";
  }
  auto data0 = ge::dflow::FlowData("Data0", 0);
  auto node0 = ge::dflow::FlowNode("node0", 1, 1).SetInput(0, data0);
  // function pp
  auto pp0 = ge::dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
  {
    nlohmann::json pp0_cfg_json = {
        {"workspace", "./temp"}, {"target_bin", "libxxx.so"},          {"input_num", 1},
        {"output_num", 1},       {"cmakelist_path", "CMakeLists.txt"}, {"func_list", {{{"func_name", "func1"}}}}};
    std::ofstream json_file("./pp0_config.json");
    json_file << pp0_cfg_json << std::endl;
  }
  node0.AddPp(pp0);
  std::vector<ge::dflow::FlowOperator> inputsOperator{data0};
  std::vector<ge::dflow::FlowOperator> outputsOperator{node0};
  ge::dflow::FlowGraph flow_graph("flow_graph");
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  return flow_graph;
}
}
class DataFlowApiTest : public testing::Test {
  void SetUp() {
    ge::MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaDeployer>());
    ge::GEFinalize();
    dflow::DFlowFinalize();
    CreateEngineConfigJson();
    std::map<AscendString, AscendString> init_options = {};
    std::string key_str = "fake_key";
    std::string value = "0";
    init_options[key_str.c_str()] = value.c_str();
    std::string empty_str = "";
    init_options[empty_str.c_str()] = empty_str.c_str();
    EXPECT_EQ(ge::GEInitialize(init_options), SUCCESS);
    EXPECT_EQ(dflow::DFlowInitialize(init_options), SUCCESS);
    ge::GeRunningEnvFaker ge_env;
    auto multi_dims = ge::MakeShared<ge::FakeMultiDimsOptimizer>();
    ge_env.Install(ge::FakeEngine("AIcoreEngine").KernelInfoStore("AiCoreLib").GraphOptimizer("AIcoreEngine").Priority(ge::PriorityEnum::COST_0));
    ge_env.Install(ge::FakeEngine("VectorEngine").KernelInfoStore("VectorLib").GraphOptimizer("VectorEngine").Priority(ge::PriorityEnum::COST_1));
    ge_env.Install(ge::FakeEngine("DNN_VM_AICPU").KernelInfoStore("AicpuLib").GraphOptimizer("aicpu_tf_optimizer").Priority(ge::PriorityEnum::COST_3));
    ge_env.Install(ge::FakeEngine("DNN_VM_AICPU_ASCEND").KernelInfoStore("AicpuAscendLib").GraphOptimizer("aicpu_ascend_optimizer").Priority(ge::PriorityEnum::COST_2));
    ge_env.Install(ge::FakeEngine("DNN_HCCL").KernelInfoStore("ops_kernel_info_hccl").GraphOptimizer("hccl_graph_optimizer").GraphOptimizer("hvd_graph_optimizer").Priority(ge::PriorityEnum::COST_1));
    ge_env.Install(ge::FakeEngine("DNN_VM_RTS").KernelInfoStore("RTSLib").GraphOptimizer("DNN_VM_RTS_GRAPH_OPTIMIZER_STORE").Priority(ge::PriorityEnum::COST_1));
    ge_env.Install(ge::FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE").GraphOptimizer("DNN_VM_HOST_CPU_OPTIMIZER").Priority(ge::PriorityEnum::COST_9));
    ge_env.Install(ge::FakeEngine("DNN_VM_HOST_CPU").KernelInfoStore("DNN_VM_HOST_CPU_OP_STORE").GraphOptimizer("DNN_VM_HOST_CPU_OPTIMIZER").Priority(ge::PriorityEnum::COST_10));
    ge_env.Install(ge::FakeEngine("DSAEngine").KernelInfoStore("DSAEngine").Priority(ge::PriorityEnum::COST_1));
    ge_env.Install(ge::FakeEngine("AIcoreEngine").GraphOptimizer("MultiDims", multi_dims));
    ge_env.Install(ge::FakeOp("Data").InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"));
    ge_env.Install(ge::FakeOp("Add").InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"));
    ge_env.Install(ge::FakeOp("NetOutput").InfoStoreAndBuilder("AiCoreLib"));
  }

  void TearDown() {
    ge::MmpaStub::GetInstance().Reset();
    ge::GEFinalize();
    dflow::DFlowFinalize();
    {
      auto &global_options_mutex = ge::GetGlobalOptionsMutex();
      const std::lock_guard<std::mutex> lock(global_options_mutex);
      auto &global_options = ge::GetMutableGlobalOptions();
      if (global_options.find(ge::OPTION_NUMA_CONFIG) == global_options.end()) {
        global_options.erase(ge::OPTION_NUMA_CONFIG);
      }
    }
  }
};

TEST_F(DataFlowApiTest, AddCompileRunGraph) {
  auto graph = BuildFlowGraph();
  std::map<AscendString, AscendString> graph_options = {};
  DFlowSession session(graph_options);
  EXPECT_EQ(session.GetSessionId(), 0);
  ASSERT_EQ(session.AddGraph(1, graph, graph_options), SUCCESS);
  vector<Tensor> inputs;
  ASSERT_EQ(session.BuildGraph(1, inputs), SUCCESS);
}

TEST_F(DataFlowApiTest, AddFeedFetchGraph) {
  std::map<AscendString, AscendString> init_options = {};
  // init twice
  EXPECT_EQ(dflow::DFlowInitialize(init_options), SUCCESS);
  auto graph = BuildFlowGraph();
  std::map<AscendString, AscendString> graph_options = {};
  DFlowSession session(graph_options);
  EXPECT_EQ(session.GetSessionId(), 0);
  vector<Tensor> inputs;
  vector<Tensor> outputs;
  DataFlowInfo data_flow_info;
  std::string invalid_key = "key";
  std::string invalid_value = "value";
  graph_options[invalid_key.c_str()] = invalid_value.c_str();
  ASSERT_EQ(session.AddGraph(1, graph, graph_options), SUCCESS);
  EXPECT_EQ(session.FeedDataFlowGraph(1, inputs, data_flow_info, 0), SUCCESS);
  EXPECT_EQ(session.FetchDataFlowGraph(1, outputs, data_flow_info, 0), FAILED);
  std::vector<FlowMsgPtr> inputs_flow_msg;
  std::vector<FlowMsgPtr> output_flow_msg;
  EXPECT_EQ(session.FeedDataFlowGraph(1, inputs_flow_msg, 0), SUCCESS);
  EXPECT_EQ(session.FetchDataFlowGraph(1, outputs, data_flow_info, 0), FAILED);
  EXPECT_EQ(session.FetchDataFlowGraph(1, output_flow_msg, 0), FAILED);
  ASSERT_EQ(session.RemoveGraph(1), SUCCESS);
  ASSERT_EQ(session.RemoveGraph(100), FAILED); // id not existed
}

TEST_F(DataFlowApiTest, OperateSessionWithoutDflowInit) {
  dflow::DFlowFinalize();
  std::map<AscendString, AscendString> options = {};
  DFlowSession session(options);
  DFlowSession session1(options);
  EXPECT_EQ(session1.GetSessionId(), 0);
  auto graph = BuildFlowGraph();
  ASSERT_EQ(session.AddGraph(1, graph, options), FAILED);
  ASSERT_EQ(session.RemoveGraph(1), FAILED);
  std::vector<ge::Tensor> inputs;
  std::vector<ge::Tensor> outputs;
  ASSERT_EQ(session.BuildGraph(1, inputs), FAILED);
  DataFlowInfo data_flow_info;
  EXPECT_EQ(session.FeedDataFlowGraph(1, inputs, data_flow_info, 0), FAILED);
  EXPECT_EQ(session.FetchDataFlowGraph(1, outputs, data_flow_info, 0), FAILED);
  uint64_t sample_data = 100;
  ge::RawData raw_data = {.addr = reinterpret_cast<void *>(&sample_data), .len = sizeof(uint64_t)};
  EXPECT_EQ(session.FeedRawData(1, {raw_data}, 0, data_flow_info, 0), FAILED);
}

TEST_F(DataFlowApiTest, FeedRawData) {
  vector<Tensor> inputs;
  ge::Tensor tensor1;
  TensorDesc tensor_desc1(ge::Shape({3, 3, 3}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor1.SetTensorDesc(tensor_desc1);
  std::vector<uint8_t> data({1, 2, 3, 4});
  tensor1.SetData(data);
  inputs.emplace_back(tensor1);

  ge::Tensor tensor2;
  TensorDesc tensor_desc2(ge::Shape({3, 3, 3}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor2.SetTensorDesc(tensor_desc2);
  std::vector<uint8_t> data2({1, 2, 3, 4});
  tensor2.SetData(data2);
  inputs.emplace_back(tensor2);

  std::map<AscendString, AscendString> options;
  std::map<std::string, std::string> options_str;
  options_str[ge::OPTION_GRAPH_RUN_MODE] = "0";
  options_str["ge.runFlag"] = "0";
  ge::GetThreadLocalContext().SetGraphOption(options_str);
  DFlowSession session1(options);
  uint32_t graph_id = 1;
  DataFlowInfo data_flow_info;

  // not initialized
  uint64_t sample_data = 100;
  ge::RawData raw_data = {.addr = reinterpret_cast<void *>(&sample_data), .len = sizeof(uint64_t)};
  EXPECT_EQ(session1.FeedRawData(graph_id, {raw_data}, 0, data_flow_info, 0), FAILED);
  CreateEngineConfigJson();
  EXPECT_EQ(DFlowInitialize(options), SUCCESS);
  auto graph = BuildFlowGraph();
  DFlowSession session2(options);

  EXPECT_EQ(session2.AddGraph(graph_id, graph, options), SUCCESS);
  EXPECT_EQ(session2.FeedRawData(graph_id, {raw_data}, 0, data_flow_info, 0), FAILED); // not build
  EXPECT_EQ(session2.BuildGraph(graph_id, inputs), SUCCESS);
  // without executor
  EXPECT_EQ(session2.FeedRawData(graph_id, {raw_data}, 0, data_flow_info, 0), SUCCESS);
  EXPECT_EQ(DFlowFinalize(), SUCCESS);
}
}  // namespace dlfow

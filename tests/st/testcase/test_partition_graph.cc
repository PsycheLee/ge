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
#include "nlohmann/json.hpp"

#include "macro_utils/dt_public_scope.h"
#include "graph/load/model_manager/model_manager.h"
#include "ge_running_env/fake_ops_kernel_builder.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "exec_runtime/execution_runtime.h"
#include "macro_utils/dt_public_unscope.h"

#include "external/graph/operator_reg.h"
#include "graph/ge_attr_value.h"
#include "common/dump/dump_manager.h"
#include "register/op_tiling_registry.h"
#include "framework/executor/ge_executor.h"
#include "ge_running_env/fake_op.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "external/ge/ge_api.h"
#include "graph/utils/tensor_adapter.h"
#include "init_ge.h"
#include "utils/bench_env.h"
#include "utils/taskdef_builder.h"
#include "utils/graph_factory.h"
#include "utils/mock_ops_kernel_builder.h"
#include "depends/runtime/src/runtime_stub.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "ge_graph_dsl/assert/check_utils.h"
#include "graph/ge_context.h"
#include "dflow/compiler/npu/npu_process_node_engine.h"
#include "dflow/compiler/udf/udf_process_node_engine.h"
#include "dflow/compiler/cpu/cpu_process_node_engine.h"
#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_build_policy.h"
#include "graph/partition/stage_partitioner.h"
#include "graph/utils/graph_utils_ex.h"
#include "dflow/compiler/partition/base/nodes_cluster.h"
#include "common/env_path.h"
#include "dflow/deployer/deploy/heterogeneous_execution_runtime.h"
#include "dflow/inc/data_flow/partition/graph_deployment_optimizer.h"

namespace ge {
namespace {
std::function<Status(const std::map<std::string, std::string> &options,
                     ComputeGraphPtr &compute_graph)> mock_gen_deploy_plan;
// version="1": first version for parallel strategy
constexpr int32_t kParallelStrategyVersion = 1;
// defined for parallel option
const char_t *const kGraphParallelGraphId = "graph_id";  // option
const char_t *const kGraphParallelVersion = "version";   // option
const char_t *const kScheduleOptVirtualStageNum = "schedule_opt_virtual_stage_num";  // option
const char_t *const kAutoPipeline = "auto";
const char_t *const kGraphParallelStrategy = "graph_parallel_strategy";  // option by auto
const char_t *const kPipeStageNum = "pipe_stage_num";
// defined for pipe stages
const char_t *const kPipeStages = "pipe_stages";
const char_t *const kStageName = "stage_name";
const char_t *const kStageOrder = "stage_order";
const char_t *const kMappingLogicDevice = "mapping_device";

auto infer_fun = [](Operator &op) -> graphStatus {
      auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
      *op_desc->MutableOutputDesc(0) = *op_desc->GetInputDescPtr(0);
      return GRAPH_SUCCESS;
    };

uint32_t RunHostCpuForAssign(void *args) {
  auto *arg_base = reinterpret_cast<uint8_t *>(args);
  auto io_addrs = reinterpret_cast<uintptr_t *>(arg_base + sizeof(aicpu::AicpuParamHead));
  auto *input_1 = reinterpret_cast<int32_t *>(io_addrs[1]);
  auto *output = reinterpret_cast<int32_t *>(io_addrs[2]);
  *output = *input_1;
  return 0;
}

class MockRuntime : public RuntimeStub {
 public:
  MOCK_METHOD6(rtKernelLaunchWithFlag, int32_t(const void *stubFunc, uint32_t blockDim, rtArgsEx_t *argsInfo,
      rtSmDesc_t *smDesc, rtStream_t stream, uint32_t flag));
};

class MockMemcpy : public RuntimeStub {
 public:
  MOCK_METHOD5(rtMemcpy, int32_t(void * , uint64_t, const void *, uint64_t, rtMemcpyKind_t));
};

void *mock_handle = nullptr;
class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "RunHostCpuKernel") {
      return (void *) &RunHostCpuForAssign;
    }
    return dlsym(handle, func_name);
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name).find("libauto_deploy.so") != std::string::npos ||
        std::string(file_name).find("libmdat.so") != std::string::npos) {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }
};

class MockMalloc : public RuntimeStub {
 public:
  rtError_t rtMalloc(void **dev_ptr, uint64_t size, rtMemType_t type, uint16_t moduleId) override {
    total_malloc_size += size;
    if (total_malloc_size > 2000) {
      return -1;
    }

    *dev_ptr = new uint8_t[size];
    memset_s(*dev_ptr, size, 0, size);

    return RT_ERROR_NONE;
  }

  rtError_t rtFree(void *dev_ptr) override {
    total_malloc_size = 0;
    delete[](uint8_t *) dev_ptr;
    return RT_ERROR_NONE;
  }

 private:
  uint64_t total_malloc_size = 0;
};

struct GeneralizedShapeInfo
{
  GeShape shape;
  std::vector<std::pair<int64_t, int64_t>> shape_range;
};

class MockExchangeService : public ExchangeService {
 public:
  Status CreateQueue(const int32_t device_id,
                     const string &name,
                     const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override {
    return 0;
  }
  Status DestroyQueue(const int32_t device_id, const uint32_t queue_id) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id,
                 const uint32_t queue_id,
                 const void *const data,
                 const size_t size,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id,
                 const uint32_t queue_id,
                 const size_t size,
                 const FillFunc &fill_func,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const std::vector<BuffInfo> &buffs,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status EnqueueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t m_buf, int32_t timeout) override {
    return 0;
  }
  Status Dequeue(const int32_t device_id,
                 const uint32_t queue_id,
                 void *const data,
                 const size_t size,
                 ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueTensor(const int32_t device_id,
                       const uint32_t queue_id,
                       GeTensor &tensor,
                       ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t *m_buf, int32_t timeout) override {
    return 0;
  }
  void ResetQueueInfo(const int32_t device_id, const uint32_t queue_id) override {
    return;
  }
};

class MockModelDeployer : public ModelDeployer {
 public:
  Status DeployModel(const FlowModelPtr &flow_model,
                     DeployResult &deploy_result) override {
    return SUCCESS;
  }
  Status Undeploy(uint32_t model_id) override {
    return SUCCESS;
  }
};

class MockExecutionRuntime : public ExecutionRuntime {
 public:
  Status Initialize(const map<std::string, std::string> &options) override {
    return SUCCESS;
  }
  Status Finalize() override {
    return SUCCESS;
  }
  ModelDeployer &GetModelDeployer() override {
    return model_deployer_;
  }
  ExchangeService &GetExchangeService() override {
    return exchange_service_;
  }

 private:
  MockModelDeployer model_deployer_;
  MockExchangeService exchange_service_;
};
}
class PartitionGraphTest : public testing::Test {
 public:
  static void SetUpTestCase() {
    ModelManager::GetInstance().max_model_id_ = 1024;
    GEFinalize();
    ReInitGe();
    BenchEnv::Init();
  }

  void SetUp() {
    ExecutionRuntime::handle_ = (void*)0x12345678;
    ExecutionRuntime::instance_ = ge::MakeShared<MockExecutionRuntime>();

    auto unique_infer_fun = [](Operator &op) -> graphStatus {
      auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
      auto output_desc = op_desc->MutableOutputDesc(0);
      output_desc->SetShape(GeShape({-1}));
      output_desc->SetShapeRange({{1, 16}});

      op_desc->MutableOutputDesc(1)->SetDataType(DT_INT32);
      op_desc->MutableOutputDesc(1)->SetShape({});
      return GRAPH_SUCCESS;
    };

    auto type2_infer = [](Operator &op) -> graphStatus {
      auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
      op_desc->SetOpInferDepends({"__input0"});
      Tensor tensor;
      auto output_desc = op_desc->MutableOutputDesc(0);
      if (op.GetInputConstData("__input0", tensor) == GRAPH_SUCCESS) {
        output_desc->SetShape(GeShape({4}));
      } else {
        output_desc->SetShape(GeShape({-1}));
        output_desc->SetShapeRange({{1, 16}});
      }
      return GRAPH_SUCCESS;
    };
    auto ge_dev = GeRunningEnvFaker();
    ge_dev.Reset()
        .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
        .Install(FakeEngine("DNN_VM_HOST_CPU").KernelInfoStore("DNN_VM_HOST_CPU"))
        .Install(FakeEngine(kEngineNameAiCpu).KernelInfoStore(kEngineNameAiCpu))
        .Install(FakeEngine(kEngineNameAiCpuTf).KernelInfoStore(kEngineNameAiCpuTf))
        .Install(FakeEngine("DNN_VM_HOST_CPU").KernelInfoStore("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeEngine("DNN_VM_RTS").KernelInfoStore("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp("MyAdd").InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(RELU).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(CONV2D).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(MUL).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(CAST).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp("MyNeg").InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(NEG).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(TOPKV2).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp("FakeType2Op").InfoStoreAndBuilder("AIcoreEngine").InferShape(type2_infer))
        .Install(FakeOp("FakeType2Op").InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE").InferShape(type2_infer))
        .Install(FakeOp(DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(QUEUE_DATA).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(VARIABLE).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(SHAPE).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(IDENTITY).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE").InferShape(infer_fun))
        .Install(FakeOp(CONSTANTOP).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(CONSTANT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(IF).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(CASE).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(WHILE).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(PARTITIONEDCALL).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp("Unique").InfoStoreAndBuilder("aicpu_ascend_kernel").InferShape(unique_infer_fun))
        .Install(FakeOp("UniqueV2").InfoStoreAndBuilder("AIcoreEngine").InferShape(unique_infer_fun))
        .Install(FakeOp(NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
        .Install(FakeOp(ASSIGN).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(SUB).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp(CONV2D).InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp("FakeOpHostCpu").InfoStoreAndBuilder("DNN_VM_HOST_CPU_OP_STORE"))
        .Install(FakeOp("FakeOpNpu").InfoStoreAndBuilder("AIcoreEngine"))
        .Install(FakeOp(ADD).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(LESS).InfoStoreAndBuilder("AIcoreEngine").InferShape(infer_fun))
        .Install(FakeOp(ENTER).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(MERGE).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(SWITCH).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(LOOPCOND).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(STREAMSWITCH).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(STREAMMERGE).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(STREAMACTIVE).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(NEXTITERATION).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"))
        .Install(FakeOp(EXIT).InfoStoreAndBuilder("DNN_VM_RTS_OP_STORE"));
  }
  void TearDown() {
    {
      std::map<AscendString, AscendString> clear_session_option;
      Session session(clear_session_option);
    }
    ExecutionRuntime::handle_ = nullptr;
    ExecutionRuntime::instance_ = nullptr;
    mock_gen_deploy_plan = nullptr;
    MmpaStub::GetInstance().Reset();
    MockRuntime::Reset();
    GEFinalize();
    ReInitGe();
  }
 protected:
  const string json_path = PathUtils::Join({EnvPath().GetAirBasePath(), "/tests/st/st_run_data/json/partition/"});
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

std::vector<Tensor> CreateInputTensors(const Graph &graph) {
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  std::map<int64_t, GeTensorDescPtr> tensor_descs;
  for (auto &node : compute_graph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      int64_t index = 0;
      AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, index);
      tensor_descs[index] = node->GetOpDesc()->MutableOutputDesc(0);
    }
  }

  std::vector<Tensor> tensors(tensor_descs.size());
  for (const auto &it : tensor_descs) {
    tensors[it.first] = CreateTensor(TensorAdapter::GeTensorDesc2TensorDesc(*it.second));
  }

  return tensors;
}

Status GenerateTaskForTaskWithHandle(const Node &node, RunContext &context, std::vector<domi::TaskDef> &tasks) {
  tasks.emplace_back(AiCoreTaskDefBuilder(node).BuildTaskWithHandle());
  return SUCCESS;
}

void DoBuildModel(Graph &graph,
                  const std::map<std::string, std::string> &options = {},
                  bool is_train = false) {
  std::map<std::string, std::string> session_options = options;
  if (is_train) {
    session_options[OPTION_GRAPH_RUN_MODE] = "1";  // train
  }
  session_options.emplace(RUN_FLAG, "0");
  Session session(session_options);
  GraphId graph_id = 1;
  EXPECT_EQ(session.AddGraph(graph_id, graph), SUCCESS);
  std::vector<Tensor> inputs = CreateInputTensors(graph);
  EXPECT_EQ(session.BuildGraph(graph_id, inputs), SUCCESS);
  session.RemoveGraph(graph_id);
  GetThreadLocalContext().session_options_.clear();
  GetThreadLocalContext().graph_options_.clear();
}
}  // namespace



// test for parallel partition

/*
 * auto mode etc.
"graph_parallel_option":[
  "graph_id":"1", // reserved
  "version":1,    // reserved
  "pipeline_parallel_option":
  {
    "pipe_stage_num":10,
    "schedule_opt_virtual_stage_num":20, // reserved
    "auto":true,
    "graph_parallel_strategy":{ // user defined strategy
      "micro_num":1,
      "pipe_stage_num":10,
      "pipe_stages":[
        {
          "stage_name":"1",
          "stage_order":1,
          "mapping_device":"0:0:0",
        },
        {
          "stage_name":"2",
          "stage_order":1,
          "mapping_device":"0:0:1",
        }
        {
          "stage_name":"3",
          "stage_order":1,
          "mapping_device":"0:0:0",
        }
        {
          "stage_name":"4",
          "stage_order":1,
          "mapping_device":"0:0:1",
        }
      ]
    ]
  }
]
 * manual mode etc.
"graph_parallel_option":[
  "graph_id":"1", // reserved
  "version":1, // reserved
  "pipeline_parallel_option":
  {
    "pipe_stage_num":10,
    "schedule_opt_virtual_stage_num":20, // reserved
    "auto":false,
  }
]
 */

// data->op1(PARTITIONCALL)->op2(flow)->op3->op4->netoutput, need sink subgraph in hete partition
// flow graph partition
TEST_F(PartitionGraphTest, TestParallelPartitionTest3) {
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto host_cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  auto fn_cpu = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", host_cpu_engine, fn_cpu), SUCCESS);

  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG(PARTITIONEDCALL)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("partitioned_call1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  DEF_GRAPH(subgraph) {
    auto op_ptr = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .Attr("_ge_attr_op_kernel_lib_name", "DNN_VM_GE_LOCAL_OP_STORE")
        .Build("sub_data1");

    auto transdata = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr("_ge_attr_op_kernel_lib_name", "aicpu_tf_kernel")
        .Attr("op_para_size", 1)
        .Build("transdata1");

    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("netoutput");
    CHAIN(NODE(op_ptr)->NODE(transdata)->NODE(netoutput));
  };
  auto sub_graph = ToGeGraph(subgraph);
  auto compute_sub_graph = ge::GraphUtilsEx::GetComputeGraph(sub_graph);

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto partitioned_call_1 = root_graph->FindFirstNodeMatchType(PARTITIONEDCALL);
  partitioned_call_1->GetOpDesc()->AddSubgraphName("subgraph");
  partitioned_call_1->GetOpDesc()->SetSubgraphInstanceName(0, "subgraph");

  const auto netoutput = compute_sub_graph->FindFirstNodeMatchType(NETOUTPUT);
  AttrUtils::SetInt(netoutput->GetOpDesc()->MutableInputDesc(0), ATTR_NAME_PARENT_NODE_INDEX, 0);
  compute_sub_graph->SetParentGraph(root_graph);
  compute_sub_graph->SetParentNode(partitioned_call_1);
  root_graph->AddSubGraph(compute_sub_graph);
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(RESOURCE_CONFIG_PATH), "xxx");
  DoBuildModel(graph, options_map);
  // npu: data->op1(PARTITIONCALL)->op2(flow)->netoutput
  //    flow1: data->op1(PARTITIONCALL)->netoutput
  //    flow2: data->op2(flow)->netoutput
  // host_cpu: data->op3(HOST_CPU)->op4(HOST_CPU)->netoutput
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}


// data->op1(PARTITIONCALL)->op2(flow)->op3->op4->netoutput, need sink subgraph in hete partition
// flow graph partition
TEST_F(PartitionGraphTest, TestParallelPartitionTest4) {
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto host_cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  auto fn_cpu = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", host_cpu_engine, fn_cpu), SUCCESS);

  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");

  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(RESOURCE_CONFIG_PATH), "xxx");
  DoBuildModel(graph, options_map);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
}

// for flow ir partition
TEST_F(PartitionGraphTest, TestTreeEngineDirectLintWithEngineSubgraph) {
  auto cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  EXPECT_NE(cpu_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", cpu_engine, fn), SUCCESS);

  DEF_GRAPH(dynamic_graph) {
   auto data_0 = OP_CFG(DATA)
       .InCnt(1)
       .OutCnt(1)
       .Attr(ATTR_NAME_INDEX, 0)
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op1 = OP_CFG("FakeOpHostCpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op2 = OP_CFG("FakeOpNpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op3 = OP_CFG("FakeOpHostCpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto net_output = OP_CFG(NETOUTPUT)
       .InCnt(1)
       .OutCnt(1)
       .TensorDesc(FORMAT_ND, DT_INT32, {-1});

   CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
             ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
 };

  auto root_graph = ToComputeGraph(dynamic_graph);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);

  DoBuildModel(graph);
}

TEST_F(PartitionGraphTest, TestTreeEngineDirectLintWithDefaultEngineSubgraph) {
  auto cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  EXPECT_NE(cpu_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", cpu_engine, fn), SUCCESS);

  DEF_GRAPH(dynamic_graph) {
   auto data_0 = OP_CFG(DATA)
       .InCnt(1)
       .OutCnt(1)
       .Attr(ATTR_NAME_INDEX, 0)
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op1 = OP_CFG("FakeOpHostCpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op2 = OP_CFG("FakeOpNpu")
       .InCnt(1)
       .OutCnt(1)
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op3 = OP_CFG("FakeOpHostCpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto net_output = OP_CFG(NETOUTPUT)
       .InCnt(1)
       .OutCnt(1)
       .TensorDesc(FORMAT_ND, DT_INT32, {-1});

   CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
             ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
 };

  auto root_graph = ToComputeGraph(dynamic_graph);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);
  DoBuildModel(graph);
}

TEST_F(PartitionGraphTest, TestTreeEngineLintWithEngineCirCle1) {
  auto cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  EXPECT_NE(cpu_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", cpu_engine, fn), SUCCESS);

  DEF_GRAPH(dynamic_graph) {
   auto data_0 = OP_CFG(DATA)
       .InCnt(1)
       .OutCnt(1)
       .Attr(ATTR_NAME_INDEX, 0)
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op1 = OP_CFG("FakeOpHostCpu")
       .InCnt(1)
       .OutCnt(2)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op2 = OP_CFG("FakeOpNpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op3 = OP_CFG("FakeOpHostCpu")
       .InCnt(2)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto fake_type2_op4 = OP_CFG("FakeOpHostCpu")
       .InCnt(1)
       .OutCnt(1)
       .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
       .TensorDesc(FORMAT_ND, DT_INT32, {16});

   auto net_output = OP_CFG(NETOUTPUT)
       .InCnt(1)
       .OutCnt(1)
       .TensorDesc(FORMAT_ND, DT_INT32, {-1});

   CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
             ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
   CHAIN(NODE("fused_op1", fake_type2_op1)->NODE("fused_op4", fake_type2_op4)->NODE("fused_op3", fake_type2_op3));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);
  DoBuildModel(graph);
}

TEST_F(PartitionGraphTest, Partition3StageSuccess) {
  DEF_GRAPH(flow_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1);
    auto node1 = OP_CFG("Foo").InCnt(0).OutCnt(1).Attr(ATTR_STAGE_LEVEL, 0);
    auto node2 = OP_CFG("Foo").InCnt(0).OutCnt(1).Attr(ATTR_STAGE_LEVEL, 1);
    auto node3 = OP_CFG("Foo").InCnt(0).OutCnt(1);
    auto output = OP_CFG(NETOUTPUT).InCnt(0).OutCnt(1);
    CHAIN(NODE("data", data)
              ->NODE("node1", node1)
              ->NODE("node2", node2)
              ->NODE("node3", node3)
              ->NODE("output", NETOUTPUT));
  };
  auto graph = ToComputeGraph(flow_graph);
  ge::AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  ge::StagePartitioner stagePartitioner(graph);
  EXPECT_EQ(stagePartitioner.Partition(), SUCCESS);
  EXPECT_EQ(graph->GetDirectNodesSize(), 5U);
  EXPECT_EQ(graph->GetAllSubgraphs().size(), 3U);

  size_t stage_num = 0U;
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == PARTITIONEDCALL) {
      stage_num++;
      bool run_on_host = false;
      EXPECT_TRUE(ge::AttrUtils::GetBool(node->GetOpDesc(), ATTR_NAME_FORCE_UNKNOWN_SHAPE, run_on_host));
      EXPECT_TRUE(run_on_host);
      ASSERT_EQ(node->GetOpDesc()->GetSubgraphInstanceNames().size(), 1U);
      auto subgraph = graph->GetSubgraph(node->GetOpDesc()->GetSubgraphInstanceName(0));
      ASSERT_NE(subgraph, nullptr);
      ASSERT_NE(subgraph->FindFirstNodeMatchType("Foo"), nullptr);
    } else {
      if (node->GetType() != DATA) {
        ASSERT_EQ(node->GetType(), NETOUTPUT);
      }
    }
  }
  ASSERT_EQ(stage_num, 3U);
}

TEST_F(PartitionGraphTest, TestHetePartitionAndFlowPartitionWithAlign) {
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  auto host_cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  EXPECT_NE(npu_engine, nullptr);
  ProcessNodeEngineManager::GetInstance().init_flag_ = false;
  auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  auto fn_cpu = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn), SUCCESS);
  EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", host_cpu_engine, fn_cpu), SUCCESS);

  std::vector<int32_t> offsets{0, 0};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpHostCpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeOpNpu")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ATTR_NAME_INPUTS_ALIGN_INTERVAL, 1)
        .Attr(ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)
              ->NODE("neg", fake_type2_op1)
              ->NODE("add1", fake_type2_op3)
              ->NODE("netoutput", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("square", fake_type2_op2)->NODE("add1", fake_type2_op3));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);
  DoBuildModel(graph);
}

TEST_F(PartitionGraphTest, TestExecptionWithVariableLinkFlowAlignedAttr) {
  DEF_GRAPH(dynamic_graph) {
    auto var_0 = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
                              .InCnt(1)
                              .OutCnt(1)
                              .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
                              .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
                              .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
                              .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", var_0)
              ->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  const auto var = root_graph->FindFirstNodeMatchType(VARIABLE);
  const map<string, uint32_t> name_index = {{"var", 0}};
  var->GetOpDesc()->UpdateInputName(name_index);
  var->GetOpDesc()->UpdateOutputName(name_index);

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);

  std::map<std::string, std::string> options;
  Session session(options);
  GraphId graph_id = 1;
  EXPECT_EQ(session.AddGraph(graph_id, graph), SUCCESS);
  std::vector<Tensor> inputs = CreateInputTensors(graph);
  std::vector<Tensor> outputs;
  EXPECT_NE(session.RunGraph(graph_id, inputs, outputs), SUCCESS);
  session.RemoveGraph(graph_id);
}

TEST_F(PartitionGraphTest, TestExecptionWithInvalidDepth) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, -1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);

  std::map<std::string, std::string> options;
  Session session(options);
  GraphId graph_id = 1;
  EXPECT_EQ(session.AddGraph(graph_id, graph), SUCCESS);
  std::vector<Tensor> inputs = CreateInputTensors(graph);
  std::vector<Tensor> outputs;
  EXPECT_NE(session.RunGraph(graph_id, inputs, outputs), SUCCESS);
  session.RemoveGraph(graph_id);
}

TEST_F(PartitionGraphTest, TestExecptionWithInvalidPolicy) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FILO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  NodePtr fused_op1_node = root_graph->FindNode("fused_op1");
  auto out_tensor = fused_op1_node->GetOpDesc()->MutableOutputDesc(0);
  (void) AttrUtils::SetStr(*out_tensor, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FILO");
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);

  std::map<std::string, std::string> options;
  Session session(options);
  GraphId graph_id = 1;
  EXPECT_EQ(session.AddGraph(graph_id, graph), SUCCESS);
  std::vector<Tensor> inputs = CreateInputTensors(graph);
  std::vector<Tensor> outputs;
  EXPECT_NE(session.RunGraph(graph_id, inputs, outputs), SUCCESS);
  session.RemoveGraph(graph_id);
}

TEST_F(PartitionGraphTest, TestExecptionWithInvalidOffsets) {
  std::vector<int32_t> offsets = {-2, -2};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, 0)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op1", fake_type2_op1));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto fused_op1_node = root_graph->FindNode("fused_op1");
  EXPECT_EQ(AttrUtils::SetListInt(fused_op1_node->GetOpDesc(), ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets), true);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);

  std::map<std::string, std::string> options;
  Session session(options);
  GraphId graph_id = 1;
  EXPECT_EQ(session.AddGraph(graph_id, graph), SUCCESS);
  std::vector<Tensor> inputs = CreateInputTensors(graph);
  std::vector<Tensor> outputs;
  EXPECT_NE(session.RunGraph(graph_id, inputs, outputs), SUCCESS);
  session.RemoveGraph(graph_id);
}

TEST_F(PartitionGraphTest, TestExecptionWithInvalidInterval) {
  std::vector<int32_t> offsets = {0, 0};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, -2)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op1", fake_type2_op1));
  };

  auto root_graph = ToComputeGraph(graph1);
  auto fused_op1_node = root_graph->FindNode("fused_op1");
  EXPECT_EQ(AttrUtils::SetListInt(fused_op1_node->GetOpDesc(), ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets), true);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  MockForGenerateTask("AIcoreEngine", GenerateTaskForTaskWithHandle);

  std::map<std::string, std::string> options;
  Session session(options);
  GraphId graph_id = 1;
  EXPECT_EQ(session.AddGraph(graph_id, graph), SUCCESS);
  std::vector<Tensor> inputs = CreateInputTensors(graph);
  std::vector<Tensor> outputs;
  EXPECT_NE(session.RunGraph(graph_id, inputs, outputs), SUCCESS);
  session.RemoveGraph(graph_id);
}

TEST_F(PartitionGraphTest, heterogeneous_build_policy_get_name) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("_arg_0", data_0)->NODE("Node_Output", net_output));
  };
  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  auto data_node = root_graph->FindNode("_arg_0");
  ASSERT_NE(data_node, nullptr);
  auto data_cluster = MakeShared<NodesCluster>(data_node, 2);
  ASSERT_NE(data_cluster, nullptr);
  HeterogeneousBuildPolicy policy;
  std::string expect_name = "HeterEngine_NPU_2";
  EXPECT_EQ(policy.GetSubgraphName(data_cluster), expect_name);
}

// 待aoe依赖去除后 删除头文件 该用例也可以删除
TEST_F(PartitionGraphTest, graph_partition_interface) {
  GraphDeploymentOptimizer optimizer;
  ComputeGraphPtr root_graph = std::make_shared<ComputeGraph>("test");
  EXPECT_EQ(optimizer.OptimizeForAutoDeploy(root_graph, root_graph), SUCCESS);
  EXPECT_EQ(optimizer.OptimizeByRecomputation(root_graph), SUCCESS);
  std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> nodes_sliced_infos;
  EXPECT_EQ(optimizer.OptimizeByGraphSlicing(nodes_sliced_infos, root_graph), SUCCESS);
}
}  // namespace ge

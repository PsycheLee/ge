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
#include "ge_graph_dsl/graph_dsl.h"
#include "init/gelib.h"
#include "common/util/mem_utils.h"
#include "common/share_graph.h"
#include "macro_utils/dt_public_scope.h"
#include "dflow/inc/data_flow/pne/process_node_engine.h"
#include "dflow/compiler/model/flow_model_builder.h"
#include "dflow/compiler/cpu/cpu_process_node_engine.h"
#include "dflow/compiler/npu/npu_process_node_engine.h"
#include "dflow/compiler/npu/npu_process_node_engine_impl.h"
#include "dflow/compiler/udf/udf_process_node_engine.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "exec_runtime/execution_runtime.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/operator_factory_impl.h"
#include "graph/preprocess/hccl_offline_option_builder.h"
#include "graph/manager/graph_manager.h"
#include "macro_utils/dt_public_unscope.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "proto/dflow.pb.h"
#include "dflow/inc/data_flow/flow_graph/model_pp.h"
#include "dflow/flow_graph/data_flow_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "flow_graph/data_flow.h"
#include "depends/runtime/src/runtime_stub.h"
#include "graph/ge_context.h"
#include "graph/ge_global_options.h"
#include "common/helper/offline_model_config_parser.h"
#include "dflow/compiler/model/flow_model_cache.h"
#include "common/env_path.h"

using namespace testing;

namespace ge {
namespace {
constexpr char_t kPipelineSplitFuncName[] = "PipelineSplit";
constexpr char_t kTensorSplitFuncName[] = "TensorSplit";
constexpr char_t kInitGraphSuppFuncName[] = "InitGraphSupp";
std::map<std::string, std::string> call_func_name_map;
}
class FlowModelBuilderTest : public testing::Test {
 protected:
  void SetUp() {
    OperatorFactoryImpl::RegisterInferShapeFunc("Data", [](Operator &op) {return GRAPH_SUCCESS;});
    OperatorFactoryImpl::RegisterInferShapeFunc("PartitionedCall", [](Operator &op) {return GRAPH_SUCCESS;});
    OperatorFactoryImpl::RegisterInferShapeFunc("FakeOpNpu", [](Operator &op) {return GRAPH_SUCCESS;});
    OperatorFactoryImpl::RegisterInferShapeFunc("Add", [](Operator &op) {return GRAPH_SUCCESS;});
    OperatorFactoryImpl::RegisterInferShapeFunc("FakeOpHostCpu", [](Operator &op) {return GRAPH_SUCCESS;});
    OperatorFactoryImpl::RegisterInferShapeFunc("StaticFoo", [](Operator &op) {return GRAPH_SUCCESS;});
    OperatorFactoryImpl::RegisterInferShapeFunc("NetOutput", [](Operator &op) {return GRAPH_SUCCESS;});

    SetLocalOmgContext(domi::GetContext());
    std::string cmd = "mkdir -p temp; cd temp; touch libtest.so";
    (void)system(cmd.c_str());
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
    OfflineModelConfigParser::Instance().Reset();
  }
  void TearDown() {
    OperatorFactoryImpl::operator_infershape_funcs_->erase("Data");
    OperatorFactoryImpl::operator_infershape_funcs_->erase("PartitionedCall");
    OperatorFactoryImpl::operator_infershape_funcs_->erase("FakeOpNpu");
    OperatorFactoryImpl::operator_infershape_funcs_->erase("Add");
    OperatorFactoryImpl::operator_infershape_funcs_->erase("FakeOpHostCpu");
    OperatorFactoryImpl::operator_infershape_funcs_->erase("StaticFoo");
    OperatorFactoryImpl::operator_infershape_funcs_->erase("NetOutput");
    MmpaStub::GetInstance().Reset();
    std::string cmd = "rm -rf temp";
    (void)system(cmd.c_str());
    call_func_name_map.clear();
  }
  const std::string run_data_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/st/st_run_data/"});
  const std::string partition_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/ut/ge/partition/data/"});
};

namespace {
std::function<Status(const std::map<std::string, std::string> &options,
                     ComputeGraphPtr &compute_graph)> mock_gen_deploy_plan;

std::function<Status(const std::map<std::string, std::string> &options, GraphParallelOption &graph_options,
                     ComputeGraphPtr &compute_graph)> mock_tp_split;

class MockNpuEngineImpl : public NpuProcessNodeEngineImpl {
 public:
  explicit MockNpuEngineImpl(GraphManager *graph_manager) : NpuProcessNodeEngineImpl(graph_manager) {}
  Status OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) override {
    return SUCCESS;
  }

  Status BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) override {
    auto ge_root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(ge_root_model->Initialize(compute_graph), SUCCESS);
    ge_root_model->SetModelName(compute_graph->GetName());
    model = ge_root_model;
    return SUCCESS;
  }
};

class MockExchangeService : public ExchangeService {
 public:
  Status CreateQueue(const int32_t device_id, const string &name, const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override {
    return 0;
  }
  Status DestroyQueue(const int32_t device_id, const uint32_t queue_id) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const void *const data, const size_t size,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const size_t size, const FillFunc &fill_func,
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
  Status Peek(const int32_t device_id, const uint32_t queue_id, size_t &size) override {
    return 0;
  }
  Status Dequeue(const int32_t device_id, const uint32_t queue_id, void *const data, const size_t size,
                 ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) override {
    return 0;
  }
  Status DequeueTensor(const int32_t device_id, const uint32_t queue_id, GeTensor &tensor,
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
  Status DeployModel(const FlowModelPtr &flow_model, const vector<uint32_t> &input_queue_ids,
                     const vector<uint32_t> &output_queue_ids, DeployResult &deploy_result) override {
    return SUCCESS;
  }
  Status Undeploy(uint32_t model_id) override {
    return SUCCESS;
  }

  Status GetDeviceMeshIndex(const int32_t device_id, std::vector<int32_t> &node_mesh_index) override {
    node_mesh_index = {0, 0, device_id, 0};
    return SUCCESS;
  }
  Status GetValidLogicDeviceId(std::string &device_id) override {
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

class RuntimeMock : public RuntimeStub {
 public:
  rtError_t rtGetIsHeterogenous(int32_t *heterogeneous) override {
    *heterogeneous = 1;
    return RT_ERROR_NONE;
  }
};

class MockExecutor : public Executor {
 public:
  Status LoadGraph(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node,
                   const rtStream_t stream = nullptr) override {
    return SUCCESS;
  }
  Status UnloadGraph(const FlowModelPtr &flow_model, const uint32_t graph_id) override {
    return SUCCESS;
  }
  Status PushRunArgs(const std::shared_ptr<RunArgs> &args) override {
    return SUCCESS;
  }
  Status RunGraph(const GraphNodePtr &graph_node,
                  const GraphId graph_id,
                  const vector<GeTensor> &inputs,
                  vector<GeTensor> &outputs) override {
    return SUCCESS;
  }
  Status RunGraphWithStream(const GraphNodePtr &graph_node,
                            const GraphId graph_id,
                            const rtStream_t stream,
                            const vector<GeTensor> &inputs,
                            vector<GeTensor> &outputs) override {
    return SUCCESS;
  }
  Status ExecuteGraphWithStream(const GraphNodePtr &graph_node, const GraphId graph_id,
                               rtStream_t const stream, const std::vector<gert::Tensor> &inputs,
                               std::vector<gert::Tensor> &outputs) override {
    return SUCCESS;
  }
  Status RunGraphDistribute(const GraphNodePtr &graph_node, const GraphId graph_id,
                            const std::map<int32_t, std::vector<Tensor>> &device_to_inputs,
                            std::map<int32_t, std::vector<Tensor>> &device_to_outputs) override {
    return SUCCESS;
  }
  Status PaRemapped(const GraphNodePtr &graph_node, const uint64_t va, const uint64_t new_pa,
                  const uint64_t len, std::vector<std::pair<uint64_t, uint64_t>> &cross_ranges) override {
    return SUCCESS;
  }
};

Status GenDeployPlan(const std::map<std::string, std::string> &options,
                     GraphParallelOption &graph_parallel_option,
                     ComputeGraphPtr &compute_graph) {
  call_func_name_map[kTensorSplitFuncName] = __FUNCTION__ ;
  (void) graph_parallel_option;
  if (mock_gen_deploy_plan != nullptr) {
    return mock_gen_deploy_plan(options, compute_graph);
  }
  return SUCCESS;
}

Status MdeGraphParallelOptimize(const std::map<std::string, std::string> &options,
                                GraphParallelOption &graph_parallel_option,
                                ComputeGraphPtr &compute_graph) {
  if (options.find("init") == options.cend()) {
    call_func_name_map[kTensorSplitFuncName] = __FUNCTION__;
  } else {
    call_func_name_map[kInitGraphSuppFuncName] = __FUNCTION__;
  }
  if (mock_tp_split != nullptr) {
    return mock_tp_split(options, graph_parallel_option, compute_graph);
  }
  return SUCCESS;
}

Status SuspendGraphSlicingFunc(ComputeGraphPtr &compute_graph) {
  call_func_name_map[kInitGraphSuppFuncName] = __FUNCTION__;
  return SUCCESS;
}

Status GraphSlicingFunc(ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

Status GenCustomPipelineDeployPlan(const std::map<std::string, std::string> &options,
                                   GraphParallelOption &graph_parallel_option, ComputeGraphPtr &compute_graph) {
  call_func_name_map[kPipelineSplitFuncName] = __FUNCTION__;
  return SUCCESS;
}

Status GenCustomDeployPlan(const std::map<std::string, std::string> &options, GraphParallelOption &,
                           ComputeGraphPtr &compute_graph) {
  call_func_name_map[kTensorSplitFuncName] = __FUNCTION__;
  if (mock_gen_deploy_plan != nullptr) {
    return mock_gen_deploy_plan(options, compute_graph);
  }
  return SUCCESS;
}


void *mock_handle = nullptr;

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "GenDeployPlan") {
      return (void *) &GenDeployPlan;
    }
    if (std::string(func_name) == "MdeParallelOptimize") {
      return (void *) &MdeGraphParallelOptimize;
    }
    if (std::string(func_name) == "SuspendGraphSlicing") {
      return (void *) &SuspendGraphSlicingFunc;
    }
    if (std::string(func_name) == "GraphSlicingImplement") {
      return (void *) &GraphSlicingFunc;
    }
    if (std::string(func_name) == "GenCustomPipelineDeployPlan") {
      return (void *) &GenCustomPipelineDeployPlan;
    }
    if (std::string(func_name) == "GenCustomDeployPlan") {
      return (void *) &GenCustomDeployPlan;
    }

    return dlsym(handle, func_name);
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name).find("libauto_deploy.so") != std::string::npos ||
        std::string(file_name).find("libmdat.so") != std::string::npos) {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }
  int32_t DlClose(void *handle) override {
    return 0L;
  }
};

/**
 * @brief check flow model is flattened.
 * if flattened, submodel has no submodel.
 * @param flow_model flow model
 * @return int32_t is flattened
 */
bool CheckFlowModelIsFlattened(FlowModelPtr flow_model) {
  const auto &submodels = flow_model->GetSubmodels();
  for (const auto &submodel : submodels) {
    if (!submodel.second->GetSubmodels().empty()) {
      return false;
    }
  }
  return true;
}
}  // namespace

TEST_F(FlowModelBuilderTest, BuildHeterogeneousModel_EnginePartitioned) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-1")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

TEST_F(FlowModelBuilderTest, ResortAndUpdateMultiBatchContext) {
  DEF_GRAPH(dynamic_graph) {
    // dic order: data0 data1 data2 data3
    // topo order: data0 data3 data1 data2
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1, 4});
    auto data_3 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1, -1, 2});
    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 2)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1, 4});
    auto data_2 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 3)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1, 4});
    auto fake_type2_op1 = OP_CFG("FakeOpNpu")
        .InCnt(4)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("a_input", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("c_input", data_3)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("b_input", data_1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("d_input", data_2)->NODE("fused_op1", fake_type2_op1));
    GetLocalOmgContext().user_input_dims = {std::make_pair("a_input", vector<int64_t>{-1, 4}),
        std::make_pair("b_input", vector<int64_t>{-1, 4}),
        std::make_pair("c_input", vector<int64_t>{-1, -1, 2}),
        std::make_pair("d_input", vector<int64_t>{-1, 4})};
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  FlowModelBuilder flow_model_builder;
  EXPECT_EQ(GetLocalOmgContext().user_input_dims.size(), 4);
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[0].first, "a_input");
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[1].first, "b_input");
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[2].first, "c_input");
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[3].first, "d_input");
  EXPECT_EQ(flow_model_builder.ResortAndUpdateMultiBatchContext(graph_node), SUCCESS);
  GetLocalOmgContext().dynamic_dims = "1,1,1,1,1;8,8,8,8,8";
  EXPECT_EQ(flow_model_builder.ResortAndUpdateMultiBatchContext(graph_node), SUCCESS);
  GetLocalOmgContext().dynamic_node_type = "DATA";
  GetLocalOmgContext().batch_shapes.clear();
  EXPECT_EQ(flow_model_builder.ResortAndUpdateMultiBatchContext(graph_node), SUCCESS);
  EXPECT_EQ(GetLocalOmgContext().user_input_dims.size(), 4);
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[0].first, "a_input");
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[1].first, "c_input");
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[2].first, "b_input");
  EXPECT_EQ(GetLocalOmgContext().user_input_dims[3].first, "d_input");
  EXPECT_EQ(GetLocalOmgContext().batch_shapes.size(), 2);
  GetLocalOmgContext().dynamic_dims.clear();
  GetLocalOmgContext().dynamic_image_size.clear();
  GetLocalOmgContext().dynamic_batch_size.clear();
  GetLocalOmgContext().batch_shapes.clear();
}

TEST_F(FlowModelBuilderTest, BuildHeterogeneousModel_ParallelPartitioned) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-1")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

// flow model no need flatten.
TEST_F(FlowModelBuilderTest, BuildHeterogeneousModel_NoPartition) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

// with flow attr, flow model need generate model relation and flatten.
TEST_F(FlowModelBuilderTest, BuildHeterogeneousModel_NoPartition_but_with_flow_attr) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

TEST_F(FlowModelBuilderTest, BuildGeModel) {
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithSubgraph) {
  auto static_graph = gert::ShareGraph::SimpleStaticGraph();
  static_graph->SetName("static");
  AttrUtils::SetInt(static_graph->FindNode("static_data")->GetOpDesc(), ge::ATTR_NAME_PARENT_NODE_INDEX, 0);
  AttrUtils::SetInt(static_graph->FindNode("NetOutput")->GetOpDesc()->MutableInputDesc(0U),
                    ge::ATTR_NAME_PARENT_NODE_INDEX, 0);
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

    auto pcall = OP_CFG("PartitionedCall")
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

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("pcall", pcall)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  AttrUtils::SetInt(root_graph->FindNode("_arg_0")->GetOpDesc(), "index", 0);
  auto pcall = root_graph->FindNode("pcall");
  pcall->GetOpDesc()->AddSubgraphName("f");
  pcall->GetOpDesc()->SetSubgraphInstanceName(0, static_graph->GetName());
  static_graph->SetParentNode(pcall);
  static_graph->SetParentGraph(root_graph);
  root_graph->AddSubgraph(static_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  auto graph = ge::GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  std::shared_ptr<Graph> graph_ptr = MakeShared<ge::Graph>(graph);

  GraphPrepare graph_prepare;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  auto cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  cpu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  flow_model_builder.process_node_engines_[PNE_ID_CPU] = cpu_engine;
  auto fn_cpu = []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  auto fn_npu = []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", flow_model_builder.process_node_engines_[PNE_ID_NPU],
                                                         fn_npu);
  ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU",
                                                         flow_model_builder.process_node_engines_[PNE_ID_CPU], fn_cpu);
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);
  auto graph_node = std::make_shared<GraphNode>(2);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

TEST_F(FlowModelBuilderTest, FlowModelBuild) {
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
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  auto graph = ge::GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  std::shared_ptr<Graph> graph_ptr = MakeShared<ge::Graph>(graph);

  GraphPrepare graph_prepare;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  auto cpu_engine = std::make_shared<CPUProcessNodeEngine>();
  cpu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  flow_model_builder.process_node_engines_[PNE_ID_CPU] = cpu_engine;
  auto fn_cpu = []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
  auto fn_npu = []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
  ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", flow_model_builder.process_node_engines_[PNE_ID_NPU],
                                                         fn_npu);
  ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU",
                                                         flow_model_builder.process_node_engines_[PNE_ID_CPU], fn_cpu);
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);
  auto graph_node = std::make_shared<GraphNode>(2);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
}

TEST_F(FlowModelBuilderTest, FlowModel_UpdateGraphDataOutTensorByInd) {
  ExecutionRuntime::handle_ = (void *) 0x12345678;
  DEF_GRAPH(dynamic_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpHostCpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeOpNpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeOpHostCpu")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  auto graph = ge::GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  std::shared_ptr<Graph> graph_ptr = MakeShared<ge::Graph>(graph);

  GeTensorDesc out_tensor;
  Status ret = InferShapeUtils::UpdateGraphDataOutTensorByIndex(root_graph, out_tensor, 0);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(FlowModelBuilderTest, GenDeployPlan) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
  DEF_GRAPH(dynamic_graph) {
      auto data_0 = OP_CFG(DATA)
          .InCnt(1)
          .OutCnt(1)
          .Attr(ATTR_NAME_INDEX, 0)
          .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto fake_type2_op1 = OP_CFG("FakeOpHostCpu")
          .InCnt(1)
          .OutCnt(1)
          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto fake_type2_op2 = OP_CFG("FakeOpNpu")
          .InCnt(1)
          .OutCnt(1)
          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto fake_type2_op3 = OP_CFG("FakeOpHostCpu")
          .InCnt(1)
          .OutCnt(1)
          .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto net_output = OP_CFG(NETOUTPUT)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {-1});

      CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
          ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(dynamic_graph);
  auto flow_model_deploy_planner = MakeShared<FlowModelDeployPlanner>();
  EXPECT_NE(flow_model_deploy_planner, nullptr);

  char path[256];
  realpath((partition_path + "graph_parallel_option_manual_config.json").c_str(), path);
  std::cout << path << std::endl;
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);
  std::map<std::string, std::string> options;
  ParallelOptionParser::Instance().graph_parallel_option_.auto_deploy = true;
  std::string unused;
  EXPECT_EQ(flow_model_deploy_planner->GenDeployPlan(options, root_graph), SUCCESS);

  ParallelOptionParser::Instance().graph_parallel_option_.auto_deploy = false;
  ParallelOptionParser::Instance().graph_parallel_option_.tensor_parallel_option.is_auto = true;
  EXPECT_EQ(flow_model_deploy_planner->GenDeployPlan(options, root_graph), SUCCESS);
}

TEST_F(FlowModelBuilderTest, MergeExtAttr) {
  std::map<tp::DeviceIndex, std::vector<int32_t>> device_mapping;
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 0}}] = std::vector<int32_t>{0, 0, 0};
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 1}}] = std::vector<int32_t>{0, 0, 2};
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 2}}] = std::vector<int32_t>{0, 0, 1};
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 3}}] = std::vector<int32_t>{0, 0, 3};
  auto partitioned_graph = std::make_shared<ComputeGraph>("partitioned-graph");
  {
    std::map<std::string, std::vector<std::string>> group_name_to_device_ids;
    group_name_to_device_ids["group_0"] = {"0:0:0", "0:0:1"};
    group_name_to_device_ids["group_1"] = {"0:0:2", "0:0:3"};
    partitioned_graph->SetExtAttr("_hcom_groups", group_name_to_device_ids);
    partitioned_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, device_mapping);
  }

  auto partitioned_graph2 = std::make_shared<ComputeGraph>("partitioned-graph2");
  {
    std::map<std::string, std::vector<std::string>> group_name_to_device_ids;
    group_name_to_device_ids["group_2"] = {"0:0:0", "0:0:1"};
    group_name_to_device_ids["group_3"] = {"0:0:2", "0:0:3"};
    partitioned_graph2->SetExtAttr("_hcom_groups", group_name_to_device_ids);
    partitioned_graph2->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, device_mapping);
  }

  auto root_graph = std::make_shared<ComputeGraph>("root-graph");
  ASSERT_EQ(GraphParallelManager::MergeExtAttr(partitioned_graph, root_graph), SUCCESS);
  ASSERT_EQ(GraphParallelManager::MergeExtAttr(partitioned_graph2, root_graph), SUCCESS);
  const auto
      &hcom_groups = root_graph->TryGetExtAttr("_hcom_groups", std::map<std::string, std::vector<std::string>>());
  ASSERT_EQ(hcom_groups.size(), 4U);
  const auto &dm = root_graph->TryGetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID,
                                             std::map<tp::DeviceIndex, std::vector<int32_t>>());
  ASSERT_EQ(dm.size(), 4U);
}

TEST_F(FlowModelBuilderTest, GetOrderedLogicDeviceIds) {

  std::set<std::pair<tp::DeviceIndex, std::vector<int32_t>>, CompareIdVec> deviceSet;
  std::vector<std::pair<tp::DeviceIndex, std::vector<int32_t>>> deviceVec;

  // 添加示例元素
  tp::DeviceIndex index1;
  index1.engine_type = "NPU";
  index1.indices = {0, 0, 1};
  std::vector<int32_t> vec1 = {0, 1, 0};
  deviceSet.insert(std::make_pair(index1, vec1));

  tp::DeviceIndex index2;
  index2.engine_type = "NPU";
  index2.indices = {0, 0, 0};
  std::vector<int32_t> vec2 = {0, 0, 0};
  deviceSet.insert(std::make_pair(index2, vec2));

  tp::DeviceIndex index3;
  index3.engine_type = "NPU";
  index3.indices = {0, 1, 1};
  std::vector<int32_t> vec3 = {0, 1, 1};
  deviceSet.insert(std::make_pair(index3, vec3));

  // 添加示例元素
  tp::DeviceIndex index5;
  index5.engine_type = "HOST_CPU";
  index5.indices = {0, 0, 1};
  std::vector<int32_t> vec5 = {0, 0, 1};
  deviceSet.insert(std::make_pair(index5, vec5));

  tp::DeviceIndex index4;
  index4.engine_type = "NPU";
  index4.indices = {0, 1, 0};
  std::vector<int32_t> vec4 = {0, 0, 1};
  deviceSet.insert(std::make_pair(index4, vec4));

  tp::DeviceIndex index6;
  index6.engine_type = "HOST_CPU";
  index6.indices = {0, 0, 0};
  std::vector<int32_t> vec6 = {0, 0, 0};
  deviceSet.insert(std::make_pair(index6, vec6));

  tp::DeviceIndex index7;
  index7.engine_type = "HOST_CPU";
  index7.indices = {0, 1, 1};
  std::vector<int32_t> vec7 = {0, 1, 1};
  deviceSet.insert(std::make_pair(index7, vec7));

  tp::DeviceIndex index8;
  index8.engine_type = "HOST_CPU";
  index8.indices = {0, 1, 0};
  std::vector<int32_t> vec8 = {0, 1, 0};
  deviceSet.insert(std::make_pair(index8, vec8));

  // 遍历 set 打印排序结果
  for (const auto& pair : deviceSet) {
    deviceVec.push_back(pair);
    const tp::DeviceIndex& index = pair.first;
    const std::vector<int32_t>& vec = pair.second;

    std::cout << "Engine Type: " << index.engine_type << ", Indices: ";
    for (int32_t num : index.indices) {
      std::cout << num << " ";
    }
    std::cout << "Vector: ";
    for (int32_t num : vec) {
      std::cout << num << " ";
    }
    std::cout << std::endl;
  }

  EXPECT_EQ(deviceVec[0].first.engine_type, PNE_ID_CPU);
  EXPECT_EQ(deviceVec[1].first.engine_type, PNE_ID_CPU);
  EXPECT_EQ(deviceVec[2].first.engine_type, PNE_ID_CPU);
  EXPECT_EQ(deviceVec[3].first.engine_type, PNE_ID_CPU);

  EXPECT_EQ(deviceVec[0].second, vec6);  // {0, 0, 0}
  EXPECT_EQ(deviceVec[1].second, vec5);  // {0, 0, 1}
  EXPECT_EQ(deviceVec[2].second, vec8);  // {0, 1, 0}
  EXPECT_EQ(deviceVec[3].second, vec7);  // {0, 1, 1}

  EXPECT_EQ(deviceVec[4].first.engine_type, PNE_ID_NPU);
  EXPECT_EQ(deviceVec[5].first.engine_type, PNE_ID_NPU);
  EXPECT_EQ(deviceVec[6].first.engine_type, PNE_ID_NPU);
  EXPECT_EQ(deviceVec[7].first.engine_type, PNE_ID_NPU);

  EXPECT_EQ(deviceVec[4].second, vec2);  // {0, 0, 0}
  EXPECT_EQ(deviceVec[5].second, vec4);  // {0, 0, 1}
  EXPECT_EQ(deviceVec[6].second, vec1);  // {0, 1, 0}
  EXPECT_EQ(deviceVec[7].second, vec3);  // {0, 1, 1}
}

TEST_F(FlowModelBuilderTest, AllocateRandId) {
  std::map<std::string, std::vector<std::string>> group_name_to_device_ids;
  // 为了兼容HOST_CPU场景，需要在设置_hcom_groups的时候，包含device的信息
  group_name_to_device_ids["group_0"] = {"0:0:0:NPU", "0:0:1:NPU"};
  group_name_to_device_ids["group_1"] = {"0:0:2:NPU", "0:0:3:NPU"};

  std::map<tp::DeviceIndex, std::vector<int32_t>> device_mapping;
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 0}}] = std::vector<int32_t>{0, 0, 0};
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 1}}] = std::vector<int32_t>{0, 0, 2};
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 2}}] = std::vector<int32_t>{0, 0, 1};
  device_mapping[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, 3}}] = std::vector<int32_t>{0, 0, 3};
  device_mapping[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, 1}}] = std::vector<int32_t>{};

  auto graph = std::make_shared<ComputeGraph>("test-graph");
  auto flow_model = std::make_shared<FlowModel>(graph);
  flow_model->SetModelName("flow_model");
  std::map<std::string, PneModelPtr> submodels;
  auto submodel = std::make_shared<GeRootModel>();
  auto ge_model = std::make_shared<GeModel>();
  submodel->SetSubgraphInstanceNameToModel("sub-graph", ge_model);
  auto sub_graph = std::make_shared<ComputeGraph>("sub_graph");
  submodel->SetRootGraph(sub_graph);
  submodel->SetModelType(PNE_ID_NPU);
  submodels["model_0"] = submodel;
  submodel->SetLogicDeviceId("0:0:1");
  std::map<std::string, std::vector<uint32_t>> device_index_to_rank_ids;

  ASSERT_EQ(FlowModelBuilder::AllocateRankId(graph, device_index_to_rank_ids, device_mapping, *flow_model), SUCCESS);
  ASSERT_EQ(FlowModelBuilder::AssignRankId(submodels, device_index_to_rank_ids, device_mapping, *flow_model), SUCCESS);
  ASSERT_TRUE(flow_model->GetDeviceToRankIds().empty());
  ASSERT_TRUE(flow_model->GetModelNameToClusterAndRankId().empty());
  ASSERT_TRUE(flow_model->GetGroupNameToRankIds().empty());

  graph->SetExtAttr("_hcom_groups", group_name_to_device_ids);
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, device_mapping);

  ASSERT_EQ(FlowModelBuilder::AllocateRankId(graph, device_index_to_rank_ids, device_mapping, *flow_model), SUCCESS);
  ASSERT_FALSE(flow_model->GetDeviceToRankIds().empty());
  ASSERT_FALSE(flow_model->GetGroupNameToRankIds().empty());
  EXPECT_EQ(flow_model->GetHcomClusterDescs().at(flow_model->GetModelName()).name, flow_model->GetModelName());

  //  offload modified, 半自动场景，sub_graph没有device_index，跳过HOST_CPU的AssignRankId
  ASSERT_EQ(FlowModelBuilder::AssignRankId(submodels, device_index_to_rank_ids, device_mapping, *flow_model), SUCCESS);
  ASSERT_TRUE(flow_model->GetModelNameToClusterAndRankId().empty());

  // offload modified, master/slave 场景下的HOST_CPU 对应的id_vec为空
  AttrUtils::SetStr(sub_graph, ATTR_NAME_DEVICE_INDEX,
                    tp::TensorParallelAttrs::ToJson(tp::DeviceIndex{PNE_ID_CPU, std::vector<int32_t>{0, 0, 1}}));
  ASSERT_EQ(FlowModelBuilder::AssignRankId(submodels, device_index_to_rank_ids, device_mapping, *flow_model), SUCCESS);
  ASSERT_TRUE(flow_model->GetModelNameToClusterAndRankId().empty());
  AttrUtils::SetStr(sub_graph, ATTR_NAME_DEVICE_INDEX,
                    tp::TensorParallelAttrs::ToJson(tp::DeviceIndex{PNE_ID_NPU, std::vector<int32_t>{0, 0, 0}}));
  ASSERT_EQ(FlowModelBuilder::AssignRankId(submodels, device_index_to_rank_ids, device_mapping, *flow_model), SUCCESS);
  ASSERT_FALSE(flow_model->GetModelNameToClusterAndRankId().empty());

  ASSERT_EQ(FlowModelBuilder::AllocateRankId(graph, device_index_to_rank_ids, device_mapping, *flow_model), FAILED);
  std::string rank_mapping;
  GetThreadLocalContext().GetOption(OPTION_EXEC_HCOM_RANK_MAPPING, rank_mapping);
  ASSERT_FALSE(rank_mapping.empty());
  nlohmann::basic_json json_result;
  ASSERT_NO_THROW(json_result = nlohmann::json::parse(rank_mapping));
  (void)json_result;
}

TEST_F(FlowModelBuilderTest, BuildWithAutoDeploy) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);

  auto init_graph = std::make_shared<ComputeGraph>("init");
  ComputeGraphPtr train_graph = std::make_shared<ComputeGraph>("train");
  ASSERT_EQ(GraphUtils::CopyComputeGraph(init_graph, train_graph), GRAPH_SUCCESS);
  char path[256];
  realpath((partition_path + "graph_parallel_option_auto_config.json").c_str(), path);
  std::cout << path << std::endl;
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);

  FlowModelBuilder flow_model_builder;
  ASSERT_EQ(flow_model_builder.InitForGraphParallel(nullptr), SUCCESS);
  bool is_partitioned = false;
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    return SUSPEND;
  };
  ASSERT_EQ(flow_model_builder.PartitionByAutoDeploy({}, init_graph, is_partitioned), SUSPEND);
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
      ComputeGraphPtr &compute_graph) -> Status {
    return SUCCESS;
  };

  // node deployment not found
  ASSERT_EQ(flow_model_builder.PartitionByAutoDeploy({}, train_graph, is_partitioned), SUCCESS);
  flow_model_builder.Finalize();
  mock_gen_deploy_plan = nullptr;
}

TEST_F(FlowModelBuilderTest, BuildWithAutoDeploy_Master_Slave_Load_With_Q) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);

  DEF_GRAPH(init) {
    auto data0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3, 4});
    auto data1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3, 4});
    auto add_op = OP_CFG(ADD).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3, 4});
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3, 4});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("add_op", add_op)->EDGE(0, 0)->NODE("net_output", net_output));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("add_op", add_op));
  };
  auto init_graph = ToComputeGraph(init);

  ComputeGraphPtr train_graph = std::make_shared<ComputeGraph>("train");
  ASSERT_EQ(GraphUtils::CopyComputeGraph(init_graph, train_graph), GRAPH_SUCCESS);
  char path[256];
  realpath((partition_path + "graph_parallel_option_auto_config.json").c_str(), path);
  std::cout << path << std::endl;
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  GetThreadLocalContext().SetGraphOption(options_map);

  FlowModelBuilder flow_model_builder;
  ASSERT_EQ(flow_model_builder.InitForGraphParallel(nullptr), SUCCESS);
  bool is_partitioned = false;
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    return SUSPEND;
  };
  ASSERT_EQ(flow_model_builder.PartitionByAutoDeploy({}, init_graph, is_partitioned), SUSPEND);
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) -> Status {
    return SUCCESS;
  };

  // node deployment not found
  ASSERT_EQ(flow_model_builder.PartitionByAutoDeploy({}, train_graph, is_partitioned), SUCCESS);
  for (const auto &node : train_graph->GetDirectNode()) {
    if (node->GetType() != DATA) {
      continue;
    }
    std::string node_deployment_attr_json;
    (void)AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_attr_json);
    tp::NodeDeployment node_deployment;
    tp::TensorParallelAttrs::FromJson(node_deployment_attr_json, node_deployment);
    ASSERT_EQ(node_deployment.devices.size(), 1);
    ASSERT_EQ(node_deployment.devices[0].engine_type,PNE_ID_CPU);
    ASSERT_EQ(node_deployment.devices[0].indices, std::vector(3, 0));
    const auto &tensor_desc = node->GetOpDesc()->MutableOutputDesc(0U);
    std::string tensor_deployment_attr_json;
    (void)AttrUtils::GetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_attr_json);
    tp::TensorDeployment tensor_deployment;
    tp::TensorParallelAttrs::FromJson(tensor_deployment_attr_json, tensor_deployment);
    ASSERT_EQ(tensor_deployment.shard_deployment.device_indices_each_slice[0], node_deployment.devices);
    ASSERT_EQ(tensor_deployment.shard_deployment.axis_slices.size(), 4);
    ASSERT_EQ(tensor_deployment.shard_deployment.axis_slices[0][0].end, 1);
    ASSERT_EQ(tensor_deployment.shard_deployment.axis_slices[1][0].end, 2);
    ASSERT_EQ(tensor_deployment.shard_deployment.axis_slices[2][0].end, 3);
    ASSERT_EQ(tensor_deployment.shard_deployment.axis_slices[3][0].end, 4);
  }
  flow_model_builder.Finalize();
  mock_gen_deploy_plan = nullptr;
  RuntimeStub::Reset();
}

TEST_F(FlowModelBuilderTest, BuildWithSemiAutoDeploy) {
  ExecutionRuntime::SetExecutionRuntime(MakeShared<MockExecutionRuntime>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
  std::map<tp::DeviceIndex, std::vector<int32_t>> result;
  for (int32_t j = 0; j < 4; ++j) {
    result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
    result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
  }
  auto init_graph = std::make_shared<ComputeGraph>("init");
  init_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, result);
  AttrUtils::SetStr(init_graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  ComputeGraphPtr train_graph = std::make_shared<ComputeGraph>("train");
  train_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, result);
  ASSERT_EQ(GraphUtils::CopyComputeGraph(init_graph, train_graph), GRAPH_SUCCESS);
  char path[256];
  realpath((partition_path + "graph_parallel_option_manual_config_tp.json").c_str(), path);
  std::cout << path << std::endl;
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  options_map.emplace(RUN_FLAG, "1");
  GetThreadLocalContext().SetGraphOption(options_map);

  auto session_id = 1;
  MockExecutor executor;
  FlowModelBuilder flow_model_builder;
  ASSERT_EQ(flow_model_builder.InitForGraphParallel(&executor), SUCCESS);
  HeterogeneousVarManager::Initialize(session_id);
  bool is_partitioned = false;
  mock_tp_split = [](const std::map<std::string, std::string> &options, GraphParallelOption &graph_options,
                     ComputeGraphPtr &compute_graph) { return SUSPEND; };

  auto graph_node = MakeShared<GraphNode>(0);
  auto flow_model = MakeShared<FlowModel>(init_graph);
  graph_node->SetFlowModel(flow_model);
  graph_node->SetComputeGraph(init_graph);
  flow_model_builder.graph_parallel_manager_->build_graph_func_(init_graph, graph_node, flow_model);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  NPUProcessNodeEngine npu_engine;
  npu_engine.SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  PneModelBuilder pne_model_builder(npu_engine, init_graph, options_map);
  // init graph, return SUSPEND
  std::map<std::string, std::string> options;
  ASSERT_EQ(flow_model_builder.PartitionBySemiAutoDeploy(options, init_graph, is_partitioned), SUSPEND);
  mock_tp_split = nullptr;
  // train graph, return SUCCESS
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) -> Status { return SUCCESS; };
  ASSERT_EQ(flow_model_builder.PartitionBySemiAutoDeploy(options, train_graph, is_partitioned), SUCCESS);
  flow_model_builder.Finalize();
  mock_gen_deploy_plan = nullptr;
  EXPECT_EQ(call_func_name_map[kTensorSplitFuncName], std::string("MdeGraphParallelOptimize"));
}

TEST_F(FlowModelBuilderTest, BuildModel_DataFlowGraph_SUCCESS) {

  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options[OPTION_NUMA_CONFIG] =
        R"({"cluster":[{"cluster_nodes":[{"is_local":true, "item_list":[{"item_id":0}], "node_id":0, "node_type":"ATLAS300"}]}],"item_def":[{"aic_type":"[DAVINCI_V100:10]","item_type":"","memory":"[DDR:80GB]","resource_type":"Ascend"}],"node_def":[{"item_type":"","links_mode":"TCP:128Gb","node_type":"ATLAS300","resource_type":"X86","support_links":"[ROCE]"}]})";
  }
  DEF_GRAPH(flow_graph) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node1 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node2 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto net_output = OP_CFG("NetOutput").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0)->EDGE(0, 0)->NODE("node1", node1));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("node0", node0)->EDGE(1, 1)->NODE("node1", node1));
    CHAIN(NODE("node1", node1)->EDGE(0, 0)->NODE("node2", node2));
    CHAIN(NODE("node1", node1)->EDGE(0, 1)->NODE("node2", node2));
    CHAIN(NODE("node2", node2)->EDGE(0, 0)->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(flow_graph);
  EXPECT_EQ(AttrUtils::SetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  auto pp0 = dataflow::ProcessPoint();
  pp0.set_name("pp0");
  pp0.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp0_config_file = "./pp0_config.json";
  std::string target_bin_path = "./libxxx.so";
  {
    nlohmann::json pp0_cfg_json = {
        {"workspace", "./temp"}, {"target_bin", "libxxx.so"},          {"input_num", 2},
        {"output_num", 2},       {"cmakelist_path", "CMakeLists.txt"}, {"func_list", {{{"func_name", "func1"}}}}};
    std::ofstream json_file(pp0_config_file);
    json_file << pp0_cfg_json << std::endl;
    std::ofstream target_bin(target_bin_path);
    target_bin << target_bin_path;
  }
  pp0.set_compile_cfg_file(pp0_config_file);
  std::string pp0_str;
  pp0.SerializeToString(&pp0_str);
  std::vector<std::string> pp0_attr{pp0_str};
  auto node0 = root_graph->FindNode("node0");
  auto op_desc0 = node0->GetOpDesc();
  AttrUtils::SetListStr(op_desc0, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);
  ASSERT_TRUE(AttrUtils::SetInt(op_desc0, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  ASSERT_TRUE(AttrUtils::SetInt(op_desc0, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  auto pp1 = dataflow::ProcessPoint();
  pp1.set_name("pp1");
  pp1.set_type(dataflow::ProcessPoint_ProcessPointType_GRAPH);
  std::string pp1_config_file = "./pp1_config.json";
  {
    nlohmann::json pp1_cfg_json = {
        {"inputs_tensor_desc",
         {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}, {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}}};
    std::ofstream json_file(pp1_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  pp1.set_compile_cfg_file(pp1_config_file);
  pp1.add_graphs("pp1");
  auto pp1_input0 = pp1.add_in_edges();
  pp1_input0->set_node_name("node1");
  pp1_input0->set_index(0);
  auto pp1_input1 = pp1.add_in_edges();
  pp1_input1->set_node_name("node1");
  pp1_input1->set_index(1);
  auto pp1_output0 = pp1.add_out_edges();
  pp1_output0->set_node_name("node1");
  pp1_output0->set_index(0);
  std::string pp1_str;
  pp1.SerializeToString(&pp1_str);
  std::vector<std::string> pp1_attr{pp1_str};
  auto node1 = root_graph->FindNode("node1");
  auto op_desc1 = node1->GetOpDesc();
  AttrUtils::SetListStr(op_desc1, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp1_attr);
  ASSERT_TRUE(AttrUtils::SetInt(op_desc1, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  ASSERT_TRUE(AttrUtils::SetInt(op_desc1, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  ASSERT_TRUE(AttrUtils::SetBool(op_desc1, ATTR_NAME_FLOW_ATTR, true));
  ASSERT_TRUE(AttrUtils::SetInt(op_desc1, ATTR_NAME_FLOW_ATTR_DEPTH, 99));
  ASSERT_TRUE(AttrUtils::SetStr(op_desc1, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO"));
  DEF_GRAPH(sub_graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto sub_graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(sub_graph_def));
  (void)AttrUtils::SetStr(sub_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  sub_graph->SetParentNode(node1);
  sub_graph->SetParentGraph(root_graph);
  sub_graph->SetName("pp1");
  root_graph->AddSubgraph("pp1", sub_graph);

  dataflow::ProcessPoint pp2;
  pp2.set_name("func_invoke_graph_pp");
  pp2.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp2_config_file = "./pp2_config.json";
  {
    nlohmann::json pp2_cfg_json = {{"workspace", "./temp"},
                                   {"target_bin", "libxxx.so"},
                                   {"input_num", 2},
                                   {"output_num", 1},
                                   {"cmakelist_path", "CMakeLists.txt"},
                                   {"func_list",
                                    {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
                                     {{"func_name", "func2"}, {"inputs_index", {1}}, {"outputs_index", {0}}}}}};
    std::ofstream json_file(pp2_config_file);
    json_file << pp2_cfg_json << std::endl;
  }
  pp2.set_compile_cfg_file(pp2_config_file);

  auto pp3 = dataflow::ProcessPoint();
  pp3.set_name("pp3");
  pp3.set_type(dataflow::ProcessPoint_ProcessPointType_FLOW_GRAPH);

  pp1.set_name("invoked_graph_pp");
  pp1.set_graphs(0 ,"invoked_graph_pp");
  pp3.set_name("invoked_flow_graph_pp");
  pp3.add_graphs("invoked_flow_graph_pp");
  auto invoke_pps = pp2.mutable_invoke_pps();
  (*invoke_pps)["invoked_graph_pp"] = pp1;
  (*invoke_pps)["invoked_flow_graph_pp"] = pp3;
  std::string pp2_str;
  pp2.SerializeToString(&pp2_str);
  std::vector<std::string> pp2_attr{pp2_str};
  auto node2 = root_graph->FindNode("node2");
  auto op_desc2 = node2->GetOpDesc();
  AttrUtils::SetListStr(op_desc2, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp2_attr);
  ASSERT_TRUE(AttrUtils::SetInt(op_desc2, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  ASSERT_TRUE(AttrUtils::SetInt(op_desc2, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  DEF_GRAPH(invoked_graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("node0", node0));
  };
  auto invoked_graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(invoked_graph_def));
  (void)AttrUtils::SetStr(invoked_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  (void)AttrUtils::SetBool(invoked_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true);
  auto pp4 = dataflow::ProcessPoint();
  pp4.set_name("pp0");
  pp4.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp4_config_file = "./pp4_config.json";
  std::string target_bin_path1 = "./libxxx.so";
  {
    nlohmann::json pp4_cfg_json = {
        {"workspace", "./temp"}, {"target_bin", "libxxx.so"},          {"input_num", 2},
        {"output_num", 1},       {"cmakelist_path", "CMakeLists.txt"}, {"func_list", {{{"func_name", "func2"}}}}};
    std::ofstream json_file(pp4_config_file);
    json_file << pp4_cfg_json << std::endl;
    std::ofstream target_bin1(target_bin_path1);
    target_bin1 << target_bin_path1;
  }
  pp4.set_compile_cfg_file(pp4_config_file);
  std::string pp4_str;
  pp4.SerializeToString(&pp4_str);
  std::vector<std::string> pp4_attr{pp4_str};

  auto func_node0 = invoked_graph->FindNode("node0");
  AttrUtils::SetListStr(func_node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp4_attr);
  DEF_GRAPH(sub_graph_def1) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto sub_graph1 = GraphUtilsEx::GetComputeGraph(ToGeGraph(sub_graph_def1));
  (void)AttrUtils::SetStr(sub_graph1, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  sub_graph1->SetParentNode(node2);
  sub_graph1->SetParentGraph(root_graph);
  sub_graph1->SetName("invoked_graph_pp");
  invoked_graph->SetParentNode(node2);
  invoked_graph->SetParentGraph(root_graph);
  invoked_graph->SetName("invoked_flow_graph_pp");
  root_graph->AddSubgraph("invoked_flow_graph_pp", invoked_graph);
  root_graph->AddSubgraph("invoked_graph_pp", sub_graph1);

  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  flow_model_builder.process_node_engines_[PNE_ID_UDF] = std::make_shared<UdfProcessNodeEngine>();
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  EXPECT_TRUE(CheckFlowModelIsFlattened(flow_model));
  remove(pp0_config_file.c_str());
  remove(pp1_config_file.c_str());
  remove(pp2_config_file.c_str());
  remove(pp4_config_file.c_str());
  remove(target_bin_path.c_str());
  remove(target_bin_path1.c_str());
}

TEST_F(FlowModelBuilderTest, BuildModel_DataFlowGraph_FAILED) {

  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options[OPTION_NUMA_CONFIG] =
        R"({"cluster":[{"cluster_nodes":[{"is_local":true, "item_list":[{"item_id":0}], "node_id":0, "node_type":"ATLAS300"}]}],"item_def":[{"aic_type":"[DAVINCI_V100:10]","item_type":"","memory":"[DDR:80GB]","resource_type":"Ascend"}],"node_def":[{"item_type":"","links_mode":"TCP:128Gb","node_type":"ATLAS300","resource_type":"X86","support_links":"[ROCE]"}]})";
  }
  DEF_GRAPH(flow_graph) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto net_output = OP_CFG("NetOutput").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0)->EDGE(0, 0)->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(flow_graph);
  EXPECT_EQ(AttrUtils::SetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  auto pp0 = dataflow::ProcessPoint();
  pp0.set_name("pp0");
  pp0.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp0_config_file = "./pp0_config.json";
  std::string target_bin_path = "./libxxx.so";
  {
    nlohmann::json pp0_cfg_json = {
        {"workspace", "./temp"}, {"target_bin", "libxxx.so"},          {"input_num", 1},
        {"output_num", 1},       {"cmakelist_path", "CMakeLists.txt"},
        {"func_list", {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}}}}};
    std::ofstream json_file(pp0_config_file);
    json_file << pp0_cfg_json << std::endl;
    std::ofstream target_bin(target_bin_path);
    target_bin << target_bin_path;
  }
  pp0.set_compile_cfg_file(pp0_config_file);
  auto pp1 = dataflow::ProcessPoint();
  pp1.set_name("pp1");
  pp1.set_type(dataflow::ProcessPoint_ProcessPointType_FLOW_GRAPH);

  pp1.set_name("invoked_flow_graph_pp");
  pp1.add_graphs("invoked_flow_graph_pp");
  auto invoke_pps = pp0.mutable_invoke_pps();
  (*invoke_pps)["invoked_flow_graph_pp"] = pp1;
  std::string pp0_str;
  pp0.SerializeToString(&pp0_str);
  std::vector<std::string> pp0_attr{pp0_str};
  auto node0 = root_graph->FindNode("node0");
  auto op_desc0 = node0->GetOpDesc();
  AttrUtils::SetListStr(op_desc0, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);
  ASSERT_TRUE(AttrUtils::SetInt(op_desc0, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));
  ASSERT_TRUE(AttrUtils::SetInt(op_desc0, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0));

  auto sub_graph = ToComputeGraph(flow_graph);
  (void)AttrUtils::SetStr(sub_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  (void)AttrUtils::SetBool(sub_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true);
  auto dep1_node0 = sub_graph->FindNode("node0");
  AttrUtils::SetListStr(dep1_node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);

  auto sub_graph1 = ToComputeGraph(flow_graph);
  (void)AttrUtils::SetStr(sub_graph1, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  (void)AttrUtils::SetBool(sub_graph1, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true);
  auto dep2_node0 = sub_graph1->FindNode("node0");
  AttrUtils::SetListStr(dep2_node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);

  auto sub_graph2 = ToComputeGraph(flow_graph);
  (void)AttrUtils::SetStr(sub_graph2, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  (void)AttrUtils::SetBool(sub_graph2, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true);
  auto dep3_node0 = sub_graph2->FindNode("node0");
  AttrUtils::SetListStr(dep3_node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);

  auto sub_graph3 = ToComputeGraph(flow_graph);
  (void)AttrUtils::SetStr(sub_graph3, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  (void)AttrUtils::SetBool(sub_graph3, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true);
  auto dep4_node0 = sub_graph3->FindNode("node0");
  AttrUtils::SetListStr(dep4_node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);

  auto sub_graph4 = ToComputeGraph(flow_graph);
  (void)AttrUtils::SetStr(sub_graph4, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  (void)AttrUtils::SetBool(sub_graph4, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true);
  auto dep5_node0 = sub_graph4->FindNode("node0");
  AttrUtils::SetListStr(dep5_node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);

  sub_graph4->SetParentNode(dep4_node0);
  sub_graph4->SetParentGraph(sub_graph3);
  sub_graph4->SetName("invoked_flow_graph_pp");
  sub_graph3->AddSubgraph("invoked_flow_graph_pp", sub_graph4);

  sub_graph3->SetParentNode(dep3_node0);
  sub_graph3->SetParentGraph(sub_graph2);
  sub_graph3->SetName("invoked_flow_graph_pp");
  sub_graph2->AddSubgraph("invoked_flow_graph_pp", sub_graph3);

  sub_graph2->SetParentNode(dep2_node0);
  sub_graph2->SetParentGraph(sub_graph1);
  sub_graph2->SetName("invoked_flow_graph_pp");
  sub_graph1->AddSubgraph("invoked_flow_graph_pp", sub_graph2);

  sub_graph1->SetParentNode(dep1_node0);
  sub_graph1->SetParentGraph(sub_graph);
  sub_graph1->SetName("invoked_flow_graph_pp");
  sub_graph->AddSubgraph("invoked_flow_graph_pp", sub_graph1);

  sub_graph->SetParentNode(node0);
  sub_graph->SetParentGraph(root_graph);
  sub_graph->SetName("invoked_flow_graph_pp");
  root_graph->AddSubgraph("invoked_flow_graph_pp", sub_graph);

  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  flow_model_builder.process_node_engines_[PNE_ID_UDF] = std::make_shared<UdfProcessNodeEngine>();
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  EXPECT_NE(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  remove(pp0_config_file.c_str());
  remove(target_bin_path.c_str());
}

TEST_F(FlowModelBuilderTest, BuildModel_Invoke_modelpp_SUCCESS) {

  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options[OPTION_NUMA_CONFIG] =
        R"({"cluster":[{"cluster_nodes":[{"is_local":true, "item_list":[{"item_id":0}], "node_id":0, "node_type":"ATLAS300"}]}],"item_def":[{"aic_type":"[DAVINCI_V100:10]","item_type":"","memory":"[DDR:80GB]","resource_type":"Ascend"}],"node_def":[{"item_type":"","links_mode":"TCP:128Gb","node_type":"ATLAS300","resource_type":"X86","support_links":"[ROCE]"}]})";
  }
  constexpr const char *compiler_config = "./temp/compiler_config.json";
  {
    nlohmann::json cpu_compiler_json = {
        {"compiler",
         {
             {
                 {"resource_type", "X86"},
                 {"toolchain", "/usr/bin/g++"},
             },
             {
                 {"resource_type", "Ascend"},
                 {"toolchain", "/usr/local/Ascend/hcc"},
             },
         }},
    };
    std::ofstream json_file(compiler_config);
    json_file << cpu_compiler_json << std::endl;
  }
  constexpr const char *udf_pp_config_file = "./temp/udf_pp_config.json";
  {
    nlohmann::json pp0_cfg_json = {{"workspace", "./temp"},
                                   {"target_bin", "libxxx.so"},
                                   {"input_num", 1},
                                   {"output_num", 1},
                                   {"cmakelist_path", "CMakeLists.txt"},
                                   {"compiler", compiler_config},
                                   {"func_list", {{{"func_name", "func1"}}}}};
    std::ofstream json_file(udf_pp_config_file);
    json_file << pp0_cfg_json << std::endl;
  }
  constexpr const char *deploy_info = "./temp/ut_deploy_info.json";
  {
    std::ofstream json_file(deploy_info);
    std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:0:0"
          }
        ]
      })";
    json_file << content << std::endl;
  }
  auto &ge_context = GetThreadLocalContext();
  const auto old_graph_options = ge_context.GetAllGraphOptions();
  std::map<std::string, std::string> graph_options = old_graph_options;
  graph_options["ge.experiment.data_flow_deploy_info_path"] = deploy_info;
  ge_context.SetGraphOption(graph_options);

  auto data0 = dflow::FlowData("Data0", 0);
  auto node0 = dflow::FlowNode("node0", 1, 1).SetInput(0, data0);

  auto invoked_model_pp0 =
      dflow::ModelPp("invoked_graph_pp0", PathUtils::Join({run_data_path, "origin_model/root_model.om"}).c_str());
  std::string pp_config_file = "./config.json";
  {
    nlohmann::json pp1_cfg_json = {{"invoke_model_fusion_inputs","0"}};
    std::ofstream json_file(pp_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  invoked_model_pp0.SetCompileConfig(pp_config_file.c_str());
  // function pp
  auto udf_pp = dflow::FunctionPp("udf_pp")
                    .SetCompileConfig(udf_pp_config_file)
                    .AddInvokedClosure("invoke_model_pp0", invoked_model_pp0);
  node0.AddPp(udf_pp);

  std::vector<dflow::FlowOperator> inputsOperator{data0};
  std::vector<dflow::FlowOperator> outputsOperator{node0};

  dflow::FlowGraph flow_graph("test_model_pp");
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  const auto &graph = flow_graph.ToGeGraph();
  const auto &comput_graph = GraphUtilsEx::GetComputeGraph(graph);
  (void) AttrUtils::SetStr(comput_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  uint32_t graph_id = 1U;
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, comput_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({comput_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  flow_model_builder.process_node_engines_[PNE_ID_UDF] = std::make_shared<UdfProcessNodeEngine>();
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(comput_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(comput_graph));
  FlowModelPtr flow_model;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), SUCCESS);
  ge_context.SetGraphOption(old_graph_options);
  (void)system("rm -rf pp_config_file");
}

TEST_F(FlowModelBuilderTest, DisableOptimizationsForTensorParallel_DefaultOption) {
  ParallelOptionParser::Instance().graph_parallel_option_.auto_deploy = true;
  const auto &orig_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> graph_options;
  GetThreadLocalContext().SetGraphOption(graph_options);
  FlowModelBuilder::DisableOptimizationsForTensorParallel();
  std::string option_value;
  GetThreadLocalContext().GetOption(OPTION_DISABLE_OPTIMIZATIONS, option_value);
  EXPECT_EQ(option_value, "RemoveSameConstPass");
  ParallelOptionParser::Instance().ResetStatus();
  GetThreadLocalContext().SetGraphOption(orig_graph_options);
}

TEST_F(FlowModelBuilderTest, DisableOptimizationsForTensorParallel_AlreadySet) {
  ParallelOptionParser::Instance().graph_parallel_option_.auto_deploy = true;
  const auto &orig_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> graph_options;
  std::vector<std::string> disable_optimizations{"Pass1", "Pass2"};
  graph_options[OPTION_DISABLE_OPTIMIZATIONS] =
      StringUtils::Join(disable_optimizations.cbegin(), disable_optimizations.cend(), ",");
  GetThreadLocalContext().SetGraphOption(graph_options);
  FlowModelBuilder::DisableOptimizationsForTensorParallel();
  std::string option_value;
  GetThreadLocalContext().GetOption(OPTION_DISABLE_OPTIMIZATIONS, option_value);
  EXPECT_EQ(option_value, "Pass1,Pass2");
  ParallelOptionParser::Instance().ResetStatus();
  GetThreadLocalContext().SetGraphOption(orig_graph_options);
}

TEST_F(FlowModelBuilderTest, DisableOptimizationsForTensorParallel_AlreadySetEmpty) {
  ParallelOptionParser::Instance().graph_parallel_option_.auto_deploy = true;
  const auto &orig_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> graph_options;
  graph_options[OPTION_DISABLE_OPTIMIZATIONS] = "";
  GetThreadLocalContext().SetGraphOption(graph_options);
  FlowModelBuilder::DisableOptimizationsForTensorParallel();
  std::string option_value;
  GetThreadLocalContext().GetOption(OPTION_DISABLE_OPTIMIZATIONS, option_value);
  EXPECT_EQ(option_value, "");
  ParallelOptionParser::Instance().ResetStatus();
  GetThreadLocalContext().SetGraphOption(orig_graph_options);
}

TEST_F(FlowModelBuilderTest, SuspendGraphSlicing) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
  FlowModelDeployPlanner flow_model_deploy_planner;
  auto graph = std::make_shared<ComputeGraph>("init_graph");
  ASSERT_EQ(flow_model_deploy_planner.SliceSuspendGraph(graph), SUCCESS);
}

TEST_F(FlowModelBuilderTest, CheckToDeviceIdAndToDeviceAndEngine) {
  std::vector<int32_t> id_vec {0, 0, 1, 0};
  std::string npu_engine = PNE_ID_NPU;
  std::string cpu_engine = PNE_ID_CPU;
  ASSERT_EQ(FlowModelBuilder::ToDeviceId(id_vec, npu_engine), "0:0:1:0");
  ASSERT_EQ(FlowModelBuilder::ToDeviceId(id_vec, cpu_engine), "0:0:-1:0");
  ASSERT_EQ(FlowModelBuilder::ToDeviceIdAndEngine(id_vec, npu_engine), "0:0:1:0:NPU");
  ASSERT_EQ(FlowModelBuilder::ToDeviceIdAndEngine(id_vec, cpu_engine), "0:0:1:0:HOST_CPU");
}

TEST_F(FlowModelBuilderTest, UpdateDeployInfo_SUCCESS) {
  DEF_GRAPH(graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(graph_def));
  std::string logic_device_id0 = "0:0:0";
  GeRootModelPtr ge_model = MakeShared<GeRootModel>();
  ASSERT_EQ(ge_model->Initialize(graph), SUCCESS);
  ASSERT_NE(ge_model, nullptr);
  ASSERT_EQ(ge_model->SetLogicDeviceId(logic_device_id0), SUCCESS);
  ASSERT_EQ(ge_model->GetLogicDeviceId(), logic_device_id0);
  FlowModelPtr flow_model = MakeShared<FlowModel>(graph);
  ASSERT_NE(ge_model, nullptr);
  flow_model->AddSubModel(ge_model, PNE_ID_NPU);
  std::string logic_device_id1 = "0:0:1";
  ASSERT_EQ(AttrUtils::SetStr(graph, ATTR_NAME_LOGIC_DEV_ID, logic_device_id1), true);
  FlowModelBuilder builder;
  ASSERT_EQ(builder.UpdateDeployInfo(graph, flow_model), SUCCESS);
  ASSERT_EQ(ge_model->GetLogicDeviceId(), logic_device_id1);
}

TEST_F(FlowModelBuilderTest, MakeInputTensors_by_inputshape_range_success) {
  DEF_GRAPH(graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {-1, 2, -1});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {-1, -1, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(graph_def));
  FlowModelBuilder builder;
  std::map<std::string, std::string> options;
  options["ge.exec.dynamicGraphExecuteMode"] = "dynamic_execute";
  std::vector<GeTensor> input_tensors;
  ASSERT_EQ(builder.MakeInputTensors(graph, options, input_tensors), SUCCESS);
  input_tensors.clear();
  options["ge.exec.dataInputsShapeRange"] = "[1~3,2,-1],[2~3,-1,3]";
  input_tensors.clear();
  ASSERT_EQ(builder.MakeInputTensors(graph, options, input_tensors), SUCCESS);
  ASSERT_EQ(input_tensors.size(), 2);
  std::vector<int64_t> v1 = {1, 2, 0};
  std::vector<int64_t> v2 = {2, 0, 3};
  ASSERT_EQ(input_tensors[0].GetTensorDesc().GetShape().GetDims(), v1);
  ASSERT_EQ(input_tensors[1].GetTensorDesc().GetShape().GetDims(), v2);
}

TEST_F(FlowModelBuilderTest, BuildModel_Failed) {

  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options[OPTION_NUMA_CONFIG] =
        R"({"cluster":[{"cluster_nodes":[{"is_local":true, "item_list":[{"item_id":0}], "node_id":0, "node_type":"ATLAS300"}]}],"item_def":[{"aic_type":"[DAVINCI_V100:10]","item_type":"","memory":"[DDR:80GB]","resource_type":"Ascend"}],"node_def":[{"item_type":"","links_mode":"TCP:128Gb","node_type":"ATLAS300","resource_type":"X86","support_links":"[ROCE]"}]})";
  }
  class MockMmpaOpen : public MockMmpa {
   public:
    MOCK_METHOD(INT32, Open2, (const CHAR *path_name, INT32 flags, MODE mode));
  };
  auto data0 = dflow::FlowData("Data0", 0);
  auto node0 = dflow::FlowNode("node0", 1, 1).SetInput(0, data0);
  // function pp
  auto pp0 = dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
  {
    nlohmann::json pp0_cfg_json = {
        {"workspace", "./temp"}, {"target_bin", "libxxx.so"},          {"input_num", 1},
        {"output_num", 1},       {"cmakelist_path", "CMakeLists.txt"}, {"func_list", {{{"func_name", "func1"}}}}};
    std::ofstream json_file("./pp0_config.json");
    json_file << pp0_cfg_json << std::endl;
  }
  node0.AddPp(pp0);
  std::vector<dflow::FlowOperator> inputsOperator{data0};
  std::vector<dflow::FlowOperator> outputsOperator{node0};
  dflow::FlowGraph flow_graph("flow_graph");
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  auto root_graph = GraphUtilsEx::GetComputeGraph(flow_graph.ToGeGraph());
  (void)AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "00");
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  EXPECT_EQ(graph_manager.AddGraphForBuild(graph_id, root_graph, {}), SUCCESS);

  auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
  npu_engine->SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  FlowModelBuilder flow_model_builder;
  GraphPrepare graph_prepare;
  flow_model_builder.Initialize({root_graph}, &graph_prepare, nullptr);
  flow_model_builder.enable_heterogeneous_ = true;
  flow_model_builder.process_node_engines_[PNE_ID_NPU] = npu_engine;
  flow_model_builder.process_node_engines_[PNE_ID_UDF] = std::make_shared<UdfProcessNodeEngine>();
  map<string, string> options;
  EXPECT_EQ(ge::GELib::Initialize(options), SUCCESS);

  auto graph_node = std::make_shared<GraphNode>(graph_id);
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  FlowModelPtr flow_model;
  auto mock = std::make_shared<MockMmpaOpen>();
  MmpaStub::GetInstance().SetImpl(mock);
  using ::testing::_;
  auto fd0 = open("./temp/CMakeLists.txt", O_WRONLY);
  EXPECT_CALL(*mock, Open2(_, _, _)).WillOnce(Return(fd0)).WillRepeatedly(Return(100));
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model), FAILED);
  remove("./pp0_config.json");
}

TEST_F(FlowModelBuilderTest, SetDefaultHcclOption) {
  auto graph_options_bak = GetThreadLocalContext().GetAllGraphOptions();
  FlowModelBuilder builder;
  const std::string fake_rank_table = "logic_rank_table";
  const std::string fake_group_namne = "group_name_table";
  const std::string soc_version = "Ascend310P3";
  const std::string fake_config_str = "numa_config";
  HcclOfflineOptionBuilder::Instance().inited_ = true;
  HcclOfflineOptionBuilder::Instance().logic_rank_table_ = fake_rank_table;
  HcclOfflineOptionBuilder::Instance().group_name_table_ = fake_group_namne;
  HcclOfflineOptionBuilder::Instance().soc_version_ = soc_version;
  HcclOfflineOptionBuilder::Instance().numa_config_str_ = fake_config_str;
  builder.SetDefaultHcclOptions();

  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  ASSERT_EQ(graph_options.count(OPTION_EXEC_RANK_TABLE), 1UL);
  EXPECT_EQ(graph_options[OPTION_EXEC_RANK_TABLE], fake_rank_table);
  ASSERT_EQ(graph_options.count(OPTION_EXEC_HCOM_GROUPLIST), 1UL);
  EXPECT_EQ(graph_options[OPTION_EXEC_HCOM_GROUPLIST], fake_group_namne);
  ASSERT_EQ(graph_options.count(OPTION_HCCL_COMPILER_OFFLINE), 1UL);
  EXPECT_EQ(graph_options[OPTION_HCCL_COMPILER_OFFLINE], "1");
  ASSERT_EQ(graph_options.count(SOC_VERSION), 1UL);
  EXPECT_EQ(graph_options[SOC_VERSION], soc_version);
  auto &global_options = GetMutableGlobalOptions();
  ASSERT_EQ(global_options.count(OPTION_NUMA_CONFIG), 1UL);
  EXPECT_EQ(global_options[OPTION_NUMA_CONFIG], fake_config_str);
  global_options.erase(OPTION_NUMA_CONFIG);
  GetThreadLocalContext().SetGraphOption(graph_options_bak);
}

TEST_F(FlowModelBuilderTest, BuildHeterogeneousModel_PostProcessMutiGraph) {
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  const std::string model_relation_path = "./fake_relation.json";
  const std::string model_relation_real_path = RealPath(model_relation_path.c_str());
  auto graph_options_new = graph_options;
  graph_options_new[MODEL_RELATION_CONFIG] = model_relation_real_path;
  ge::GetThreadLocalContext().SetGraphOption(graph_options_new);

  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("model1");
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph);
  PneModelPtr submodel = MakeShared<ge::FlowModel>(graph);
  std::map<std::string, PneModelPtr> models;
  models["model1"] = submodel;
  flow_model->SetSubmodels(models);
  FlowModelBuilder flow_model_builder;

  std::shared_ptr<OfflineModelRelation> offline_model_relation = std::make_shared<OfflineModelRelation>();
  OfflineModelConfigParser::Instance().relation_path_to_relation_[model_relation_real_path] = offline_model_relation;
  offline_model_relation->submodel_name_to_info_["model1"].model_type = PNE_ID_CPU;
  offline_model_relation->submodel_name_to_info_["model1"].rank_id = 0;
  offline_model_relation->submodel_name_to_info_["model1"].deploy_logic_device_ids = {0, 0, 1};
  EXPECT_EQ(flow_model_builder.PostProcessMultiGraphs(flow_model), SUCCESS);
  offline_model_relation->with_hcom_info_ = true;
  offline_model_relation->submodel_name_to_info_["model1"].submodel_instance_id = 0;
  offline_model_relation->model_instance_id_to_rank_id_[0] = 0;
  EXPECT_EQ(flow_model_builder.PostProcessMultiGraphs(flow_model), SUCCESS);
  EXPECT_EQ(flow_model->GetGroupNameToRankIds().empty(), true);
  OfflineModelConfigParser::Instance().Reset();
}

TEST_F(FlowModelBuilderTest, UpdateOptionsIfLoadWithQ) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  auto graph_options_bak = GetThreadLocalContext().GetAllGraphOptions();
  graph_options_bak[OPTION_GRAPH_IO_MEM_ALLOC_MODE] = "ByGE";
  GetThreadLocalContext().SetGraphOption(graph_options_bak);
  FlowModelBuilder builder;
  builder.UpdateOptionsIfLoadWithQ();

  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  ASSERT_EQ(graph_options.count(OPTION_GRAPH_IO_MEM_ALLOC_MODE), 0UL);
  RuntimeStub::Reset();
}

TEST_F(FlowModelBuilderTest, BuildWithSemiAutoDeployO2CheckCallFunc) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
  auto init_graph = std::make_shared<ComputeGraph>("init");
  AttrUtils::SetStr(init_graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  ComputeGraphPtr train_graph = std::make_shared<ComputeGraph>("train");
  ASSERT_EQ(GraphUtils::CopyComputeGraph(init_graph, train_graph), GRAPH_SUCCESS);
  char path[256];
  realpath((partition_path + "graph_parallel_option_manual_config_tp_o2.json").c_str(), path);
  std::cout << path << std::endl;
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  options_map.emplace(RUN_FLAG, "1");
  GetThreadLocalContext().SetGraphOption(options_map);

  auto session_id = 1;
  MockExecutor executor;
  FlowModelBuilder flow_model_builder;
  ASSERT_EQ(flow_model_builder.InitForGraphParallel(&executor), SUCCESS);
  HeterogeneousVarManager::Initialize(session_id);
  bool is_partitioned = false;
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options, ComputeGraphPtr &compute_graph) {
    return SUSPEND;
  };

  GraphManager graph_manager;
  graph_manager.graph_rebuild_state_ctrl_ = MakeShared<GraphRebuildStateCtrl>();
  NPUProcessNodeEngine npu_engine;
  npu_engine.SetImpl(std::make_shared<MockNpuEngineImpl>(&graph_manager));
  PneModelBuilder pne_model_builder(npu_engine, init_graph, options_map);
  // init graph, return SUSPEND
  std::map<std::string, std::string> options;
  ASSERT_EQ(flow_model_builder.PartitionBySemiAutoDeploy(options, init_graph, is_partitioned),
            SUSPEND);

  // train graph, return SUCCESS
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) -> Status { return SUCCESS; };
  ASSERT_EQ(flow_model_builder.PartitionBySemiAutoDeploy(options, train_graph, is_partitioned),
            SUCCESS);
  flow_model_builder.Finalize();
  EXPECT_EQ(call_func_name_map[kTensorSplitFuncName], std::string("GenCustomDeployPlan"));
  mock_gen_deploy_plan = nullptr;
}

TEST_F(FlowModelBuilderTest, MergeFlowModel) {
  auto graph = MakeShared<ComputeGraph>("dumb");
  auto root_flow_model = MakeShared<FlowModel>(graph);

  HcomClusterDesc hcom_cluster_desc;
  hcom_cluster_desc.name = "hcom_desc_0";
  hcom_cluster_desc.device_to_rank_ids["0:0:0:0"].emplace_back(0);
  hcom_cluster_desc.device_to_rank_ids["0:0:0:1"].emplace_back(1);
  hcom_cluster_desc.group_name_to_rank_ids["group0"] = std::vector<uint32_t>{0, 1};

  HcomClusterDesc hcom_cluster_desc_1;
  hcom_cluster_desc.name = "hcom_desc_1";
  hcom_cluster_desc.device_to_rank_ids["0:0:1:0"].emplace_back(0);
  hcom_cluster_desc.device_to_rank_ids["0:0:1:1"].emplace_back(1);
  hcom_cluster_desc.group_name_to_rank_ids["group0"] = std::vector<uint32_t>{0, 1};

  std::map<std::string, std::pair<std::string, uint32_t>> model_name_to_cluster_and_rank_id;
  model_name_to_cluster_and_rank_id["sub_sub_0"] = std::make_pair("hcom_desc_0", 0);
  model_name_to_cluster_and_rank_id["sub_sub_1"] = std::make_pair("hcom_desc_0", 1);

  // test merge empty hcom desc
  auto sub_flow_model = MakeShared<FlowModel>(graph);
  EXPECT_EQ(root_flow_model->MergeHcomClusterInfo(*sub_flow_model), SUCCESS);  // empty hcom desc

  // test merge one hcom desc
  sub_flow_model->SetModelName("submodel1");
  std::map<std::string, HcomClusterDesc> hcom_cluster_descs;
  hcom_cluster_descs["hcom_desc_0"] = hcom_cluster_desc;
  sub_flow_model->SetHcomClusterDescs(hcom_cluster_descs);
  sub_flow_model->SetModelNameToClusterAndRankId(model_name_to_cluster_and_rank_id);
  EXPECT_EQ(root_flow_model->MergeHcomClusterInfo(*sub_flow_model), SUCCESS);
  EXPECT_EQ(root_flow_model->GetHcomClusterDescs().size(), 1);
  EXPECT_EQ(root_flow_model->GetModelNameToClusterAndRankId().size(), 2);
  EXPECT_EQ(sub_flow_model->GetHcomClusterDescs().size(), 0);
  EXPECT_EQ(sub_flow_model->GetModelNameToClusterAndRankId().size(), 0);

  // test merge another hcom desc, same hcom desc name but different value
  auto error_hcom_cluster_desc = hcom_cluster_desc;
  error_hcom_cluster_desc.device_to_rank_ids.clear();
  std::map<std::string, HcomClusterDesc> error_hcom_cluster_descs;
  error_hcom_cluster_descs["hcom_desc_0"] = error_hcom_cluster_desc;
  sub_flow_model->SetHcomClusterDescs(error_hcom_cluster_descs);
  EXPECT_EQ(root_flow_model->MergeHcomClusterInfo(*sub_flow_model), PARAM_INVALID);

  // test merge another hcom desc, same hcom desc, but model name already exists
  sub_flow_model->SetHcomClusterDescs(hcom_cluster_descs);
  sub_flow_model->SetModelNameToClusterAndRankId(model_name_to_cluster_and_rank_id);
  EXPECT_EQ(root_flow_model->MergeHcomClusterInfo(*sub_flow_model), PARAM_INVALID);

  // test merge another hcom desc, success
  std::map<std::string, HcomClusterDesc> hcom_cluster_descs_1;
  hcom_cluster_descs_1["hcom_desc_1"] = hcom_cluster_desc_1;
  sub_flow_model->SetHcomClusterDescs(hcom_cluster_descs_1);
  std::map<std::string, std::pair<std::string, uint32_t>> model_name_to_cluster_and_rank_id_1;
  model_name_to_cluster_and_rank_id_1["sub_sub_2"] = std::make_pair("hcom_desc_0", 0);
  model_name_to_cluster_and_rank_id_1["sub_sub_3"] = std::make_pair("hcom_desc_0", 1);
  sub_flow_model->SetModelNameToClusterAndRankId(model_name_to_cluster_and_rank_id_1);
  EXPECT_EQ(root_flow_model->MergeHcomClusterInfo(*sub_flow_model), SUCCESS);
  EXPECT_EQ(root_flow_model->GetHcomClusterDescs().size(), 2);
  EXPECT_EQ(root_flow_model->GetModelNameToClusterAndRankId().size(), 4);
}

TEST_F(FlowModelBuilderTest, UpdateMultiBatchContext) {
  FlowModelBuilder flow_model_builder;
  auto graph_node = std::make_shared<GraphNode>(0);
  EXPECT_EQ(flow_model_builder.ResortAndUpdateMultiBatchContext(graph_node), SUCCESS);
  EXPECT_EQ(graph_node->GetOmeContext().dynamic_shape_dims.empty(), true);
  std::map<std::string, std::string> new_options;
  GetLocalOmgContext().dynamic_dims = "1,1;2,2";
  EXPECT_EQ(flow_model_builder.ResortAndUpdateMultiBatchContext(graph_node), PARAM_INVALID);
  GetLocalOmgContext().dynamic_dims.clear();
  GetLocalOmgContext().dynamic_image_size.clear();
  GetLocalOmgContext().dynamic_batch_size.clear();
  GetLocalOmgContext().batch_shapes.clear();
}

namespace {
ComputeGraphPtr FakeComputeGraph(const string &graph_name) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  root_graph->SetName(graph_name);
  root_graph->SetSessionID(0);
  AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0_1");

  auto op_desc = root_graph->FindNode("Node_Output")->GetOpDesc();
  std::vector<std::string> src_name{"out"};
  op_desc->SetSrcName(src_name);
  std::vector<int64_t> src_index{0};
  op_desc->SetSrcIndex(src_index);
  return root_graph;
}

GeRootModelPtr BuildGeRootModel(const string &name, ComputeGraphPtr graph) {
  auto ge_root_model = MakeShared<ge::GeRootModel>();
  ge_root_model->Initialize(graph);
  auto ge_model = MakeShared<ge::GeModel>();
  auto model_task_def = MakeShared<domi::ModelTaskDef>();
  model_task_def->set_version("test_v100_r001");
  ge_model->SetModelTaskDef(model_task_def);
  ge_model->SetName(name);
  ge_model->SetGraph(graph);
  ge_root_model->SetModelName(name);
  ge_root_model->SetSubgraphInstanceNameToModel(name, ge_model);
  ge_root_model->SetLogicDeviceId("0:0:1");
  return ge_root_model;
}
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithCache) {
  std::map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  VarManager::Instance(0)->Init(0, 0, 0, 0);
  std::map<std::string, std::string> graph_option_new;
  graph_option_new["ge.graph_compiler_cache_dir"] = "./ut_cache_dir";
  graph_option_new["ge.graph_key"] = "graph_key_xxx";
  GetThreadLocalContext().SetGraphOption(graph_option_new);
  (void)system("mkdir ./ut_cache_dir");
  auto graph = FakeComputeGraph("root_graph");

  auto graph1 = FakeComputeGraph("root_graph");
  auto ge_root_model1 = BuildGeRootModel("graph1", graph1);
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph);
  flow_model->AddSubModel(ge_root_model1, PNE_ID_NPU);

  GraphRebuildStateCtrl ctrl;
  {
    FlowModelCache flow_model_cache;
    auto ret = flow_model_cache.Init(graph, &ctrl);
    EXPECT_EQ(ret, SUCCESS);
    ret = flow_model_cache.TryCacheFlowModel(flow_model);
    EXPECT_EQ(ret, SUCCESS);
  }
  auto graph_node = std::make_shared<GraphNode>(0);
  graph_node->SetComputeGraph(graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(graph));
  FlowModelPtr flow_model1;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.var_accelerate_ctrl_ = &ctrl;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model1), SUCCESS);
  VarManager::Instance(0)->Destory();
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithCacheIOChkSucc) {
  std::map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  VarManager::Instance(0)->Init(0, 0, 0, 0);
  std::map<std::string, std::string> graph_option_new;
  graph_option_new["ge.graph_compiler_cache_dir"] = "./ut_cache_dir";
  graph_option_new["ge.graph_key"] = "graph_key_xxx";
  GetThreadLocalContext().SetGraphOption(graph_option_new);
  (void)system("mkdir ./ut_cache_dir");
  auto graph = FakeComputeGraph("root_graph");
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);

  auto graph1 = FakeComputeGraph("root_graph");
  auto ge_root_model1 = BuildGeRootModel("graph1", graph1);
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph);
  flow_model->AddSubModel(ge_root_model1, PNE_ID_NPU);

  GraphRebuildStateCtrl ctrl;
  {
    FlowModelCache flow_model_cache;
    auto ret = flow_model_cache.Init(graph, &ctrl);
    EXPECT_EQ(ret, SUCCESS);
    ret = flow_model_cache.TryCacheFlowModel(flow_model);
    EXPECT_EQ(ret, SUCCESS);
  }
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  auto graph_node = std::make_shared<GraphNode>(0);
  graph_node->SetComputeGraph(graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(graph));
  FlowModelPtr flow_model1;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.var_accelerate_ctrl_ = &ctrl;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model1), SUCCESS);
  VarManager::Instance(0)->Destory();
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithCacheIOChkOutputFailed) {
  std::map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  VarManager::Instance(0)->Init(0, 0, 0, 0);
  std::map<std::string, std::string> graph_option_new;
  graph_option_new["ge.graph_compiler_cache_dir"] = "./ut_cache_dir";
  graph_option_new["ge.graph_key"] = "graph_key_xxx";
  GetThreadLocalContext().SetGraphOption(graph_option_new);
  (void)system("mkdir ./ut_cache_dir");
  auto graph = FakeComputeGraph("root_graph");
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);

  auto graph1 = FakeComputeGraph("root_graph");
  auto ge_root_model1 = BuildGeRootModel("graph1", graph1);
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph);
  flow_model->AddSubModel(ge_root_model1, PNE_ID_NPU);

  GraphRebuildStateCtrl ctrl;
  {
    FlowModelCache flow_model_cache;
    auto ret = flow_model_cache.Init(graph, &ctrl);
    EXPECT_EQ(ret, SUCCESS);
    ret = flow_model_cache.TryCacheFlowModel(flow_model);
    EXPECT_EQ(ret, SUCCESS);
  }
  {
    auto data0 = dflow::FlowData("Data0", 0);
    auto node0 = dflow::FlowNode("node0", 1, 1).SetInput(0, data0);
    // function pp
    auto pp0 = dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
    {
      nlohmann::json pp0_cfg_json = {
          {"workspace", "./temp"}, {"target_bin", "libxxx.so"},          {"input_num", 1},
          {"output_num", 1},       {"cmakelist_path", "CMakeLists.txt"}, {"func_list", {{{"func_name", "func1"}}}}};
      std::ofstream json_file("./pp0_config.json");
      json_file << pp0_cfg_json << std::endl;
    }
    node0.AddPp(pp0);
    std::vector<dflow::FlowOperator> inputsOperator{data0};
    std::vector<dflow::FlowOperator> outputsOperator{node0, node0};
    dflow::FlowGraph flow_graph("flow_graph");
    flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
    graph = GraphUtilsEx::GetComputeGraph(flow_graph.ToGeGraph());
    AttrUtils::SetStr(*graph, ATTR_NAME_SESSION_GRAPH_ID, "0_1");
  }
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  auto graph_node = std::make_shared<GraphNode>(0);
  graph_node->SetComputeGraph(graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(graph));
  FlowModelPtr flow_model1;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.var_accelerate_ctrl_ = &ctrl;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model1), FAILED);
  VarManager::Instance(0)->Destory();
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithCacheIOChkInputNumFailed) {
  std::map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  VarManager::Instance(0)->Init(0, 0, 0, 0);
  std::map<std::string, std::string> graph_option_new;
  graph_option_new["ge.graph_compiler_cache_dir"] = "./ut_cache_dir";
  graph_option_new["ge.graph_key"] = "graph_key_xxx";
  GetThreadLocalContext().SetGraphOption(graph_option_new);
  (void)system("mkdir ./ut_cache_dir");
  auto graph = FakeComputeGraph("root_graph");
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);

  auto graph1 = FakeComputeGraph("root_graph");
  auto ge_root_model1 = BuildGeRootModel("graph1", graph1);
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph);
  flow_model->AddSubModel(ge_root_model1, PNE_ID_NPU);

  GraphRebuildStateCtrl ctrl;
  {
    FlowModelCache flow_model_cache;
    auto ret = flow_model_cache.Init(graph, &ctrl);
    EXPECT_EQ(ret, SUCCESS);
    ret = flow_model_cache.TryCacheFlowModel(flow_model);
    EXPECT_EQ(ret, SUCCESS);
  }
  {
    DEF_GRAPH(graph1) {
      auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto data_1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto fake_type2_op1 = OP_CFG("FakeOpNpu").InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});
      CHAIN(NODE("_arg_1", data_1)->EDGE(0, 1)->NODE("fused_op1", fake_type2_op1));
      CHAIN(NODE("_arg_0", data_0)->EDGE(0, 0)->NODE("fused_op1", fake_type2_op1)->EDGE(0, 0)->NODE("Node_Output", net_output));
    };
    graph = ToComputeGraph(graph1);
    graph->SetName("Name");
    graph->SetSessionID(0);
    AttrUtils::SetStr(*graph, ATTR_NAME_SESSION_GRAPH_ID, "0_1");
  }
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  auto graph_node = std::make_shared<GraphNode>(0);
  graph_node->SetComputeGraph(graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(graph));
  FlowModelPtr flow_model1;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.var_accelerate_ctrl_ = &ctrl;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model1), FAILED);
  VarManager::Instance(0)->Destory();
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithCacheIOChkInputNameFailed) {
  std::map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  VarManager::Instance(0)->Init(0, 0, 0, 0);
  std::map<std::string, std::string> graph_option_new;
  graph_option_new["ge.graph_compiler_cache_dir"] = "./ut_cache_dir";
  graph_option_new["ge.graph_key"] = "graph_key_xxx";
  GetThreadLocalContext().SetGraphOption(graph_option_new);
  (void)system("mkdir ./ut_cache_dir");
  auto graph = FakeComputeGraph("root_graph");
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);

  auto graph1 = FakeComputeGraph("root_graph");
  auto ge_root_model1 = BuildGeRootModel("graph1", graph1);
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph);
  flow_model->AddSubModel(ge_root_model1, PNE_ID_NPU);

  GraphRebuildStateCtrl ctrl;
  {
    FlowModelCache flow_model_cache;
    auto ret = flow_model_cache.Init(graph, &ctrl);
    EXPECT_EQ(ret, SUCCESS);
    ret = flow_model_cache.TryCacheFlowModel(flow_model);
    EXPECT_EQ(ret, SUCCESS);
  }
  {
    DEF_GRAPH(graph1) {
      auto data_0 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto data_1 = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto fake_type2_op1 = OP_CFG("FakeOpNpu").InCnt(1).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});
      CHAIN(NODE("data0", data_0)->EDGE(0, 0)->NODE("fused_op1", fake_type2_op1)->EDGE(0, 0)->NODE("Node_Output", net_output));
    };
    graph = ToComputeGraph(graph1);
    graph->SetName("Name");
    graph->SetSessionID(0);
    AttrUtils::SetStr(*graph, ATTR_NAME_SESSION_GRAPH_ID, "0_1");
  }
  EXPECT_EQ(AttrUtils::SetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  auto graph_node = std::make_shared<GraphNode>(0);
  graph_node->SetComputeGraph(graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(graph));
  FlowModelPtr flow_model1;
  FlowModelBuilder flow_model_builder;
  flow_model_builder.var_accelerate_ctrl_ = &ctrl;
  EXPECT_EQ(flow_model_builder.BuildModel(graph_node, {}, flow_model1), FAILED);
  VarManager::Instance(0)->Destory();
}

TEST_F(FlowModelBuilderTest, FlowModelBuildWithCacheRemoveSubgraphs) {
  auto static_graph = gert::ShareGraph::SimpleStaticGraph();
  static_graph->SetName("static");
  AttrUtils::SetInt(static_graph->FindNode("static_data")->GetOpDesc(), ge::ATTR_NAME_PARENT_NODE_INDEX, 0);
  AttrUtils::SetInt(static_graph->FindNode("NetOutput")->GetOpDesc()->MutableInputDesc(0U),
                    ge::ATTR_NAME_PARENT_NODE_INDEX, 0);
  auto graph1 = FakeComputeGraph("root_graph");
  graph1->SetAllSubgraphs({static_graph});
  auto ge_root_model1 = BuildGeRootModel("graph1", graph1);
  FlowModelPtr flow_model = MakeShared<ge::FlowModel>(graph1);
  flow_model->AddSubModel(ge_root_model1, PNE_ID_NPU);

  FlowModelBuilder flow_model_builder;
  FlowModelBuilder::CacheParam cache_param = {true, true, true};
  EXPECT_EQ(flow_model_builder.RemoveDataFlowSubgraphs(flow_model, cache_param), SUCCESS);
}
}  // namespace ge

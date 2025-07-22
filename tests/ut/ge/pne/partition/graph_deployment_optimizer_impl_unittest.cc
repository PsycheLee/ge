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
#include <vector>

#include "inc/kernel.h"
#include "framework/common/op/ge_op_utils.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "macro_utils/dt_public_scope.h"
#include "dflow/base/manager/heterogeneous_var_manager.h"
#include "dflow/compiler/partition/graph_deployment_optimizer_impl.h"
#include "dflow/compiler/model/graph_parallel_manager.h"
#include "graph/operator_factory_impl.h"
#include "inc/kernel_factory.h"
#include "macro_utils/dt_public_unscope.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "depends/runtime/src/runtime_stub.h"
#include "dflow/inc/data_flow/partition/graph_deployment_optimizer.h"
#include "graph/ge_local_context.h"
#include "parallelism/graph_parallel_option.h"
#include "ge_running_env/op_reg.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"

using namespace std;
using namespace testing;

namespace ge {
constexpr const char_t kSearchStrategy[] = "search_strategy";
constexpr const char_t kSearchAndShardGraph[] = "search_and_shard_graph";
constexpr const char_t kLoadShardedGraphAndRun[] = "load_sharded_graph_and_run";
class GraphDeploymentOptimizerImplTest : public testing::Test {
 protected:
  void SetUp() {
    auto default_infer_func = [](Operator &op) {
      auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
      if (op.GetOutputsSize() > 0 && op.GetInputsSize() > 0) {
        op_desc->UpdateOutputDesc(0, op_desc->GetInputDesc(0));
      }
      return GRAPH_SUCCESS;
    };
    OperatorFactoryImpl::RegisterInferShapeFunc(CONSTANT, default_infer_func);
  }
  void TearDown() {
    MmpaStub::GetInstance().Reset();
    OperatorFactoryImpl::operator_infershape_funcs_->erase(CONSTANT);
  }

  ComputeGraphPtr InitByConstGraph() {
    GeTensorDesc tensor_desc(GeShape{std::vector<int64_t>{16, 16}});
    GeTensor tensor(tensor_desc);
    std::vector<uint8_t> string_buffer(16 * 16 * 4, 0);
    tensor.SetData(std::move(string_buffer));
    DEF_GRAPH(init_var_graph) {
      auto constant_0 = OP_CFG(CONSTANTOP)
          .InCnt(0)
          .OutCnt(1)
          .Attr(ATTR_NAME_WEIGHTS, tensor)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto assign = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto constant_1 = OP_CFG(CONSTANTOP)
          .InCnt(0)
          .OutCnt(1)
          .Attr(ATTR_NAME_WEIGHTS, tensor)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable_1 = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto assign_1 = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT)
          .InCnt(0)
          .OutCnt(0);

      CHAIN(NODE("var_0", variable)->NODE("assign", assign));
      CHAIN(NODE("constant_0", constant_0)->NODE("assign", assign)->Ctrl()->NODE("netoutput", netoutput));
      CHAIN(NODE("var_1", variable_1)->NODE("assign_1", assign));
      CHAIN(NODE("constant_1", constant_1)->NODE("assign_1", assign)->Ctrl()->NODE("netoutput"));
    };

    return ToComputeGraph(init_var_graph);
  }

  ComputeGraphPtr InitBySharedConstGraph() {
    GeTensorDesc tensor_desc(GeShape{std::vector<int64_t>{16, 16}});
    GeTensor tensor(tensor_desc);
    std::vector<uint8_t> string_buffer(16 * 16 * 4, 0);
    tensor.SetData(std::move(string_buffer));
    DEF_GRAPH(init_var_graph) {
      auto constant_0 = OP_CFG(CONSTANTOP)
          .InCnt(0)
          .OutCnt(1)
          .Attr(ATTR_NAME_WEIGHTS, tensor)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto assign = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable_1 = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto assign_1 = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT)
          .InCnt(0)
          .OutCnt(0);

      CHAIN(NODE("var_0", variable)->NODE("assign", assign));
      CHAIN(NODE("constant_0", constant_0)->NODE("assign", assign)->Ctrl()->NODE("netoutput", netoutput));
      CHAIN(NODE("var_1", variable_1)->NODE("assign_1", assign));
      CHAIN(NODE("constant_0", constant_0)->NODE("assign_1", assign)->Ctrl()->NODE("netoutput"));
    };

    return ToComputeGraph(init_var_graph);
  }

  ComputeGraphPtr InitGraph() {
    DEF_GRAPH(init_var_graph) {
      auto data_0 = OP_CFG(DATA)
          .InCnt(1)
          .OutCnt(1)
          .Attr(ATTR_NAME_INDEX, 0)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto assign = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto data_1 = OP_CFG(DATA)
          .InCnt(1)
          .OutCnt(1)
          .Attr(ATTR_NAME_INDEX, 1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable_1 = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto assign_1 = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT)
          .InCnt(0)
          .OutCnt(0);

      CHAIN(NODE("var_0", variable)->NODE("assign", assign));
      CHAIN(NODE("_arg_0", data_0)->NODE("assign", assign)->Ctrl()->NODE("netoutput", netoutput));
      CHAIN(NODE("var_1", variable_1)->NODE("assign_1", assign));
      CHAIN(NODE("_arg_1", data_1)->NODE("assign_1", assign)->Ctrl()->NODE("netoutput"));
    };

    return ToComputeGraph(init_var_graph);
  }



  ComputeGraphPtr VarIsInitGraph() {
    DEF_GRAPH(var_is_init_graph) {
      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto var_is_initialized_op = OP_CFG(VARISINITIALIZEDOP)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto variable_1 = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto var_is_initialized_op_1 = OP_CFG(VARISINITIALIZEDOP)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT)
          .InCnt(2)
          .OutCnt(2);

      CHAIN(NODE("var_0", variable)->NODE("var_is_init_op", var_is_initialized_op)->NODE("netoutput", netoutput));
      CHAIN(NODE("var_1", variable_1)->NODE("var_is_init_op_1", var_is_initialized_op_1)->NODE("netoutput", netoutput));
    };

    return ToComputeGraph(var_is_init_graph);
  }

  ComputeGraphPtr TrainGraph() {
    DEF_GRAPH(train_graph) {
      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {16});

      CHAIN(NODE("var_1", variable)->NODE("Node_Output", netoutput));
    };
    return ToComputeGraph(train_graph);
  }

  ComputeGraphPtr NormalGraphSliceGraph() {
    DEF_GRAPH(normal_graph) {
      auto variable = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto floor = OP_CFG(FLOOR).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto sqrt = OP_CFG(SQRT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto const_node = OP_CFG(CONSTANT).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});
      auto const_node1 = OP_CFG(CONSTANT).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      CHAIN(NODE("var_1", variable)->NODE("floor", floor)->NODE("sqrt", sqrt)->NODE("Node_Output", netoutput));
      CHAIN(NODE("const", const_node)->NODE("Node_Output", netoutput));
      CHAIN(NODE("const_1", const_node1)->NODE("Node_Output", netoutput));
      CTRL_CHAIN(NODE("const", const_node)->NODE("floor", floor)->NODE("sqrt", sqrt)->NODE("const_1", const_node1));
    };
    return ToComputeGraph(normal_graph);
  }
  ComputeGraphPtr GraphSliceWithReduceGraph() {
    DEF_GRAPH(normal_graph) {
      auto variable = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto floor = OP_CFG(FLOOR).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

      CHAIN(NODE("var_1", variable)->NODE("floor", floor)->NODE("Node_Output", netoutput));
    };
    return ToComputeGraph(normal_graph);
  }
};

namespace {
class RuntimeMock : public RuntimeStub {
 public:
  rtError_t rtGetIsHeterogenous(int32_t *heterogeneous) override {
    *heterogeneous = 1;
    return RT_ERROR_NONE;
  }
};

class MockGraphDeploymentOptimizerImpl : public GraphDeploymentOptimizerImpl {
 public:
  explicit MockGraphDeploymentOptimizerImpl(ComputeGraphPtr &compute_graph)
      : GraphDeploymentOptimizerImpl(compute_graph) {
  }

 private:
  Status DoPartition(ComputeGraphPtr &compute_graph) override {
    return SUCCESS;
  }
};

void *mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);;

Status MdeGraphParallelOptimize(const std::map<std::string, std::string> &options,
                                GraphParallelOption &graph_parallel_option,
                                ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

Status GenCustomTensorDeployPlan(const std::map<std::string, std::string> &, GraphParallelOption &,
                                 ComputeGraphPtr &) {
  return SUCCESS;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "MdeParallelOptimize") {
      return (void *) &MdeGraphParallelOptimize;
    }
    if (std::string(func_name) == "SuspendGraphSlicing") {
      return (void *) &GenCustomTensorDeployPlan;
    }
    if (std::string(func_name) == "GenCustomDeployPlan") {
      return (void *) &GenCustomTensorDeployPlan;
    }
    return dlsym(handle, func_name);
  }

  int32_t RealPath(const char *path, char *real_path, int32_t real_path_len) override {
    strncpy(real_path, path, real_path_len);
    return EN_OK;
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name) == "libmdat.so") {
      return (void *) mock_handle;
    }
    if (std::string(file_name) == "libauto_deploy.so") {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }

  int32_t DlClose(void *handle) override {
    if (handle == mock_handle) {
      return 0;
    }
    return dlclose(handle);
  }
};
class MockSliceKernel : public Kernel {
 public:
  Status Compute(const ge::OpDescPtr op_desc_ptr, const vector<ge::ConstGeTensorPtr> &input,
                 vector<ge::GeTensorPtr> &v_output) override {
    std::vector<int64_t> begin_list;
    std::vector<int64_t> size_list;
    // Get attr;
    GE_ASSERT_TRUE(AttrUtils::GetListInt(op_desc_ptr, "offsets", begin_list));
    GE_ASSERT_TRUE(AttrUtils::GetListInt(op_desc_ptr, "size", size_list));
    const auto &x_tensor = input.at(0);  // index 0 is guaranteed to be valid by input size check.
    std::vector<int64_t> x_dims = x_tensor->GetTensorDesc().GetShape().GetDims();
    std::vector<int64_t> stride_list;

    for (size_t i = 0; i < x_dims.size(); i++) {
      int64_t x_dim_i = x_dims[i];
      int64_t begin_i = begin_list[i];
      int64_t size_i = size_list[i];
      if (size_i == -1) {
        size_i = x_dim_i - begin_i;
        size_list[i] = size_i;
      } else if (begin_i + size_i > x_dim_i) {
        GELOGW("SliceDKernel dim[%zu] of attr size is out of range, node name: %s.", i, op_desc_ptr->GetName().c_str());
        return NOT_CHANGED;
      }
      stride_list.push_back(1);
    }

    auto x_data_type = x_tensor->GetTensorDesc().GetDataType();
    auto output_tensor_desc = op_desc_ptr->GetOutputDesc(0);
    GeTensorPtr output_ptr = std::make_shared<GeTensor>(output_tensor_desc);
    output_ptr->MutableTensorDesc().SetShape(GeShape(size_list));
    output_ptr->MutableTensorDesc().SetDataType(x_data_type);
    void *data = reinterpret_cast<void *>(const_cast<uint8_t *>(x_tensor->GetData().data()));
    int64_t x_data_size = x_tensor->GetTensorDesc().GetShape().GetShapeSize();
    GE_ASSERT_SUCCESS(OpUtils::SetOutputSliceData(data, x_data_size, x_data_type, x_dims, begin_list, size_list,
                                                  output_ptr.get(), stride_list));
    v_output.emplace_back(output_ptr);
    return SUCCESS;
  }
};
}  // namespace

TEST_F(GraphDeploymentOptimizerImplTest, StepByStep) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  uint64_t session_id = 123456;
  uint32_t init_graph_id = 1;
  uint32_t train_graph_id = 11;
  ASSERT_EQ(HeterogeneousVarManager::Initialize(session_id), SUCCESS);
  auto var_manager = HeterogeneousVarManager::GetInstance(session_id);
  ASSERT_NE(var_manager, nullptr);

  auto init_var_graph = InitGraph();
  init_var_graph->SetGraphID(init_graph_id);
  init_var_graph->SetSessionID(session_id);
  auto init_graph_node = std::make_shared<GraphNode>(init_graph_id);
  init_graph_node->SetComputeGraph(init_var_graph);

  // 1. var init graph
  auto init_optimizer =
      GraphDeploymentOptimizerBuilder(init_var_graph).HeterogeneousVarManager(var_manager.get()).Build();
  // 1.1 SetVarDeployment
  std::set<std::string> var_to_deploy;
  ASSERT_EQ(init_optimizer.SetResolvedVarDeployment(var_to_deploy), SUCCESS);
  ASSERT_EQ(var_to_deploy.size(), 2U);

  // 1.2 AutoDeploy return SUSPEND, cache init graph
  ASSERT_FALSE(var_manager->IsSuspended(init_graph_id));
  var_manager->SetInitGraphNode(init_graph_node);
  ASSERT_TRUE(var_manager->IsSuspended(init_graph_id));

  // 1.3 Record Init operations
  std::vector<GeTensor> input_tensors(2);
  ASSERT_EQ(var_manager->RecordInitOp(init_graph_id, input_tensors), SUCCESS);
  ASSERT_EQ(var_manager->RecordInitOp(init_graph_id, input_tensors), SUCCESS);

  // 2. train graph
  auto train_graph = TrainGraph();
  train_graph->SetSessionID(session_id);
  train_graph->SetGraphID(train_graph_id);

  auto train_optimizer =
      GraphDeploymentOptimizerBuilder(train_graph).HeterogeneousVarManager(var_manager.get()).Build();
  // 2.1 SetVarDeployment
  var_to_deploy.clear();
  var_to_deploy.clear();
  ASSERT_EQ(train_optimizer.SetResolvedVarDeployment(var_to_deploy), SUCCESS);
  ASSERT_EQ(var_to_deploy.size(), 1U);

  // 2.2 AutoDeployPass(mocked)
  auto var_node = train_graph->FindFirstNodeMatchType(VARIABLE);
  ASSERT_NE(var_node, nullptr);
  ASSERT_TRUE(AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U),
                                ATTR_NAME_TENSOR_DEPLOYMENT,
                                "tensor_deployment"));
  ASSERT_TRUE(AttrUtils::SetStr(var_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                "node_deployment"));

  // 2.3 AutoDeployPass return SUCCESS, AutoDeployPass(mocked)
  std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
  ASSERT_EQ(train_optimizer.CollectVarDeployments(std::move(var_to_deploy), var_deployments),
            SUCCESS);
  ASSERT_EQ(var_deployments.size(), 1U);

  // 2.4 Crop init graph
  ComputeGraphPtr init_graph = var_manager->GetInitGraphNodes().front()->GetComputeGraph();
  InitGraphCropHelper cropper(init_graph, var_deployments);
  ASSERT_EQ(cropper.CropGraph(), SUCCESS);
  std::vector<size_t> data_indices = cropper.GetDataIndices();
  ComputeGraphPtr partial_init_graph = cropper.GetGraph();
  ASSERT_NE(partial_init_graph, nullptr);
  ASSERT_EQ(partial_init_graph->GetDirectNodesSize(), 4);
  ASSERT_TRUE(partial_init_graph->FindNode("var_0") == nullptr);
  ASSERT_TRUE(partial_init_graph->FindNode("var_1") != nullptr);

  // 2.5 Infer init graph deployment
  ASSERT_EQ(GraphDeploymentOptimizerImpl::InferGraphDeployment(partial_init_graph), SUCCESS);

  // TP (mocked)
  auto init_flow_model = std::make_shared<FlowModel>();
  init_flow_model->SetRootGraph(init_var_graph);
  auto root_model = MakeShared<GeRootModel>();
  init_flow_model->AddSubModel(root_model);
  var_manager->UpdateVarDeployments(var_deployments);
  ASSERT_EQ(var_manager->RegisterInitModel(init_flow_model, data_indices, true), SUCCESS);
  ASSERT_EQ(var_manager->init_graph_states_[init_graph_id].partial_models.size(), 1U);
  ASSERT_EQ(var_manager->init_graph_states_[init_graph_id].partial_models[0].input_indices, std::vector<size_t>{1U});
  ASSERT_EQ(var_manager->var_deployments_[var_node->GetName()].state, 1);  // compiled
  ASSERT_FALSE(var_manager->var_deployments_[var_node->GetName()].deployment_info.tensor_deployment.empty());  // compiled
  auto load_func = [](const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
    flow_model->SetModelId(1U);
    return SUCCESS;
  };

  // Loaded pending init model
  var_manager->SetInitGraphNode(MakeShared<GraphNode>(init_graph_id));
  ASSERT_EQ(var_manager->LoadPendingModels(load_func), SUCCESS);
  ASSERT_EQ(init_flow_model->GetModelId(), 1U);

  // Execute pending init model
  auto num_executed = 0;
  auto exec_func =
      [&num_executed](const GraphNodePtr &graph_node, const std::vector<GeTensor> &inputs) {
        ++num_executed;
        return SUCCESS;
      };
  ASSERT_EQ(var_manager->ExecutePendingInitOps(exec_func), SUCCESS);
  ASSERT_TRUE(var_manager->init_graph_states_[init_graph_id].pending_init_operations.empty());
  ASSERT_EQ(num_executed, 2);

  // 3 second train graph
  auto train_graph_2 = TrainGraph();
  auto train2_optimizer =
      GraphDeploymentOptimizerBuilder(train_graph_2).HeterogeneousVarManager(var_manager.get()).Build();
  var_to_deploy.clear();
  ASSERT_EQ(train2_optimizer.SetResolvedVarDeployment(var_to_deploy), SUCCESS);
  ASSERT_EQ(var_to_deploy.size(), 0U);
  var_node = train_graph_2->FindFirstNodeMatchType(VARIABLE);
  ASSERT_NE(var_node, nullptr);  // already initialized, no need for deploy again
  std::string tensor_deployment_str;
  AttrUtils::GetStr(var_node->GetOpDesc()->GetOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_str);
  ASSERT_EQ(tensor_deployment_str, "tensor_deployment");
  HeterogeneousVarManager::Finalize(session_id);
}

TEST_F(GraphDeploymentOptimizerImplTest, OptimizeDeployment) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  uint64_t session_id = 123456;
  uint32_t init_graph_id = 1;
  uint32_t train_graph_id = 11;
  ASSERT_EQ(HeterogeneousVarManager::Initialize(session_id), SUCCESS);
  auto var_manager = HeterogeneousVarManager::GetInstance(session_id);
  ASSERT_NE(var_manager, nullptr);

  auto init_var_graph = InitGraph();
  init_var_graph->SetGraphID(init_graph_id);
  init_var_graph->SetSessionID(session_id);

  auto partition_func_suspend = [](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    return SUSPEND;
  };
  auto build_func = [](const ComputeGraphPtr &root_graph,
                       const GraphNodePtr &graph_node,
                       const FlowModelPtr &flow_model) {
    const auto ge_root_model = make_shared<GeRootModel>();
    flow_model->AddSubModel(ge_root_model);
    return SUCCESS;
  };

  MockGraphDeploymentOptimizerImpl init_optimizer = MockGraphDeploymentOptimizerImpl(init_var_graph);
  init_optimizer.het_var_manager_ = var_manager.get();
  init_optimizer.partition_func_ = partition_func_suspend;
  init_optimizer.infer_graph_deployment_func_ = GraphDeploymentOptimizerImpl::InferGraphDeployment;
  init_optimizer.build_graph_func_ = build_func;

  bool is_partitioned = false;
  ASSERT_EQ(init_optimizer.OptimizeDeployment(is_partitioned), SUSPEND);
  auto graph_node = MakeShared<GraphNode>(init_graph_id);
  graph_node->SetFlowModel(MakeShared<FlowModel>(init_var_graph));
  graph_node->SetComputeGraph(init_var_graph);
  var_manager->SetInitGraphNode(graph_node);

  auto train_graph = TrainGraph();
  train_graph->SetSessionID(session_id);
  train_graph->SetGraphID(train_graph_id);

  auto partition_func_success = [](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    auto var_node = compute_graph->FindFirstNodeMatchType(VARIABLE);
    std::cout << compute_graph->GetName() << std::endl;
    GE_CHECK_NOTNULL(var_node);
    std::cout << var_node->GetName() << std::endl;
    AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, "node_deployment");
    AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, "tensor_deployment");
    is_partitioned = true;
    return SUCCESS;
  };

  const auto &load_model_func = [this](const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
    flow_model->SetModelId(1U);
    return SUCCESS;
  };
  const auto &exec_model_func = [this](const GraphNodePtr &graph_node, const std::vector<GeTensor> &inputs) {
    return SUCCESS;
  };

  MockGraphDeploymentOptimizerImpl train_optimizer = MockGraphDeploymentOptimizerImpl(train_graph);
  train_optimizer.het_var_manager_ = var_manager.get();
  train_optimizer.partition_func_ = partition_func_success;
  train_optimizer.infer_graph_deployment_func_ = GraphDeploymentOptimizerImpl::InferGraphDeployment;
  train_optimizer.build_graph_func_ = build_func;
  train_optimizer.load_model_func_ = load_model_func;
  train_optimizer.exec_model_func_ = exec_model_func;

  ASSERT_EQ(train_optimizer.OptimizeDeployment(is_partitioned), SUCCESS);

  auto train_graph_2 = TrainGraph();
  MockGraphDeploymentOptimizerImpl train2_optimizer = MockGraphDeploymentOptimizerImpl(train_graph_2);
  train2_optimizer.het_var_manager_ = var_manager.get();
  train2_optimizer.partition_func_ = partition_func_success;
  train2_optimizer.infer_graph_deployment_func_ = GraphDeploymentOptimizerImpl::InferGraphDeployment;
  train2_optimizer.build_graph_func_ = build_func;
  ASSERT_EQ(train2_optimizer.OptimizeDeployment(is_partitioned), SUCCESS);

  HeterogeneousVarManager::Finalize(session_id);
  MmpaStub::GetInstance().Reset();
}

TEST_F(GraphDeploymentOptimizerImplTest, OptimizeDeploymentSkipReshard) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  uint64_t session_id = 123456;
  uint32_t init_graph_id = 1;
  uint32_t train_graph_id = 11;
  ASSERT_EQ(HeterogeneousVarManager::Initialize(session_id), SUCCESS);
  auto var_manager = HeterogeneousVarManager::GetInstance(session_id);
  ASSERT_NE(var_manager, nullptr);

  auto init_var_graph = InitGraph();
  init_var_graph->SetGraphID(init_graph_id);
  init_var_graph->SetSessionID(session_id);
  ParallelOptionParser::Instance().MutableGraphParallelOption().mode = kSearchStrategy;
  auto build_func = [](const ComputeGraphPtr &root_graph,
                       const GraphNodePtr &graph_node,
                       const FlowModelPtr &flow_model) {
    const auto ge_root_model = make_shared<GeRootModel>();
    flow_model->AddSubModel(ge_root_model);
    return SUCCESS;
  };
  auto train_graph = TrainGraph();
  train_graph->SetSessionID(session_id);
  train_graph->SetGraphID(train_graph_id);

  auto partition_func_success = [](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    auto var_node = compute_graph->FindFirstNodeMatchType(VARIABLE);
    GE_CHECK_NOTNULL(var_node);
    AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, "node_deployment");
    AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, "tensor_deployment");
    is_partitioned = true;
    return SUCCESS;
  };

  const auto &load_model_func = [this](const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
    flow_model->SetModelId(1U);
    return SUCCESS;
  };
  const auto &exec_model_func = [this](const GraphNodePtr &graph_node, const std::vector<GeTensor> &inputs) {
    return SUCCESS;
  };

  MockGraphDeploymentOptimizerImpl train_optimizer = MockGraphDeploymentOptimizerImpl(train_graph);
  train_optimizer.het_var_manager_ = var_manager.get();
  train_optimizer.partition_func_ = partition_func_success;
  train_optimizer.infer_graph_deployment_func_ = GraphDeploymentOptimizerImpl::InferGraphDeployment;
  train_optimizer.build_graph_func_ = build_func;
  train_optimizer.load_model_func_ = load_model_func;
  train_optimizer.exec_model_func_ = exec_model_func;

  bool is_partitioned = false;
  ASSERT_EQ(train_optimizer.OptimizeDeployment(is_partitioned), SUCCESS);
  HeterogeneousVarManager::Finalize(session_id);
  MmpaStub::GetInstance().Reset();
  ParallelOptionParser::Instance().MutableGraphParallelOption().mode.clear();
}

TEST_F(GraphDeploymentOptimizerImplTest, OptimizeDeploymentSkipCompile) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  uint64_t session_id = 123456;
  uint32_t init_graph_id = 1;
  uint32_t train_graph_id = 11;
  ASSERT_EQ(HeterogeneousVarManager::Initialize(session_id), SUCCESS);
  auto var_manager = HeterogeneousVarManager::GetInstance(session_id);
  ASSERT_NE(var_manager, nullptr);
  ParallelOptionParser::Instance().MutableGraphParallelOption().mode = kSearchAndShardGraph;
  std::map<std::string, std::string> options;
  options["ge.exec.isInShardGraph"] = "1";
  (void)GetThreadLocalContext().SetGraphOption(options);

  auto init_var_graph = InitGraph();
  init_var_graph->SetGraphID(init_graph_id);
  init_var_graph->SetSessionID(session_id);
  for (const auto &node : init_var_graph->GetAllNodes()) {
    ASSERT_TRUE(AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, "node_deployment"));
  }

  auto partition_func_suspend = [](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    return SUSPEND;
  };
  auto build_func = [](const ComputeGraphPtr &root_graph,
                       const GraphNodePtr &graph_node,
                       const FlowModelPtr &flow_model) {
    const auto ge_root_model = make_shared<GeRootModel>();
    flow_model->AddSubModel(ge_root_model);
    return SUCCESS;
  };

  MockGraphDeploymentOptimizerImpl init_optimizer = MockGraphDeploymentOptimizerImpl(init_var_graph);
  init_optimizer.het_var_manager_ = var_manager.get();
  init_optimizer.partition_func_ = partition_func_suspend;
  init_optimizer.infer_graph_deployment_func_ = GraphDeploymentOptimizerImpl::InferGraphDeployment;
  init_optimizer.build_graph_func_ = build_func;

  bool is_partitioned = false;
  ASSERT_EQ(init_optimizer.OptimizeDeployment(is_partitioned), SUSPEND);
  auto graph_node = MakeShared<GraphNode>(init_graph_id);
  graph_node->SetFlowModel(MakeShared<FlowModel>(init_var_graph));
  graph_node->SetComputeGraph(init_var_graph);
  var_manager->SetInitGraphNode(graph_node);

  auto train_graph = TrainGraph();
  train_graph->SetSessionID(session_id);
  train_graph->SetGraphID(train_graph_id);

  auto partition_func_success = [](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    auto var_node = compute_graph->FindFirstNodeMatchType(VARIABLE);
    GE_CHECK_NOTNULL(var_node);
    AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, "node_deployment");
    AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, "tensor_deployment");
    is_partitioned = true;
    return SUCCESS;
  };

  const auto &load_model_func = [this](const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
    flow_model->SetModelId(1U);
    return SUCCESS;
  };
  const auto &exec_model_func = [this](const GraphNodePtr &graph_node, const std::vector<GeTensor> &inputs) {
    return SUCCESS;
  };

  MockGraphDeploymentOptimizerImpl train_optimizer = MockGraphDeploymentOptimizerImpl(train_graph);
  train_optimizer.het_var_manager_ = var_manager.get();
  train_optimizer.partition_func_ = partition_func_success;
  train_optimizer.infer_graph_deployment_func_ = GraphDeploymentOptimizerImpl::InferGraphDeployment;
  train_optimizer.build_graph_func_ = build_func;
  train_optimizer.load_model_func_ = load_model_func;
  train_optimizer.exec_model_func_ = exec_model_func;

  ASSERT_EQ(train_optimizer.OptimizeDeployment(is_partitioned), SUCCESS);
  bool is_init = false;
  ASSERT_TRUE(!init_optimizer.het_var_manager_->init_graph_states_.empty());
  for (auto &iter : init_optimizer.het_var_manager_->init_graph_states_) {
    for (auto &partial_model : iter.second.partial_models) {
      EXPECT_EQ(AttrUtils::GetBool(partial_model.flow_model->GetRootGraph(), "_shard_suspend_graph", is_init), true);
      EXPECT_EQ(is_init, true);
    }
  }
  ParallelOptionParser::Instance().MutableGraphParallelOption().mode.clear();
  HeterogeneousVarManager::Finalize(session_id);
  MmpaStub::GetInstance().Reset();
  options["ge.exec.isInShardGraph"] = "0";
  (void)GetThreadLocalContext().SetGraphOption(options );
}

TEST_F(GraphDeploymentOptimizerImplTest, OptimizeForAutoDeploy) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  ComputeGraphPtr optimized_graph;
  std::map<tp::DeviceIndex, std::vector<int32_t>> result;
  for (int32_t j = 0; j < 4; ++j) {
    result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
    result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
  }
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, result);
  ASSERT_EQ(GraphDeploymentOptimizer::OptimizeForAutoDeploy(graph, optimized_graph), SUCCESS);
}

TEST_F(GraphDeploymentOptimizerImplTest, OptimizeForAutoDeploy_Heterogeneous) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  auto graph = std::make_shared<ComputeGraph>("graph");
  ComputeGraphPtr optimized_graph;
  std::map<tp::DeviceIndex, std::vector<int32_t>> result;
  for (int32_t j = 0; j < 4; ++j) {
    result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
    result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j, 0};
  }
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, result);
  ASSERT_EQ(GraphDeploymentOptimizer::OptimizeForAutoDeploy(graph, optimized_graph), SUCCESS);
  RuntimeStub::SetInstance(nullptr);
}

TEST_F(GraphDeploymentOptimizerImplTest, CanFuseVars) {
  auto graph_1 = InitGraph();
  auto graph_2 = InitGraph();
  auto graph_3 = make_shared<ComputeGraph>("graph");

  EXPECT_FALSE(GraphDeploymentOptimizerImpl::CanFuseVars({graph_1, graph_2}));
  EXPECT_TRUE(GraphDeploymentOptimizerImpl::CanFuseVars({graph_1, graph_3}));
  EXPECT_TRUE(GraphDeploymentOptimizerImpl::CanFuseVars({graph_2, graph_3}));
  EXPECT_TRUE(GraphDeploymentOptimizerImpl::CanFuseVars({graph_3, graph_3}));
}

TEST_F(GraphDeploymentOptimizerImplTest, DisableVariableFusion) {
  GetThreadLocalContext().SetGraphOption({});
  GraphDeploymentOptimizerImpl::DisableVariableFusion();
  std::string opt_value;
  ASSERT_EQ(GetThreadLocalContext().GetOption("ge.exec.variable_acc", opt_value), GRAPH_SUCCESS);
  ASSERT_EQ(opt_value, "0");
  GetThreadLocalContext().SetGraphOption({});
}

TEST_F(GraphDeploymentOptimizerImplTest, IsVarIsInitGraph) {
  auto graph_1 = InitGraph();
  ASSERT_FALSE(GraphParallelManager::IsVarIsInitGraph(*graph_1));
  auto graph_2 = VarIsInitGraph();
  ASSERT_TRUE(GraphParallelManager::IsVarIsInitGraph(*graph_2));
}


TEST_F(GraphDeploymentOptimizerImplTest, CropInitGraph_Constants) {
  auto graph = InitBySharedConstGraph();

  std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
  auto &var_deployment_info = var_deployments["var_0"];
  auto &var_deployment_info_1 = var_deployments["var_1"];
  var_deployment_info.node_deployment = "node_deployment";
  var_deployment_info.tensor_deployment = "tensor_deployment";
  var_deployment_info_1.node_deployment = "node_deployment";
  var_deployment_info_1.tensor_deployment = "tensor_deployment";

  InitGraphCropHelper helper(graph, var_deployments);
  ASSERT_EQ(helper.CropGraph(), SUCCESS);
  ASSERT_TRUE(helper.IsCompleted());
  const auto &cropped_graph = helper.GetGraph();
  ASSERT_EQ(cropped_graph->GetAllNodesSize(), 6U);
  ASSERT_TRUE(helper.GetDataIndices().empty());
}

TEST_F(GraphDeploymentOptimizerImplTest, CropInitGraph_Constants_multi_times) {
  auto init_graph = InitBySharedConstGraph();
  ASSERT_EQ(init_graph->GetAllNodesSize(), 6);

  {
    std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
    auto &var_deployment_info = var_deployments["var_0"];
    var_deployment_info.node_deployment = "node_deployment";
    var_deployment_info.tensor_deployment = "tensor_deployment";

    InitGraphCropHelper helper(init_graph, var_deployments);
    ASSERT_EQ(helper.CropGraph(), SUCCESS);
    ASSERT_FALSE(helper.IsCompleted());
    const auto &cropped_graph = helper.GetGraph();
    ASSERT_EQ(cropped_graph->GetAllNodesSize(), 4U);
    ASSERT_EQ(init_graph->GetAllNodesSize(), 4);
  }

  {
    std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
    auto &var_deployment_info = var_deployments["var_1"];
    var_deployment_info.node_deployment = "node_deployment";
    var_deployment_info.tensor_deployment = "tensor_deployment";
    InitGraphCropHelper helper(init_graph, var_deployments);
    ASSERT_EQ(helper.CropGraph(), SUCCESS);
    ASSERT_TRUE(helper.IsCompleted());
    const auto &cropped_graph = helper.GetGraph();
    ASSERT_EQ(cropped_graph->GetAllNodesSize(), 4U);
  }
}

TEST_F(GraphDeploymentOptimizerImplTest, CropInitGraph_Input) {
  auto init_graph = InitGraph();
  ASSERT_EQ(init_graph->GetAllNodesSize(), 7);

  std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
  auto &var_deployment_info = var_deployments["var_0"];
  auto &var_deployment_info_1 = var_deployments["var_1"];
  var_deployment_info.node_deployment = "node_deployment";
  var_deployment_info.tensor_deployment = "tensor_deployment";
  var_deployment_info_1.node_deployment = "node_deployment";
  var_deployment_info_1.tensor_deployment = "tensor_deployment";

  InitGraphCropHelper helper(init_graph, var_deployments);
  ASSERT_EQ(helper.CropGraph(), SUCCESS);
  ASSERT_TRUE(helper.IsCompleted());
  const auto &cropped_graph = helper.GetGraph();
  ASSERT_EQ(cropped_graph->GetAllNodesSize(), 7U);
  ASSERT_EQ((std::vector<size_t>{0U, 1U}), helper.GetDataIndices());
}

TEST_F(GraphDeploymentOptimizerImplTest, CropInitGraph_Input_multi_times) {
  auto init_graph = InitGraph();
  ASSERT_EQ(init_graph->GetAllNodesSize(), 7);

  {
    std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
    auto &var_deployment_info = var_deployments["var_1"];
    var_deployment_info.node_deployment = "node_deployment";
    var_deployment_info.tensor_deployment = "tensor_deployment";

    InitGraphCropHelper helper(init_graph, var_deployments);
    ASSERT_EQ(helper.CropGraph(), SUCCESS);
    ASSERT_FALSE(helper.IsCompleted());
    const auto &cropped_graph = helper.GetGraph();
    ASSERT_EQ(cropped_graph->GetAllNodesSize(), 4U);
    ASSERT_EQ(init_graph->GetAllNodesSize(), 4);
    ASSERT_EQ((std::vector<size_t>{1U}), helper.GetDataIndices());
  }

  {
    std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
    auto &var_deployment_info = var_deployments["var_0"];
    var_deployment_info.node_deployment = "node_deployment";
    var_deployment_info.tensor_deployment = "tensor_deployment";
    InitGraphCropHelper helper(init_graph, var_deployments);
    ASSERT_EQ(helper.CropGraph(), SUCCESS);
    ASSERT_TRUE(helper.IsCompleted());
    const auto &cropped_graph = helper.GetGraph();
    ASSERT_EQ(cropped_graph->GetAllNodesSize(), 4U);
    ASSERT_EQ((std::vector<size_t>{0U}), helper.GetDataIndices());
  }
}

TEST_F(GraphDeploymentOptimizerImplTest, GraphSlicingWithSplitAndConcatNode) {
  // register infer func
  auto concat_infer_func = [](Operator &op) {
    auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
    op_desc->UpdateOutputDesc(0, GeTensorDesc(GeShape({16})));
    return GRAPH_SUCCESS;
  };
  auto split_infer_func = [](Operator &op) {
    auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
    for (size_t i = 0; i < op.GetOutputsSize(); ++i) {
      op_desc->UpdateOutputDesc(i, GeTensorDesc(GeShape({8})));
    }

    return GRAPH_SUCCESS;
  };
  OperatorFactoryImpl::RegisterInferShapeFunc(SPLIT, split_infer_func);
  OperatorFactoryImpl::RegisterInferShapeFunc(CONCAT_V2, concat_infer_func);

  // var sliced info
  tp::SlicedEdgeInfo var_sliced_edge_info;
  tp::PeerOutNodeInfo var_peer_out_node_info;
  var_peer_out_node_info.input_info.inserted_node_id = 0;
  var_peer_out_node_info.input_info.output_index = 0;
  var_peer_out_node_info.node_info.orig_node_info.node_name = "floor";
  var_peer_out_node_info.node_info.orig_node_info.sliced_id = 0;
  var_peer_out_node_info.node_info.input_indexes = {0};
  tp::PeerOutNodeInfo var_peer_out_node_info1;
  var_peer_out_node_info1.input_info.inserted_node_id = 0;
  var_peer_out_node_info1.input_info.output_index = 1;
  var_peer_out_node_info1.node_info.orig_node_info.node_name = "floor";
  var_peer_out_node_info1.node_info.orig_node_info.sliced_id = 1;
  var_peer_out_node_info1.node_info.input_indexes = {0};

  tp::InsertedNodeInfo var_inserted_node_info;
  var_inserted_node_info.id = 0;
  tp::InsertedNodeInput var_inserted_node_input;
  var_inserted_node_input.input_info.inserted_node_id = -1;
  var_inserted_node_input.input_info.output_index = 0;
  var_inserted_node_input.orig_node_info.node_name = "var_1";
  var_inserted_node_input.orig_node_info.sliced_id = -1;

  var_inserted_node_info.inputs = {var_inserted_node_input};
  var_inserted_node_info.task.task_type = "Split";
  std::shared_ptr<tp::SplitReshardTask> split_reshard_task(new tp::SplitReshardTask());
  split_reshard_task->split_dim = 0;
  split_reshard_task->num_split = 2;
  var_inserted_node_info.task.split_reshard_task = split_reshard_task;
  tp::OutputSlicedRes var_output_sliced_res;
  var_output_sliced_res.inserted_nodes_info = {var_inserted_node_info};
  var_output_sliced_res.peer_out_nodes = {var_peer_out_node_info, var_peer_out_node_info1};
  var_sliced_edge_info.steps_sliced = {var_output_sliced_res};

  tp::NodeSliceStrategy var_node_slice_strategy;
  var_node_slice_strategy.size = 1;
  var_node_slice_strategy.outputs_sliced_edge_info.emplace(0, var_sliced_edge_info);

  // floor node sliced info
  tp::NodeSliceStrategy floor_node_slice_strategy;
  tp::DimSlice dim_slice;
  dim_slice.begin = 0;
  dim_slice.end = 8;
  tp::DimSlice dim_slice1;
  dim_slice1.begin = 8;
  dim_slice1.end = 16;
  tp::TensorShapeSlicedInfo floor_shape_sliced_info;
  floor_shape_sliced_info.axis_slices.push_back({dim_slice, dim_slice1});

  floor_node_slice_strategy.output_shape_sliced_info.emplace(0, floor_shape_sliced_info);
  floor_node_slice_strategy.input_shape_sliced_info.emplace(0, floor_shape_sliced_info);
  floor_node_slice_strategy.size = 2;

  tp::SlicedEdgeInfo floor_sliced_edge_info;
  tp::PeerOutNodeInfo floor_peer_out_node_info;
  floor_peer_out_node_info.input_info.inserted_node_id = -1;
  floor_peer_out_node_info.input_info.output_index = 0;
  floor_peer_out_node_info.node_info.orig_node_info.node_name = "sqrt";
  floor_peer_out_node_info.node_info.orig_node_info.sliced_id = 0;
  floor_peer_out_node_info.node_info.input_indexes = {0};
  tp::OutputSlicedRes floor_output_sliced_res;
  floor_output_sliced_res.peer_out_nodes.push_back({floor_peer_out_node_info});
  floor_sliced_edge_info.steps_sliced.push_back(floor_output_sliced_res);

  tp::PeerOutNodeInfo floor_peer_out_node_info1;
  floor_peer_out_node_info1.input_info.inserted_node_id = -1;
  floor_peer_out_node_info1.input_info.output_index = 0;
  floor_peer_out_node_info1.node_info.orig_node_info.node_name = "sqrt";
  floor_peer_out_node_info1.node_info.orig_node_info.sliced_id = 1;
  floor_peer_out_node_info1.node_info.input_indexes = {0};
  tp::OutputSlicedRes floor_output_sliced_res1;
  floor_output_sliced_res1.peer_out_nodes.push_back({floor_peer_out_node_info1});
  floor_sliced_edge_info.steps_sliced.push_back(floor_output_sliced_res1);
  floor_node_slice_strategy.outputs_sliced_edge_info.emplace(0, floor_sliced_edge_info);

  floor_node_slice_strategy.dependencies.push_back({});
  floor_node_slice_strategy.dependencies.push_back({std::make_pair("sqrt", 0)});

  // sqrt node sliced info
  tp::NodeSliceStrategy sqrt_node_slice_strategy;
  tp::TensorShapeSlicedInfo sqrt_shape_sliced_info;
  sqrt_shape_sliced_info.axis_slices.push_back({dim_slice, dim_slice1});

  sqrt_node_slice_strategy.input_shape_sliced_info.emplace(0, sqrt_shape_sliced_info);
  sqrt_node_slice_strategy.output_shape_sliced_info.emplace(0, sqrt_shape_sliced_info);

  sqrt_node_slice_strategy.size = 2;

  tp::SlicedEdgeInfo sqrt_sliced_edge_info;
  tp::PeerOutNodeInfo sqrt_peer_out_node_info;
  sqrt_peer_out_node_info.input_info.inserted_node_id = 1;
  sqrt_peer_out_node_info.input_info.output_index = 0;
  sqrt_peer_out_node_info.node_info.orig_node_info.node_name = "Node_Output";
  sqrt_peer_out_node_info.node_info.orig_node_info.sliced_id = -1;
  sqrt_peer_out_node_info.node_info.input_indexes = {0};
  tp::OutputSlicedRes sqrt_output_sliced_res;
  tp::InsertedNodeInfo inserted_node_info;
  inserted_node_info.id = 1;
  tp::InsertedNodeInput inserted_node_input;
  inserted_node_input.input_info.inserted_node_id = -1;
  inserted_node_input.input_info.output_index = 0;
  inserted_node_input.orig_node_info.node_name = "sqrt";
  inserted_node_input.orig_node_info.sliced_id = 0;
  tp::InsertedNodeInput inserted_node_input1;
  inserted_node_input1.input_info.inserted_node_id = -1;
  inserted_node_input1.input_info.output_index = 0;
  inserted_node_input1.orig_node_info.node_name = "sqrt";
  inserted_node_input1.orig_node_info.sliced_id = 1;
  inserted_node_info.inputs = {inserted_node_input, inserted_node_input1};
  inserted_node_info.task.task_type = "Concat";
  std::shared_ptr<tp::ConcatReshardTask> concat_reshard_task(new tp::ConcatReshardTask());
  concat_reshard_task->concat_dim = 0;
  inserted_node_info.task.concat_reshard_task = concat_reshard_task;
  sqrt_output_sliced_res.peer_out_nodes.push_back({sqrt_peer_out_node_info});
  sqrt_output_sliced_res.inserted_nodes_info.push_back(inserted_node_info);
  sqrt_sliced_edge_info.steps_sliced.push_back(sqrt_output_sliced_res);

  tp::PeerOutNodeInfo sqrt_peer_out_node_info1;
  sqrt_peer_out_node_info1.input_info.inserted_node_id = 1;
  sqrt_peer_out_node_info1.input_info.output_index = 0;
  sqrt_peer_out_node_info1.node_info.orig_node_info.node_name = "Node_Output";
  sqrt_peer_out_node_info1.node_info.orig_node_info.sliced_id = -1;
  sqrt_peer_out_node_info1.node_info.input_indexes = {0};
  tp::OutputSlicedRes sqrt_output_sliced_res1;
  sqrt_output_sliced_res1.peer_out_nodes.push_back({sqrt_peer_out_node_info1});
  sqrt_output_sliced_res1.inserted_nodes_info.push_back(inserted_node_info);
  sqrt_sliced_edge_info.steps_sliced.push_back(sqrt_output_sliced_res1);
  sqrt_node_slice_strategy.outputs_sliced_edge_info.emplace(0, sqrt_sliced_edge_info);

  auto graph = NormalGraphSliceGraph();
  std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> nodes_sliced_infos;
  nodes_sliced_infos.emplace_back(std::make_pair(graph->FindNode("var_1"), var_node_slice_strategy));
  nodes_sliced_infos.emplace_back(std::make_pair(graph->FindNode("floor"), floor_node_slice_strategy));
  nodes_sliced_infos.emplace_back(std::make_pair(graph->FindNode("sqrt"), sqrt_node_slice_strategy));

  (void)GraphDeploymentOptimizer::OptimizeByGraphSlicing(nodes_sliced_infos, graph);

  auto floor_0 = graph->FindNode("floor_by_graph_slice_0");
  EXPECT_EQ(floor_0 != nullptr, true);
  auto floor_1 = graph->FindNode("floor_by_graph_slice_1");
  EXPECT_EQ(floor_1 != nullptr, true);
  EXPECT_EQ(floor_1->GetInControlAnchor()->GetPeerOutControlAnchors().at(1)->GetOwnerNode()->GetName(),
            "sqrt_by_graph_slice_0");
  EXPECT_EQ(floor_1->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName(),
            "split_by_graph_slice_0");
  auto sqrt_0 = graph->FindNode("sqrt_by_graph_slice_0");
  EXPECT_EQ(sqrt_0 != nullptr, true);
  auto sqrt_1 = graph->FindNode("sqrt_by_graph_slice_1");
  EXPECT_EQ(sqrt_1 != nullptr, true);
  EXPECT_EQ(sqrt_0->GetOutDataAnchor(0)->GetPeerInDataAnchors().at(0)->GetOwnerNode()->GetName(),
            "concat_by_graph_slice_1");
  EXPECT_EQ(sqrt_1->GetOutDataAnchor(0)->GetPeerInDataAnchors().at(0)->GetOwnerNode()->GetName(),
            "concat_by_graph_slice_1");
  auto net_output = graph->FindNode("Node_Output");
  EXPECT_EQ(net_output != nullptr, true);
  EXPECT_EQ(net_output->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName(),
            "concat_by_graph_slice_1");
  OperatorFactoryImpl::operator_infershape_funcs_->erase(CONCAT_V2);
  OperatorFactoryImpl::operator_infershape_funcs_->erase(SPLIT);
}
TEST_F(GraphDeploymentOptimizerImplTest, GraphSlicingWithReduceNode) {
  // register infer func
  auto concat_infer_func = [](Operator &op) {
    auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
    op_desc->UpdateOutputDesc(0, GeTensorDesc(GeShape({2, 16})));
    return GRAPH_SUCCESS;
  };
  auto expand_dims_infer_func = [](Operator &op) {
    auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
    op_desc->UpdateOutputDesc(0, GeTensorDesc(GeShape({1, 16})));
    return GRAPH_SUCCESS;
  };
  auto reduce_sum_infer_func = [](Operator &op) {
    auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
    op_desc->UpdateOutputDesc(0, GeTensorDesc(GeShape({16})));
    return GRAPH_SUCCESS;
  };
  OperatorFactoryImpl::RegisterInferShapeFunc(CONCAT_V2, concat_infer_func);
  OperatorFactoryImpl::RegisterInferShapeFunc(EXPANDDIMS, expand_dims_infer_func);
  OperatorFactoryImpl::RegisterInferShapeFunc(REDUCESUM, reduce_sum_infer_func);

  // floor node sliced info
  tp::NodeSliceStrategy floor_node_slice_strategy;
  floor_node_slice_strategy.size = 2;

  tp::SlicedEdgeInfo floor_sliced_edge_info;
  tp::PeerOutNodeInfo floor_peer_out_node_info;
  floor_peer_out_node_info.input_info.inserted_node_id = 0;
  floor_peer_out_node_info.input_info.output_index = 0;
  floor_peer_out_node_info.node_info.orig_node_info.node_name = "Node_Output";
  floor_peer_out_node_info.node_info.orig_node_info.sliced_id = -1;
  floor_peer_out_node_info.node_info.input_indexes = {0};
  tp::OutputSlicedRes floor_output_sliced_res;
  tp::InsertedNodeInfo floor_inserted_node_info;
  floor_inserted_node_info.id = 0;
  tp::InsertedNodeInput floor_inserted_node_input;
  floor_inserted_node_input.input_info.inserted_node_id = -1;
  floor_inserted_node_input.input_info.output_index = 0;
  floor_inserted_node_input.orig_node_info.node_name = "floor";
  floor_inserted_node_input.orig_node_info.sliced_id = 0;
  tp::InsertedNodeInput floor_inserted_node_input1;
  floor_inserted_node_input1.input_info.inserted_node_id = -1;
  floor_inserted_node_input1.input_info.output_index = 0;
  floor_inserted_node_input1.orig_node_info.node_name = "floor";
  floor_inserted_node_input1.orig_node_info.sliced_id = 1;
  floor_inserted_node_info.inputs = {floor_inserted_node_input, floor_inserted_node_input1};
  floor_inserted_node_info.task.task_type = "LocalReduce";
  std::shared_ptr<tp::LocalReduceReshardTask> reduce_reshard_task(new tp::LocalReduceReshardTask());
  reduce_reshard_task->op_type = "ReduceSum";
  floor_inserted_node_info.task.local_reduce_reshard_task = reduce_reshard_task;
  floor_output_sliced_res.peer_out_nodes.push_back({floor_peer_out_node_info});
  floor_output_sliced_res.inserted_nodes_info.push_back(floor_inserted_node_info);
  floor_sliced_edge_info.steps_sliced.push_back(floor_output_sliced_res);
  floor_sliced_edge_info.steps_sliced.push_back(floor_output_sliced_res);

  floor_node_slice_strategy.outputs_sliced_edge_info.emplace(0, floor_sliced_edge_info);

  auto graph = GraphSliceWithReduceGraph();
  ComputeGraphPtr parent_graph = std::make_shared<ComputeGraph>("parent_graph");
  graph->SetParentGraph(parent_graph);
  std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> nodes_sliced_infos;
  nodes_sliced_infos.emplace_back(std::make_pair(graph->FindNode("floor"), floor_node_slice_strategy));

  (void)GraphDeploymentOptimizer::OptimizeByGraphSlicing(nodes_sliced_infos, graph);

  auto floor_0 = graph->FindNode("floor_by_graph_slice_0");
  EXPECT_EQ(floor_0 != nullptr, true);
  auto floor_1 = graph->FindNode("floor_by_graph_slice_1");
  EXPECT_EQ(floor_1 != nullptr, true);
  EXPECT_EQ(floor_1->GetOutDataAnchor(0)->GetPeerInDataAnchors().at(0)->GetOwnerNode()->GetName(),
            "expand_dims_before_local_reduce_1normal_graph_by_graph_slice_0");
  auto reduce = graph->FindNode("reducenormal_graph_by_graph_slice_0");
  EXPECT_EQ(reduce != nullptr, true);
  EXPECT_EQ(reduce->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode()->GetName(),
            "concat_before_local_reducenormal_graph_by_graph_slice_0");
  OperatorFactoryImpl::operator_infershape_funcs_->erase(CONCAT_V2);
  OperatorFactoryImpl::operator_infershape_funcs_->erase(REDUCESUM);
  OperatorFactoryImpl::operator_infershape_funcs_->erase(EXPANDDIMS);
}

TEST_F(GraphDeploymentOptimizerImplTest, GraphSlicingWithConstNode) {
  ge::KernelFactory::Instance().creator_map_[SLICED] = []() { return MakeShared<MockSliceKernel>(); };
  // const node sliced info
  tp::NodeSliceStrategy node_slice_strategy;
  tp::DimSlice dim_slice;
  dim_slice.begin = 0;
  dim_slice.end = 2;
  tp::DimSlice dim_slice1;
  dim_slice1.begin = 2;
  dim_slice1.end = 4;
  tp::TensorShapeSlicedInfo shape_sliced_info;
  shape_sliced_info.axis_slices.push_back({dim_slice, dim_slice1});
  tp::DimSlice dim1_slice;
  dim1_slice.begin = 0;
  dim1_slice.end = 4;
  tp::DimSlice dim1_slice1;
  dim1_slice1.begin = 4;
  dim1_slice1.end = 8;
  shape_sliced_info.axis_slices.push_back({dim1_slice, dim1_slice1});

  node_slice_strategy.output_shape_sliced_info.emplace(0, shape_sliced_info);
  node_slice_strategy.size = 4;
  tp::SlicedEdgeInfo sliced_edge_info;
  for (int32_t i = 0; i < 4; ++i) {
    tp::PeerOutNodeInfo peer_out_node_info;
    peer_out_node_info.input_info.inserted_node_id = -1;
    peer_out_node_info.input_info.output_index = 0;
    peer_out_node_info.node_info.orig_node_info.node_name = "netoutput";
    peer_out_node_info.node_info.orig_node_info.sliced_id = -1;
    peer_out_node_info.node_info.input_indexes = {static_cast<uint32_t>(i)};
    tp::OutputSlicedRes output_sliced_res;
    output_sliced_res.peer_out_nodes.push_back({peer_out_node_info});
    sliced_edge_info.steps_sliced.push_back(output_sliced_res);
  }

  node_slice_strategy.outputs_sliced_edge_info.emplace(0, sliced_edge_info);

  auto constant = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
  auto net_output = OP_CFG(NETOUTPUT).InCnt(4).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {2, 4});
  DEF_GRAPH(g) {
    CHAIN(NODE("constant", constant)->EDGE(0, 0)->NODE("netoutput", net_output));
    CHAIN(NODE("constant1", constant)->EDGE(0, 1)->NODE("netoutput", net_output));
    CHAIN(NODE("constant2", constant)->EDGE(0, 2)->NODE("netoutput", net_output));
    CHAIN(NODE("constant3", constant)->EDGE(0, 3)->NODE("netoutput", net_output));

  };

  auto graph = ToGeGraph(g);
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  auto constant_node = compute_graph->FindNode("constant");
  std::vector<uint8_t> float_value(4 * 8 * sizeof(int32_t));
  auto *int_value = reinterpret_cast<int32_t *>(float_value.data());
  for (int32_t i = 0; i < 32; ++i) {
    int_value[i] = i;
  }
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(float_value);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);
  AttrUtils::SetTensor(constant_node->GetOpDesc(), ATTR_NAME_WEIGHTS, value_tensor);

  std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> nodes_sliced_infos;
  nodes_sliced_infos.emplace_back(std::make_pair(constant_node, node_slice_strategy));

  Status ret = GraphDeploymentOptimizer::OptimizeByGraphSlicing(nodes_sliced_infos, compute_graph);
  EXPECT_EQ(ret, SUCCESS);

  std::vector<std::vector<int32_t>> expected;
  expected.emplace_back(std::vector<int32_t>{{0, 1, 2, 3, 8, 9, 10, 11}});
  expected.emplace_back(std::vector<int32_t>{{4, 5, 6, 7, 12, 13, 14, 15}});
  expected.emplace_back(std::vector<int32_t>{{16, 17, 18, 19, 24, 25, 26, 27}});
  expected.emplace_back(std::vector<int32_t>{{20, 21, 22, 23, 28, 29, 30, 31}});
  for (int32_t i = 0; i < 4; ++i) {
    auto const_node = compute_graph->FindNode("constant_by_graph_slice_" + std::to_string(i));
    EXPECT_EQ(const_node != nullptr, true);
    ConstGeTensorPtr sharded_tensor;
    ASSERT_TRUE(AttrUtils::GetTensor(const_node->GetOpDesc(), ATTR_NAME_WEIGHTS, sharded_tensor));
    ASSERT_TRUE(sharded_tensor->GetData().data() != nullptr);
    ASSERT_EQ(sharded_tensor->GetData().size(), 2 * 4 * sizeof(int32_t));
    const auto *const_value = reinterpret_cast<const int32_t *>(sharded_tensor->GetData().data());
    std::vector<int32_t> result(const_value, const_value + 8);
    ASSERT_EQ(result, expected[i]);
  }
  ge::KernelFactory::Instance().creator_map_.erase(SLICED);
}
} // namespace ge

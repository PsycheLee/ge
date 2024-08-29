/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "graph/operator_factory_impl.h"
#include "graph/manager/graph_manager.h"
#include "inc/kernel_factory.h"
#include "inc/kernel.h"
#include "macro_utils/dt_public_unscope.h"
#include "utils/synchronizer.h"

#include "external/ge/ge_api.h"
#include "external/ge_common/ge_api_types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "framework/common/types.h"
#include "framework/pne/graph_deployment_optimizer.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "depends/runtime/src/runtime_stub.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/assert/graph_assert.h"
#include "exec_runtime/execution_runtime.h"
#include "runtime/deploy/local_model_deployer.h"
#include "ge_local_context.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "pne/manager/process_node_engine_manager.h"
#include "pne/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "pne/cpu/cpu_process_node_engine.h"
#include "pne/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "graph/passes/feature/graph_slicing_pass.h"
#include "graph/utils/constant_utils.h"
#include "graph/detail/attributes_holder.h"
#include "common/file_constant_utils.h"
#include "graph/ge_context.h"
#include "graph/execute/model_executor.h"
#include "register/op_impl_space_registry.h"
#include "common/env_path.h"

using namespace ge::tp;
using namespace ge;
namespace st {
class MockSliceKernel : public Kernel {
 public:
  Status Compute(const ge::OpDescPtr op_desc_ptr,
                 const vector<ge::ConstGeTensorPtr> &input,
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

class GraphBuilder {
 public:
  explicit GraphBuilder(const std::string &name) { graph_ = std::make_shared<ComputeGraph>(name); }
  NodePtr AddNode(const std::string &name, const std::string &type, int in_cnt, int out_cnt, uint32_t thread_dim = 1U,
                  std::vector<int64_t> shape = {1, 1, 224, 224},
                  Format format = FORMAT_NCHW, DataType data_type = DT_FLOAT);
  NodePtr AddNode(const std::string &name, const std::string &type,
                  std::initializer_list<std::string> input_names,
                  std::initializer_list<std::string> output_names,
                  Format format = FORMAT_NCHW, DataType data_type = DT_FLOAT,
                  std::vector<int64_t> shape = {1, 1, 224, 224});
  void AddDataEdge(const NodePtr &src_node, int src_idx, const NodePtr &dst_node, int dst_idx);
  void AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node);
  ComputeGraphPtr GetGraph() {
    graph_->TopologicalSorting();
    return graph_;
  }

 private:
  ComputeGraphPtr graph_;
};

NodePtr GraphBuilder::AddNode(const std::string &name, const std::string &type, int in_cnt, int out_cnt,
                              uint32_t thread_dim, std::vector<int64_t> shape, Format format, DataType data_type) {
  auto tensor_desc = std::make_shared<GeTensorDesc>();
  tensor_desc->SetShape(GeShape(shape));
  tensor_desc->SetFormat(format);
  tensor_desc->SetDataType(data_type);
  tensor_desc->SetOriginFormat(format);
  tensor_desc->SetOriginShape(GeShape(shape));
  tensor_desc->SetOriginDataType(data_type);

  int64_t tensor_size = 0;
  TensorUtils::CalcTensorMemSize(tensor_desc->GetShape(), format, data_type, tensor_size);
  TensorUtils::SetSize(*tensor_desc, tensor_size);

  auto op_desc = std::make_shared<OpDesc>(name, type);
  for (int i = 0; i < in_cnt; ++i) {
    op_desc->AddInputDesc(tensor_desc->Clone());
  }
  for (int i = 0; i < out_cnt; ++i) {
    op_desc->AddOutputDesc(tensor_desc->Clone());
    auto output_op_desc = op_desc->MutableOutputDesc(i);
    if (thread_dim != 1U) {
      AttrUtils::SetInt(output_op_desc, ATTR_NAME_FFTS_SUB_TASK_TENSOR_SIZE, tensor_size / thread_dim);
    }
  }

  return graph_->AddNode(op_desc);
}
void GraphBuilder::AddDataEdge(const NodePtr &src_node, int src_idx, const NodePtr &dst_node, int dst_idx) {
  GraphUtils::AddEdge(src_node->GetOutDataAnchor(src_idx), dst_node->GetInDataAnchor(dst_idx));
}
void GraphBuilder::AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node) {
  GraphUtils::AddEdge(src_node->GetOutControlAnchor(), dst_node->GetInControlAnchor());
}
NodePtr GraphBuilder::AddNode(const string &name, const string &type, std::initializer_list<std::string> input_names,
                              std::initializer_list<std::string> output_names, Format format, DataType data_type,
                              std::vector<int64_t> shape) {
  auto tensor_desc = std::make_shared<GeTensorDesc>();
  tensor_desc->SetShape(GeShape(shape));
  tensor_desc->SetFormat(format);
  tensor_desc->SetDataType(data_type);
  tensor_desc->SetOriginFormat(format);
  tensor_desc->SetOriginShape(GeShape(shape));
  tensor_desc->SetOriginDataType(data_type);

  auto op_desc = std::make_shared<OpDesc>(name, type);
  for (auto &input_name : input_names) {
    op_desc->AddInputDesc(input_name, tensor_desc->Clone());
  }
  for (auto &output_name :output_names) {
    op_desc->AddOutputDesc(output_name, tensor_desc->Clone());
  }

  return graph_->AddNode(op_desc);
}
}

namespace ge {
namespace {
std::function<Status(const std::map<std::string, std::string> &options,
                     ComputeGraphPtr &compute_graph)> mock_gen_deploy_plan;
constexpr char_t kHasEvalStrategy[] = "HasEvalStrategy";
}
class ParallelPartitionTest : public testing::Test {
 protected:
  static Shape slice_by_axes_infer_output_shape_;
  const string json_path = PathUtils::Join({EnvPath().GetAirBasePath(), "/tests/st/st_run_data/json/partition/"});
  void SetUp() {}
  void TearDown() {
    MmpaStub::GetInstance().Reset();
    RuntimeStub::Reset();
    mock_gen_deploy_plan = nullptr;
    ExecutionRuntime::SetExecutionRuntime(nullptr);
    ParallelOptionParser::Instance().ResetStatus();
  }

  void EXPECT_RunManualTpTest(const std::string &run_flag);

  class FakeOptimizer : public FakeGraphOptimizer {
   public:
    Status OptimizeOriginalGraphJudgeInsert(ComputeGraph &graph) override {
      for (const auto &node : graph.GetAllNodes()) {
        const auto &op_desc = node->GetOpDesc();
        GE_CHECK_NOTNULL(op_desc);
        for (const auto &tensor_desc : op_desc->GetAllInputsDescPtr()) {
          int64_t tensor_size = 0;
          TensorUtils::GetTensorSizeInBytes(*tensor_desc, tensor_size);
          TensorUtils::SetSize(*tensor_desc, tensor_size);
        }
        for (const auto &tensor_desc : op_desc->GetAllOutputsDescPtr()) {
          int64_t tensor_size = 0;
          TensorUtils::GetTensorSizeInBytes(*tensor_desc, tensor_size);
          TensorUtils::SetSize(*tensor_desc, tensor_size);
        }
      }
      return SUCCESS;
    }
  };

  static void SetUpTestCase() {
    GeRunningEnvFaker ge_env;
    auto fake_optimizer = MakeShared<FakeOptimizer>();
    ge_env.InstallDefault();
    ge_env.Install(FakeEngine("FakeGraphOptimizer").GraphOptimizer("FakeGraphOptimizer", fake_optimizer));

    auto default_infer_func = [](Operator &op) {
      auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
      if (op.GetOutputsSize() > 0 && op.GetInputsSize() > 0) {
        op_desc->UpdateOutputDesc(0, op_desc->GetInputDesc(0));
      }
      return GRAPH_SUCCESS;
    };

    auto slice_infer_func = [](Operator &op) {
      const auto &op_desc = OpDescUtils::GetOpDescFromOperator(op);
      if (op.GetOutputsSize() > 0 && op.GetInputsSize() > 0) {
        const auto &output_tensor_desc = MakeShared<GeTensorDesc>(GeShape({2, 4}), FORMAT_ND, DT_FLOAT);
        op_desc->UpdateOutputDesc(0, *output_tensor_desc);
      }
      return GRAPH_SUCCESS;
    };

    backup_infer_func_ = std::move(OperatorFactoryImpl::operator_infershape_funcs_);
    const auto slice_by_axes_infer_func = [](Operator &op) -> graphStatus {Tensor offsets_tensor;
      if (!slice_by_axes_infer_output_shape_.GetDims().empty()) {
        TensorDesc tensordesc_output = op.GetOutputDescByName("y");
        tensordesc_output.SetShape(slice_by_axes_infer_output_shape_);
        GELOGI("output_shape=%s", ToString(tensordesc_output.GetShape().GetDims()).c_str());
        (void) op.UpdateOutputDesc("y", tensordesc_output);
      }
      return GRAPH_SUCCESS;
    };
    OperatorFactoryImpl::RegisterInferShapeFunc(DATA, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SPLIT, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SLICE, slice_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SLICEWITHAXES, slice_by_axes_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CONCAT_V2, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(REDUCESUM, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(TRANSPOSE, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(RESHAPE, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(PARTITIONEDCALL, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMBROADCAST, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMALLREDUCE, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMALLGATHER, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMRECEIVE, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(HCOMSEND, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc("HcomAllToAll", default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(NETOUTPUT, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(RELU, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(NEG, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SQUARE, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(SQRT, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(GATHERV2, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CONSTANT, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(CAST, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc("Div", default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(MUL, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(END, default_infer_func);
    OperatorFactoryImpl::RegisterInferShapeFunc(PLACEHOLDER, default_infer_func);

    backup_creator_map_ = std::move(KernelFactory::Instance().creator_map_);
    KernelFactory::Instance().creator_map_.erase(GATHERV2);
    ge::KernelFactory::Instance().creator_map_[SLICED] = []() {
      return MakeShared<st::MockSliceKernel>();
    };
  }

  static void TearDownTestCase() {
    OperatorFactoryImpl::operator_infershape_funcs_ = std::move(backup_infer_func_);
    KernelFactory::Instance().creator_map_ = backup_creator_map_;

    GeRunningEnvFaker ge_env;
    ge_env.InstallDefault();

  }
  static std::shared_ptr<std::map<std::string, InferShapeFunc>> backup_infer_func_;
  static std::map<std::string, KernelFactory::KERNEL_CREATOR_FUN> backup_creator_map_;

  static void CreateGraphWithPartitionedCall(ComputeGraphPtr &root_graph, ComputeGraphPtr &subgraph) {
    DEF_GRAPH(g_sub) {
                       auto pc_data = OP_CFG(DATA)
                           .InCnt(1)
                           .OutCnt(1)
                           .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
                           .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

                       auto var = OP_CFG(VARIABLE)
                           .InCnt(1)
                           .OutCnt(1)
                           .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

                       auto assign = OP_CFG(ASSIGN)
                           .InCnt(2)
                           .OutCnt(1)
                           .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

                       auto net_output = OP_CFG(NETOUTPUT)
                           .InCnt(1)
                           .OutCnt(1)
                           .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});
                       CHAIN(NODE("var", var)->NODE("dst_node", assign)->NODE("pc_NetOutput", net_output));
                       CHAIN(NODE("pc_data", pc_data)->NODE("dst_node", assign));
                     };

    subgraph = ToComputeGraph(g_sub);

    DEF_GRAPH(g0) {
                    auto constant = OP_CFG(DATA)
                        .InCnt(1)
                        .OutCnt(1)
                        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

                    auto partitioned_call = OP_CFG(PARTITIONEDCALL)
                        .InCnt(1)
                        .OutCnt(1)
                        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4})
                        .Build("root_PartitionedCall");

                    auto net_output = OP_CFG(NETOUTPUT)
                        .InCnt(1)
                        .OutCnt(1)
                        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

                    partitioned_call->RegisterSubgraphIrName("f", SubgraphType::kStatic);
                    partitioned_call->AddSubgraphName(subgraph->GetName());
                    partitioned_call->SetSubgraphInstanceName(0, subgraph->GetName());
                    CHAIN(NODE("root_data", constant)->NODE(partitioned_call)->NODE("root_netoutput", net_output));
    };
    root_graph = ToComputeGraph(g0);
    subgraph->SetParentNode(root_graph->FindNode("root_PartitionedCall"));
    subgraph->SetParentGraph(root_graph);
    root_graph->AddSubGraph(subgraph);
    ASSERT_EQ(root_graph->TopologicalSorting(), GRAPH_SUCCESS);
  }

  ComputeGraphPtr VarInitGraph() {
    DEF_GRAPH(init_var_graph) {
      auto data_0 = OP_CFG(DATA)
          .InCnt(1)
          .OutCnt(1)
          .Attr(ATTR_NAME_INDEX, 0)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto assign = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto data_1 = OP_CFG(DATA)
          .InCnt(1)
          .OutCnt(1)
          .Attr(ATTR_NAME_INDEX, 1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto variable_1 = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto assign_1 = OP_CFG(ASSIGN)
          .InCnt(2)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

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

  ComputeGraphPtr TrainGraph() {
    DEF_GRAPH(train_graph) {
      auto variable = OP_CFG(VARIABLE)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

      auto netoutput = OP_CFG(NETOUTPUT)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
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
  void MakeGraphWithGraphSlicingScope(ComputeGraphPtr &graph, std::string scope_name, std::string scope_name1) {
    GeTensorDesc scalar_tensor(GeShape(), ge::FORMAT_NCHW, ge::DT_FLOAT);

    auto x_desc = std::make_shared<OpDesc>(scope_name + "/x", VARIABLEV2);
    x_desc->AddOutputDesc(scalar_tensor);
    auto x_node = graph->AddNode(x_desc);

    auto sqrt_desc0 = std::make_shared<OpDesc>(scope_name + "/sqrt", SQRT);
    (void)AttrUtils::SetStr(sqrt_desc0, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
    (void)AttrUtils::SetStr(sqrt_desc0, ge::ATTR_NAME_GRAPH_SLICE_NUM, "2");
    sqrt_desc0->AddInputDesc(scalar_tensor);
    sqrt_desc0->AddOutputDesc(scalar_tensor);
    auto sqrt_node0 = graph->AddNode(sqrt_desc0);

    auto pow_desc0 = std::make_shared<OpDesc>("pow", POW);
    pow_desc0->AddInputDesc(scalar_tensor);
    pow_desc0->AddOutputDesc(scalar_tensor);
    auto pow_node0 = graph->AddNode(pow_desc0);

    auto sqrt_desc1 = std::make_shared<OpDesc>(scope_name + "/sqrt_1", SQRT);
    (void)AttrUtils::SetStr(sqrt_desc1, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
    (void)AttrUtils::SetStr(sqrt_desc1, ge::ATTR_NAME_GRAPH_SLICE_NUM, "2");
    sqrt_desc1->AddInputDesc(scalar_tensor);
    sqrt_desc1->AddOutputDesc(scalar_tensor);
    auto sqrt_node1 = graph->AddNode(sqrt_desc1);

    auto pow_desc1 = std::make_shared<OpDesc>("pow_1", POW);
    pow_desc1->AddInputDesc(scalar_tensor);
    pow_desc1->AddOutputDesc(scalar_tensor);
    auto pow_node1 = graph->AddNode(pow_desc1);

    auto sqrt_desc2 = std::make_shared<OpDesc>(scope_name1 + "/sqrt_2", SQRT);
    (void)AttrUtils::SetStr(sqrt_desc2, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name1);
    (void)AttrUtils::SetStr(sqrt_desc2, ge::ATTR_NAME_GRAPH_SLICE_NUM, "4");
    sqrt_desc2->AddInputDesc(scalar_tensor);
    sqrt_desc2->AddOutputDesc(scalar_tensor);
    auto sqrt_node2 = graph->AddNode(sqrt_desc2);

    auto output_desc = std::make_shared<OpDesc>("SliceNum-None-NpuGraphSlicing/NetOutput", "NetOutput");
    output_desc->AddInputDesc(scalar_tensor);
    output_desc->AddInputDesc(scalar_tensor);
    output_desc->AddOutputDesc(scalar_tensor);
    auto output_node = graph->AddNode(output_desc);

    auto partitioncall_0_desc = std::make_shared<OpDesc>("partitioncall_0", PARTITIONEDCALL);
    (void)AttrUtils::SetStr(partitioncall_0_desc, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name1);
    (void)AttrUtils::SetStr(partitioncall_0_desc, ge::ATTR_NAME_GRAPH_SLICE_NUM, "4");
    partitioncall_0_desc->AddOutputDesc(scalar_tensor);
    auto partitioncall_0 = graph->AddNode(partitioncall_0_desc);
    // 1.build partitioncall_0 sub graph
    auto p1_sub_builder = st::GraphBuilder("partitioncall_0_sub");
    const auto &partitioncall_0_const1 = p1_sub_builder.AddNode("partitioncall_0_const1", CONSTANT, 0, 1);
    const auto &partitioncall_0_netoutput = p1_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 1);
    AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
    p1_sub_builder.AddDataEdge(partitioncall_0_const1, 0, partitioncall_0_netoutput, 0);
    const auto &sub_graph = p1_sub_builder.GetGraph();
    sub_graph->SetParentNode(partitioncall_0);
    sub_graph->SetParentGraph(graph);
    partitioncall_0->GetOpDesc()->AddSubgraphName("f");
    partitioncall_0->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall_0_sub");
    graph->AddSubgraph(sub_graph->GetName(), sub_graph);

    (void)GraphUtils::AddEdge(x_node->GetOutDataAnchor(0), sqrt_node0->GetInDataAnchor(0));
    (void)GraphUtils::AddEdge(sqrt_node0->GetOutDataAnchor(0), pow_node0->GetInDataAnchor(0));
    (void)GraphUtils::AddEdge(pow_node0->GetOutDataAnchor(0), sqrt_node1->GetInDataAnchor(0));
    (void)GraphUtils::AddEdge(sqrt_node1->GetOutDataAnchor(0), pow_node1->GetInDataAnchor(0));
    (void)GraphUtils::AddEdge(pow_node1->GetOutDataAnchor(0), sqrt_node2->GetInDataAnchor(0));
    (void)GraphUtils::AddEdge(sqrt_node2->GetOutDataAnchor(0), output_node->GetInDataAnchor(0));
    (void)GraphUtils::AddEdge(partitioncall_0->GetOutDataAnchor(0), output_node->GetInDataAnchor(1));
  }

};
// class ParallelPartitionTest

std::shared_ptr<std::map<std::string, InferShapeFunc>> ParallelPartitionTest::backup_infer_func_;
std::map<std::string, KernelFactory::KERNEL_CREATOR_FUN> ParallelPartitionTest::backup_creator_map_;

namespace {
class RuntimeMock : public RuntimeStub {
 public:
  rtError_t rtGetIsHeterogenous(int32_t *heterogeneous) override {
    *heterogeneous = 1;
    return RT_ERROR_NONE;
  }
};

class ExchangeServiceMock : public ExchangeService {
 public:
  Status CreateQueue(int32_t device_id,
                     const string &name,
                     const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, const FillFunc &fill_func,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status DestroyQueue(int32_t device_id, uint32_t queue_id) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, const void *data, size_t size,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const std::vector<BuffInfo> &buffs,
                 const ControlInfo &control_info) override {
    return SUCCESS;
  }
  Status Peek(int32_t device_id, uint32_t queue_id, size_t &size) override {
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
  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) {
    return 0;
  }
  Status Dequeue(int32_t, uint32_t, void *, size_t, ExchangeService::ControlInfo &) {
    return 0;
  }
};

class ModelDeployerMock : public ModelDeployer {
 public:
  Status DeployModel(const FlowModelPtr &flow_model,
                     const vector<uint32_t> &input_queue_ids,
                     const vector<uint32_t> &output_queue_ids,
                     DeployResult &deploy_result) override {
    if (flow_model->GetRootGraph()->GetName().find("init_var_graph") != std::string::npos) {
      deploy_result.input_queue_attrs = {{1, 0, 0}};
    }
    deploy_result.deploy_with_flow = true;
    return SUCCESS;
  }

  Status Undeploy(uint32_t model_id) override {
    return SUCCESS;
  }

  Status GetDeviceMeshIndex(const int32_t device_id, std::vector<int32_t> &node_mesh_index) override {
    node_mesh_index = {0, 0, device_id};
    return SUCCESS;
  }
  Status GetValidLogicDeviceId(std::string &device_id) override {
    return SUCCESS;
  }
};

class ExecutionRuntimeMock : public ExecutionRuntime {
 public:
  Status Initialize(const map<std::string, std::string> &options) override {
    return 0;
  }
  Status Finalize() override {
    return 0;
  }
  ModelDeployer &GetModelDeployer() override {
    return model_deployer_;
  }
  ExchangeService &GetExchangeService() override {
    return exchange_service_;
  }
 public:
  ExchangeServiceMock exchange_service_;
  ModelDeployerMock model_deployer_;
};

static std::string TensorDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}],
      [{"engine_type": "NPU", "index": [0, 0, 1]}],
      [{"engine_type": "NPU", "index": [0, 0, 2]}],
      [{"engine_type": "NPU", "index": [0, 0, 3]}]
    ],
    "axis_slices": [
      [[0, 2], [2, 4]],
      [[0, 4], [4, 8]]
    ]
  }
}
)";
  return tensor_deployment_attr;
}

static std::string TensorDeploymentAttrNoSlice() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}]
    ],
    "axis_slices": [
      [[0, 8]],
      [[0, 4]]
    ]
  }
}
)";
  return tensor_deployment_attr;
}

static std::string TensorDeploymentAttrNoSliceOn2Dev() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}, {"engine_type": "NPU", "index": [0, 0, 1]}]
    ],
    "axis_slices": [
      [[0, 8]],
      [[0, 4]]
    ]
  }
}
)";
  return tensor_deployment_attr;
}

static std::string SrcNodeDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1]},
    {"engine_type": "NPU", "index": [0, 0, 2]},
    {"engine_type": "NPU", "index": [0, 0, 3]}
  ]
}
        )";
  return tensor_deployment_attr;
}

static std::string SrcNodeDeploymentAttrForHostCpu() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 2]},
    {"engine_type": "HOST_CPU", "index": [0, 0, 3]}
  ]
}
        )";
  return tensor_deployment_attr;
}

static std::string SrcNodeDeploymentAttrFor1HostCpu() {
  const std::string &node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
  ]
}
        )";
  return node_deployment_attr;
}

static std::string DstNodeDeploymentAttrFor1HostCpu() {
  const std::string &node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
  ]
}
        )";
  return node_deployment_attr;
}

static std::string SrcNodeDeploymentAttrFor1NPU() {
  const std::string &node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]}
  ]
}
        )";
  return node_deployment_attr;
}

static std::string SrcNodeDeploymentAttrFor2NPU() {
  const std::string &node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]},
    {"engine_type": "NPU", "index": [0, 0, 1]}
  ]
}
        )";
  return node_deployment_attr;
}

static std::string ReshardToHostCpuAttr() {
  return R"(
[
  [
    {
      "device_list": [],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "HcomAllReduce",
            "reduction": "sum",
            "comm_groups": [
              [
                {"engine_type": "NPU", "index": [0, 0, 0]},
                {"engine_type": "NPU", "index": [0, 0, 1]},
                {"engine_type": "NPU", "index": [0, 0, 2]},
                {"engine_type": "NPU", "index": [0, 0, 3]}
              ]
            ],
            "parallel_group": "-1"
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "parallel_group": "-1",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 2]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 3]}
              }

            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "square", "input_index": 0}
      ]
    }
  ]
]
    )";}

  static std::string ReshardResFor4SliceByAxesAndAllGather() {
    return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SliceByAxis",
            "axis_to_slice_deployments": [
              [0, [
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,0]
                  }],
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,1]
                  }],
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,2]
                  }],
                  [{
                      "engine_type":"NPU",
                      "index":[0,0,3]
                  }]
              ]]
            ]
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "HcomAllGather",
              "parallel_group": "-1",
              "output_allocator": "BufferPool",
              "comm_groups": [
                [
                  {"engine_type": "NPU", "index": [0, 0, 0]},
                  {"engine_type": "NPU", "index": [0, 0, 1]},
                  {"engine_type": "NPU", "index": [0, 0, 2]},
                  {"engine_type": "NPU", "index": [0, 0, 3]}
                ]
              ],
              "axis": 1
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "Square", "input_index": 0}
      ]
    }
  ]
]
)";}

static std::string ReshardByMultiOps() {
  std::vector<DeviceIndex> device_list;
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  ReshardAttr reshard_attr;
  OutputReshardRes reshard_res;
  reshard_res.device_indices = device_list;
  reshard_res.peer_inputs.emplace_back(PeerInput{0, "Node_Output", 0});
  {
    CommStep comm_step_all_reduce;
    comm_step_all_reduce.id = 0;
    comm_step_all_reduce.comm_task.all_reduce_reshard_task = MakeShared<AllReduceReshardTask>();
    comm_step_all_reduce.comm_task.all_reduce_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step_all_reduce.comm_task.all_reduce_reshard_task->reduction = "sum";
    comm_step_all_reduce.comm_task.all_reduce_reshard_task->parallel_group = "-1";;
    comm_step_all_reduce.comm_task.task_type = HCOMALLREDUCE;
    reshard_res.comm_steps.emplace_back(comm_step_all_reduce);
  }

  {
    CommStep comm_step_all_gather;
    comm_step_all_gather.id = 1;
    comm_step_all_gather.comm_task.all_gather_reshard_task = MakeShared<AllGatherReshardTask>();
    comm_step_all_gather.comm_task.all_gather_reshard_task->axis = 1;
    comm_step_all_gather.comm_task.all_gather_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step_all_gather.comm_task.all_gather_reshard_task->parallel_group = "-1";
    comm_step_all_gather.comm_task.task_type = HCOMALLGATHER;
    reshard_res.comm_steps.emplace_back(comm_step_all_gather);
  }

  {
    CommStep comm_step_reduce_mean;
    comm_step_reduce_mean.id = 2;
    comm_step_reduce_mean.comm_task.all_reduce_mean_reshard_task = MakeShared<AllReduceMeanReshardTask>();
    comm_step_reduce_mean.comm_task.all_reduce_mean_reshard_task->axis = 1;
    comm_step_reduce_mean.comm_task.all_reduce_mean_reshard_task->value = 2;
    comm_step_reduce_mean.comm_task.all_reduce_mean_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step_reduce_mean.comm_task.all_reduce_mean_reshard_task->parallel_group = "-1";
    comm_step_reduce_mean.comm_task.task_type = kCommTaskTypeHcomAllReduceMean;
    reshard_res.comm_steps.emplace_back(comm_step_reduce_mean);
  }

  {
    CommStep comm_step_slice;
    comm_step_slice.id = 3;
    comm_step_slice.comm_task.slice_by_axis_reshard_task = MakeShared<SliceByAxisReshardTask>();
    std::vector<std::vector<DeviceIndex>> devices;
    devices.emplace_back(std::vector<DeviceIndex>{device_list[0], device_list[1]});
    devices.emplace_back(std::vector<DeviceIndex>{device_list[2], device_list[3]});
    comm_step_slice.comm_task.slice_by_axis_reshard_task->axis_to_slice_deployments[0] = devices;
    comm_step_slice.comm_task.task_type = kCommTaskTypeSliceByAxis;
    reshard_res.comm_steps.emplace_back(comm_step_slice);
  }

  {
    CommStep comm_step_split;
    comm_step_split.id = 4;
    comm_step_split.comm_task.split_reshard_task = MakeShared<SplitReshardTask>();
    comm_step_split.comm_task.split_reshard_task->split_dim = 0;
    comm_step_split.comm_task.split_reshard_task->num_split = 2;
    comm_step_split.comm_task.task_type = kCommTaskTypeSplit;
    reshard_res.comm_steps.emplace_back(comm_step_split);
  }

  {
    CommStep comm_step_transpose;
    comm_step_transpose.id = 5;
    comm_step_transpose.comm_task.transpose_reshard_task = MakeShared<TransposeReshardTask>();
    comm_step_transpose.comm_task.transpose_reshard_task->perm = {1, 0};
    comm_step_transpose.comm_task.task_type = kCommTaskTypeTranspose;
    reshard_res.comm_steps.emplace_back(comm_step_transpose);
  }

  {
    CommStep comm_step;
    comm_step.id = 6;
    comm_step.comm_task.modify_value_reshard_task = MakeShared<ModifyValueReshardTask>();
    comm_step.comm_task.modify_value_reshard_task->op_type = MUL;
    comm_step.comm_task.modify_value_reshard_task->value = {1, 1};
    comm_step.comm_task.task_type = kCommTaskTypeModifyValue;
    reshard_res.comm_steps.emplace_back(comm_step);
  }

  {
    CommStep comm_step;
    comm_step.id = 7;
    comm_step.comm_task.broadcast_reshard_task = MakeShared<BroadcastReshardTask>();
    comm_step.comm_task.broadcast_reshard_task->root_device_indices = {device_list[0]};
    comm_step.comm_task.broadcast_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step.comm_task.task_type = kCommTaskTypeHcomBroadcast;
    reshard_res.comm_steps.emplace_back(comm_step);
  }

  {
    CommStep comm_step;
    comm_step.id = 8;
    comm_step.comm_task.all_to_all_reshard_task = MakeShared<AllToAllReshardTask>();
    comm_step.comm_task.all_to_all_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step.comm_task.task_type = kCommTaskTypeHcomAllToAll;
    reshard_res.comm_steps.emplace_back(comm_step);
  }

  {
    CommStep comm_step;
    comm_step.id = 9;
    comm_step.comm_task.cast_reshard_task = MakeShared<CastReshardTask>();
    comm_step.comm_task.cast_reshard_task->dst_type = DT_FLOAT16;
    comm_step.comm_task.task_type = kCommTaskTypeCast;
    reshard_res.comm_steps.emplace_back(comm_step);
  }

  reshard_attr.reshard_infos.emplace_back(std::vector<OutputReshardRes>{reshard_res});
  return TensorParallelAttrs::ToJson(reshard_attr);
}

static std::string ReshardByAllGatherAndAllToAll() {
  std::vector<DeviceIndex> device_list;
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
  device_list.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
  ReshardAttr reshard_attr;
  OutputReshardRes reshard_res;
  reshard_res.device_indices = device_list;
  reshard_res.peer_inputs.emplace_back(PeerInput{0, "Node_Output", 0});

  {
    CommStep comm_step_all_gather;
    comm_step_all_gather.id = 0;
    comm_step_all_gather.comm_task.all_gather_reshard_task = MakeShared<AllGatherReshardTask>();
    comm_step_all_gather.comm_task.all_gather_reshard_task->axis = 0;
    comm_step_all_gather.comm_task.all_gather_reshard_task->output_allocator = "BufferPoolAllocator";
    comm_step_all_gather.comm_task.all_gather_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step_all_gather.comm_task.task_type = HCOMALLGATHER;
    reshard_res.comm_steps.emplace_back(comm_step_all_gather);
  }

  {
    CommStep comm_step;
    comm_step.id = 1;
    comm_step.comm_task.all_to_all_reshard_task = MakeShared<AllToAllReshardTask>();
    comm_step.comm_task.all_to_all_reshard_task->comm_groups.emplace_back(CommGroup{device_list});
    comm_step.comm_task.task_type = kCommTaskTypeHcomAllToAll;
    reshard_res.comm_steps.emplace_back(comm_step);
  }

  reshard_attr.reshard_infos.emplace_back(std::vector<OutputReshardRes>{reshard_res});
  return TensorParallelAttrs::ToJson(reshard_attr);
}

Status GenDeployPlan(const std::map<std::string, std::string> &options,
                     GraphParallelOption &,
                     ComputeGraphPtr &compute_graph) {
  if (mock_gen_deploy_plan != nullptr) {
    return mock_gen_deploy_plan(options, compute_graph);
  }
  return SUCCESS;
}

Status GraphSlicingFunc(ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

Status EngineParallelSlicing(const ComputeGraphPtr &, const EngineParallelOption &) {
  return SUCCESS;
}

std::map<DeviceIndex, std::vector<int32_t>> DeviceIndexToLogicDeviceMap() {
  std::map<DeviceIndex, std::vector<int32_t>> result;
  for (int32_t j = 0; j < 4; ++j) {
    result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j};
    result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j};
  }
  return result;
}

Status InferDeployAttr(ComputeGraphPtr &compute_graph) {
  auto var_node = compute_graph->FindNode("var_1");
  GE_CHECK_NOTNULL(var_node);

  std::string tensor_deployment_json;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetStr(var_node->GetOpDesc()->MutableOutputDesc(0U),
                                           ATTR_NAME_TENSOR_DEPLOYMENT,
                                           tensor_deployment_json), FAILED, "Failed to get tensor deployment");
  std::string node_deployment_json;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetStr(var_node->GetOpDesc(),
                                           ATTR_NAME_NODE_DEPLOYMENT,
                                           node_deployment_json), FAILED, "Failed to get tensor deployment");

  for (const auto &node : compute_graph->GetDirectNode()) {
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_json);
    for (const auto &tensor_desc : node->GetOpDesc()->GetAllInputsDescPtr()) {
      AttrUtils::SetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    }
    for (const auto &tensor_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
      AttrUtils::SetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    }
  }

  compute_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  return SUCCESS;
}

void SetDefaultGraphDeployment(const ComputeGraphPtr &compute_graph) {
  const auto &node_deployment_json = SrcNodeDeploymentAttr();
  const auto &tensor_deployment_json = TensorDeploymentAttr();
  for (const auto &node : compute_graph->GetDirectNode()) {
    AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, node_deployment_json);
    for (const auto &tensor_desc : node->GetOpDesc()->GetAllInputsDescPtr()) {
      AttrUtils::SetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    }
    for (const auto &tensor_desc : node->GetOpDesc()->GetAllOutputsDescPtr()) {
      AttrUtils::SetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json);
    }
  }
  compute_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
}

Status GraphParallelOptimize(const std::map<std::string, std::string> &options,
                             const GraphParallelOption &graph_parallel_option,
                             ComputeGraphPtr &compute_graph) {
  if (options.count("init") > 0U) {
    return InferDeployAttr(compute_graph);
  }
  if (compute_graph->GetName() == "init_var_graph") {
    return SUSPEND;
  }

  if ((compute_graph->GetName() == "train_graph") ||
      (compute_graph->GetName() == "first_graph") ||
      ((compute_graph->GetName() == "second_graph"))) {
    SetDefaultGraphDeployment(compute_graph);
  }

  std::map<DeviceIndex, std::vector<int32_t>> result;
  for (int32_t j = 0; j < 4; ++j) {
    result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j};
    result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, 0, j}}] = {0, 0, j};
  }
  compute_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, result);
  return SUCCESS;
}

Status MdeGraphParallelOptimize(const std::map<std::string, std::string> &options,
                                GraphParallelOption &graph_parallel_option,
                                ComputeGraphPtr &compute_graph) {
  return GraphParallelOptimize(options, graph_parallel_option, compute_graph);
}

Status GenCustomDeployPlan(const std::map<std::string, std::string> &options,
                           const GraphParallelOption &graph_parallel_option,
                           ComputeGraphPtr &compute_graph) {
  if (mock_gen_deploy_plan != nullptr) {
    return mock_gen_deploy_plan(options, compute_graph);
  }
  // for load and eval mode
  if (compute_graph->GetName() == "eval_graph") {
    (void)AttrUtils::SetBool(compute_graph, kHasEvalStrategy, true);
    return SUCCESS;
  }
  const Status ret = GraphParallelOptimize(options, graph_parallel_option, compute_graph);
  if ((ret == SUSPEND) || (ret == NOT_CHANGED)) {
    if (ret == SUSPEND) {
      if (tp::TensorParallelUtils::IsVarsNodeDeployCompleted(compute_graph)) {
        GE_CHK_STATUS_RET(InferDeployAttr(compute_graph), "Failed to infer graph deployment");
        ComputeGraphPtr sharded_graph;
        GE_CHK_STATUS_RET(GraphDeploymentOptimizerImpl::PartitionByGraphDeployment(compute_graph, sharded_graph));
        compute_graph = std::move(sharded_graph);
      }
    }
    return ret;
  }
  GE_CHK_STATUS_RET(ret, "");
  ComputeGraphPtr sharded_graph;
  GE_CHK_STATUS_RET(GraphDeploymentOptimizerImpl::PartitionByGraphDeployment(compute_graph, sharded_graph));
  compute_graph = std::move(sharded_graph);
  return SUCCESS;
}

void *mock_handle = (void *) 0x12345678;
class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "MdeParallelOptimize") {
      return (void *) &MdeGraphParallelOptimize;
    }
    if (std::string(func_name) == "SuspendGraphSlicing") {
      return (void *) &InferDeployAttr;
    }
    if (std::string(func_name) == "GenDeployPlan") {
      return (void *) &GenDeployPlan;
    }
    if (std::string(func_name) == "GraphSlicingImplement") {
      return (void  *) &GraphSlicingFunc;
    }
    if (std::string(func_name) == "GenCustomDeployPlan") {
      return (void *) &GenCustomDeployPlan;
    }
    if (std::string(func_name) == "GenCustomPipelineDeployPlan") {
      return (void *) &GenCustomDeployPlan;
    }
    if (std::string(func_name) == "EngineParallelSlicing") {
      return (void *) &EngineParallelSlicing;
    }
    return dlsym(handle, func_name);
  }

  int32_t DlClose(void *handle) override {
    if (handle == mock_handle) {
      return 0;
    }
    return dlclose(handle);
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name).find("libauto_deploy.so") != std::string::npos ||
        std::string(file_name).find("libmdat.so") != std::string::npos) {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }
};

class MockMmpaErr : public MockMmpa {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return nullptr;
  }
};
}  // namespace
Shape ge::ParallelPartitionTest::slice_by_axes_infer_output_shape_{};

TEST_F(ParallelPartitionTest, TensorParallel_FileConstant_Skip_Slice) {
  ge::ProcessNodeEngineRegisterar cpu_engine_register __attribute__((unused)) (
      PNE_ID_CPU, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); });
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  DEF_GRAPH(g1) {
    auto file_constant = OP_CFG(CONSTANT)
                              .Attr(ATTR_NAME_INDEX, 0)
                              .TensorDesc(FORMAT_NCHW, DT_UINT8, {1, 8, 8, 8});
    auto square = OP_CFG(SQUARE);
    CHAIN(NODE("const1", file_constant)->EDGE(0, 0)->NODE("square", square)->NODE("Node_Output", NETOUTPUT));
  };

  auto compute_graph = ToComputeGraph(g1);

  ge::GeTensorPtr tensor = std::make_shared<GeTensor>();
  std::vector<uint8_t> value(8 * 8 * 8);
  std::vector<int64_t> shape{1, 8, 8, 8};
  tensor->MutableTensorDesc().SetShape(GeShape(shape));
  tensor->SetData(value);
  tensor->MutableTensorDesc().SetDataType(DT_UINT8);
  auto const_node = compute_graph->FindNode("const1");
  ConstantUtils::SetWeight(const_node->GetOpDesc(), 0, tensor);
  (void)AttrUtils::SetStr(const_node->GetOpDesc(), ATTR_NAME_WEIGHT_SHA256, "1234567");
  EXPECT_EQ(FileConstantUtils::ConvertConstToFileConst(compute_graph), SUCCESS);

  auto fileconstant_node = compute_graph->FindFirstNodeMatchType(FILECONSTANT);
  ASSERT_NE(fileconstant_node, nullptr);
  fileconstant_node->GetOpDescBarePtr()->AddInferFunc([](Operator &op) {return GRAPH_SUCCESS;});
  ASSERT_TRUE(AttrUtils::SetStr(fileconstant_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  const std::string &tensor_deployment_attr =
      R"(
      {
        "shard_deployment": {
          "device_indices_each_slice": [
            [{"engine_type": "NPU", "index": [0, 0, 0]}],
            [{"engine_type": "NPU", "index": [0, 0, 1]}],
            [{"engine_type": "NPU", "index": [0, 0, 2]}],
            [{"engine_type": "NPU", "index": [0, 0, 3]}]
          ],
          "axis_slices": [
            [[0, 1]],
            [[0, 2], [2, 4], [4, 6], [6, 8]],
            [[0, 8]],
            [[0, 8]]
          ]
        }
      }
  )";
  ASSERT_TRUE(AttrUtils::SetStr(fileconstant_node->GetOpDesc()->MutableOutputDesc(0),
                                ATTR_NAME_TENSOR_DEPLOYMENT,
                                tensor_deployment_attr));
  ASSERT_TRUE(AttrUtils::SetStr(fileconstant_node->GetOpDesc(),
                                ATTR_NAME_TP_RESHARD_ATTR,
                                ReshardToHostCpuAttr()));

  auto square_node = compute_graph->FindNode("square");
  ASSERT_TRUE(AttrUtils::SetStr(square_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttrForHostCpu()));

  auto netoutput_node = compute_graph->FindNode("Node_Output");
  ASSERT_TRUE(AttrUtils::SetStr(netoutput_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttrForHostCpu()));

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_FileConstant_SliceWithMultiThread) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ge::ProcessNodeEngineRegisterar cpu_engine_register __attribute__((unused)) (
      PNE_ID_CPU, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); });
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  DEF_GRAPH(g1) {
    auto file_constant = OP_CFG(CONSTANT).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_NCHW, DT_UINT8, {2, 8, 2, 2});
    auto square = OP_CFG(SQUARE);
    CHAIN(NODE("const1", file_constant)->EDGE(0, 0)->NODE("square", square)->NODE("Node_Output", NETOUTPUT));
  };

  auto compute_graph = ToComputeGraph(g1);

  ge::GeTensorPtr tensor = std::make_shared<GeTensor>();
  std::vector<uint8_t> value(2 * 8 * 2 * 2);
  std::vector<int64_t> shape{2, 8, 2, 2};
  tensor->MutableTensorDesc().SetShape(GeShape(shape));
  tensor->SetData(value);
  tensor->MutableTensorDesc().SetDataType(DT_UINT8);
  auto const_node = compute_graph->FindNode("const1");
  ConstantUtils::SetWeight(const_node->GetOpDesc(), 0, tensor);
  (void)AttrUtils::SetStr(const_node->GetOpDesc(), ATTR_NAME_WEIGHT_SHA256, "1234567");
  EXPECT_EQ(FileConstantUtils::ConvertConstToFileConst(compute_graph), SUCCESS);

  auto fileconstant_node = compute_graph->FindFirstNodeMatchType(FILECONSTANT);
  ASSERT_NE(fileconstant_node, nullptr);
  fileconstant_node->GetOpDescBarePtr()->AddInferFunc([](Operator &op) {return GRAPH_SUCCESS;});
  ASSERT_TRUE(AttrUtils::SetStr(fileconstant_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  const std::string &tensor_deployment_attr =
      R"(
      {
        "shard_deployment": {
          "device_indices_each_slice": [
            [{"engine_type": "NPU", "index": [0, 0, 0]}],
            [{"engine_type": "NPU", "index": [0, 0, 1]}],
            [{"engine_type": "NPU", "index": [0, 0, 2]}],
            [{"engine_type": "NPU", "index": [0, 0, 3]}]
          ],
          "axis_slices": [
            [[0, 2]],
            [[0, 2], [2, 4], [4, 6], [6, 8]],
            [[0, 2]],
            [[0, 2]]
          ]
        }
      }
  )";
  ASSERT_TRUE(AttrUtils::SetStr(fileconstant_node->GetOpDesc()->MutableOutputDesc(0),
                                ATTR_NAME_TENSOR_DEPLOYMENT,
                                tensor_deployment_attr));
  ASSERT_TRUE(AttrUtils::SetStr(fileconstant_node->GetOpDesc(),
                                ATTR_NAME_TP_RESHARD_ATTR,
                                ReshardToHostCpuAttr()));

  auto square_node = compute_graph->FindNode("square");
  ASSERT_TRUE(AttrUtils::SetStr(square_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttrForHostCpu()));

  auto netoutput_node = compute_graph->FindNode("Node_Output");
  ASSERT_TRUE(AttrUtils::SetStr(netoutput_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttrForHostCpu()));

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_SendRecv) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ge::ProcessNodeEngineRegisterar cpu_engine_register __attribute__((unused)) (
      PNE_ID_CPU, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); });
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  DEF_GRAPH(g1) {
    auto variable = OP_CFG(VARIABLE);
    auto square = OP_CFG(SQUARE);
    CHAIN(NODE("variable", variable)->EDGE(0, 0)->NODE("square", square)->NODE("Node_Output", NETOUTPUT));
  };

  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  auto variable_node = compute_graph->FindNode("variable");
  auto square_node = compute_graph->FindNode("square");
  auto netoutput_node = compute_graph->FindNode("Node_Output");
  ASSERT_TRUE(AttrUtils::SetStr(variable_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(variable_node->GetOpDesc()->MutableOutputDesc(0),
                                ATTR_NAME_TENSOR_DEPLOYMENT,
                                TensorDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(variable_node->GetOpDesc(),
                                ATTR_NAME_TP_RESHARD_ATTR,
                                ReshardToHostCpuAttr()));

  ASSERT_TRUE(AttrUtils::SetStr(square_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttrForHostCpu()));

  ASSERT_TRUE(AttrUtils::SetStr(netoutput_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttrForHostCpu()));

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

static std::string NpuNodeDeploymentAttr() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "NPU", "index": [0, 0, 0]}
  ]
}
        )";
  return tensor_deployment_attr;
}

static std::string ReshardResForNpuSquareSendRecv1_0() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "host_cpu_sqrt_node0", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResForNpuSquareSendRecv1_1() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "host_cpu_sqrt_node1", "input_index": 0}
      ]
    }
  ]
]
)";
}
static std::string CpuNodeDeploymentAttr() {
  const std::string &cpu_square_node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
  ]
}
        )";
  return cpu_square_node_deployment_attr;
}
static std::string ReshardResForCpuAbsSendRecv1_0() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_abs_node0", "input_index": 0}
      ]
    }
  ]
]
)";
}
static std::string ReshardResForCpuAbsSendRecv1_1() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_abs_node1", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResForNpuVariableSendRecv() {
  return R"(
[
  [
    {
      "output_index": 0,
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "cpu_square", "input_index": 0}
      ]
    }
  ]
]
)";
}
static std::string ReshardToNPUAbsAttr() {
  return R"(
[
  [
    {
      "device_list": [],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "npu_abs", "input_index": 0}
      ]
    }
  ]
]
    )";
}
static ComputeGraphPtr CreateOffloadGraph() {
  DEF_GRAPH(g1) {
    auto npu_variable = OP_CFG(VARIABLE).Build("variable");
    auto cpu_square = OP_CFG(SQUARE).Build("cpu_square");
    auto npu_abs = OP_CFG(ABSVAL).InCnt(0).OutCnt(0).Build("npu_abs");
    CHAIN(NODE(npu_variable)->EDGE(0, 0)->NODE(cpu_square)->NODE(npu_abs)->NODE("Node_Output", NETOUTPUT));
  };

  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  auto npu_variable_node = compute_graph->FindNode("variable");
  auto cpu_square_node = compute_graph->FindNode("cpu_square");
  auto npu_abs = compute_graph->FindNode("npu_abs");
  auto netoutput_node = compute_graph->FindNode("Node_Output");
  GE_ASSERT_TRUE(AttrUtils::SetStr(npu_variable_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr()));
  GE_ASSERT_TRUE(
      AttrUtils::SetStr(npu_variable_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForNpuVariableSendRecv()));
  GE_ASSERT_TRUE(AttrUtils::SetStr(cpu_square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr()));

  GE_ASSERT_TRUE(AttrUtils::SetStr(cpu_square_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardToNPUAbsAttr()));

  GE_ASSERT_TRUE(AttrUtils::SetStr(npu_abs->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr()));

  GE_ASSERT_TRUE(AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr()));
  return compute_graph;
}

TEST_F(ParallelPartitionTest, BuildModel_CreateP2pNodes_OffloadOptimizerNetwork) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ge::ProcessNodeEngineRegisterar cpu_engine_register __attribute__((unused)) (
      PNE_ID_CPU, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); });
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  auto compute_graph = CreateOffloadGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, BuildModel_CreateP2pNodes_OffloadMutiOptimizerNetwork) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ge::ProcessNodeEngineRegisterar cpu_engine_register __attribute__((unused)) (
      PNE_ID_CPU, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); });
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  DEF_GRAPH(root_graph_name) {
    auto npu_data_opdesc = OP_CFG(DATA)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("npu_data");
    auto npu_sqrt_opdesc0 = OP_CFG(SQRT)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("npu_square_node0");
    auto npu_sqrt_opdesc1 = OP_CFG(SQRT)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("npu_square_node1");
    auto npu_abs_opdesc0 = OP_CFG(ABSVAL)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("npu_abs_node0");
    auto npu_abs_opdesc1 = OP_CFG(ABSVAL)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("npu_abs_node1");
    auto npu_add_opdesc = OP_CFG(ADD)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(2)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("npu_add_node");

    auto host_cpu_sqrt_opdesc0 = OP_CFG(SQRT)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("host_cpu_sqrt_node0");
    auto host_cpu_sqrt_opdesc1 = OP_CFG(SQRT)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("host_cpu_sqrt_node1");
    auto host_cpu_add_opdesc = OP_CFG(ADD)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(2)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("host_cpu_add_node");
    auto host_cpu_abs_opdesc0 = OP_CFG(ABSVAL)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("host_cpu_abs_node0");
    auto host_cpu_abs_opdesc1 = OP_CFG(ABSVAL)
        .Attr(ATTR_NAME_INDEX, 0)
        .InCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .OutCnt(1)
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, {128, 3, 224, 224})
        .Build("host_cpu_abs_node1");
    auto root_net_output_opdesc = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("root_net_output_node");
    CHAIN(NODE(npu_data_opdesc)->NODE(npu_sqrt_opdesc0)->NODE(host_cpu_sqrt_opdesc0));
    CHAIN(NODE(npu_data_opdesc)->NODE(npu_sqrt_opdesc1)->NODE(host_cpu_sqrt_opdesc1));

    CHAIN(NODE(host_cpu_sqrt_opdesc0)->EDGE(0, 0)->NODE(host_cpu_add_opdesc)->EDGE(0, 0)->NODE(host_cpu_abs_opdesc0));
    CHAIN(NODE(host_cpu_sqrt_opdesc1)->EDGE(0, 1)->NODE(host_cpu_add_opdesc)->EDGE(0, 0)->NODE(host_cpu_abs_opdesc1));

    CHAIN(NODE(host_cpu_abs_opdesc0)->NODE(npu_abs_opdesc0)->EDGE(0, 0)->NODE(npu_add_opdesc));
    CHAIN(NODE(host_cpu_abs_opdesc1)->NODE(npu_abs_opdesc1)->EDGE(0, 1)->NODE(npu_add_opdesc));

    CHAIN(NODE(npu_add_opdesc)->NODE(root_net_output_opdesc));
  };

  auto compute_root_graph = ToComputeGraph(root_graph_name);
  compute_root_graph->TopologicalSorting();
  auto host_cpu_sqrt_node0 = compute_root_graph->FindNode("host_cpu_sqrt_node0");
  auto host_cpu_sqrt_node1 = compute_root_graph->FindNode("host_cpu_sqrt_node1");
  auto host_cpu_add_node = compute_root_graph->FindNode("host_cpu_add_node");
  host_cpu_add_node->GetOpDescBarePtr()->AddInferFunc([](Operator &op) {return GRAPH_SUCCESS;});
  auto host_cpu_abs_node0 = compute_root_graph->FindNode("host_cpu_abs_node0");
  auto host_cpu_abs_node1 = compute_root_graph->FindNode("host_cpu_abs_node1");

  auto npu_data = compute_root_graph->FindNode("npu_data");
  auto npu_square_node0 = compute_root_graph->FindNode("npu_square_node0");
  auto npu_square_node1 = compute_root_graph->FindNode("npu_square_node1");
  auto npu_abs_node0 = compute_root_graph->FindNode("npu_abs_node0");
  auto npu_abs_node1 = compute_root_graph->FindNode("npu_abs_node1");
  auto npu_add_node = compute_root_graph->FindNode("npu_add_node");
  npu_add_node->GetOpDescBarePtr()->AddInferFunc([](Operator &op) {return GRAPH_SUCCESS;});
  auto root_net_output_node = compute_root_graph->FindNode("root_net_output_node");

  // (1) 部署在NPU节点，
  AttrUtils::SetStr(npu_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(npu_abs_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(npu_abs_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(npu_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  AttrUtils::SetStr(root_net_output_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());

  // NPU sqrt0节点
  AttrUtils::SetStr(npu_square_node0->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForNpuSquareSendRecv1_0());
//  AttrUtils::SetStr(npu_square_node0->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, NpuDataTensorDeploymentAttr1());
  AttrUtils::SetStr(npu_square_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());
  // NPU sqrt1节点
  AttrUtils::SetStr(npu_square_node1->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForNpuSquareSendRecv1_1());
//  AttrUtils::SetStr(npu_square_node1->GetOpDesc(), ATTR_NAME_TENSOR_DEPLOYMENT, NpuDataTensorDeploymentAttr1());
  AttrUtils::SetStr(npu_square_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, NpuNodeDeploymentAttr());

  // HOST_CPU sqrt0节点
  AttrUtils::SetStr(host_cpu_sqrt_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());
  // HOST_CPU sqrt1节点
  AttrUtils::SetStr(host_cpu_sqrt_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());
  // HOST_CPU add 节点
  AttrUtils::SetStr(host_cpu_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());

  //  HOST_CPU abs0 节点
  AttrUtils::SetStr(host_cpu_abs_node0->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForCpuAbsSendRecv1_0());
  AttrUtils::SetStr(host_cpu_abs_node0->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());

  //  HOST_CPU abs1 节点
  AttrUtils::SetStr(host_cpu_abs_node1->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForCpuAbsSendRecv1_1());
  AttrUtils::SetStr(host_cpu_abs_node1->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, CpuNodeDeploymentAttr());

  // (5) 设置 <deviceIndex, Logic_device_id>的映射关系
  compute_root_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_root_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_ReplicateDataAndNetOutput) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  DEF_GRAPH(g1) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {4, 8}).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG);
    CHAIN(NODE("data", data)->EDGE(0, 0)->NODE("neg", neg)->NODE("Node_Output", NETOUTPUT));
  };

  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  auto data_node = compute_graph->FindNode("data");
  auto neg_node = compute_graph->FindNode("neg");
  auto netoutput_node = compute_graph->FindNode("Node_Output");
  ASSERT_TRUE(AttrUtils::SetStr(data_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(data_node->GetOpDesc()->MutableOutputDesc(0),
                                ATTR_NAME_TENSOR_DEPLOYMENT,
                                TensorDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(neg_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(neg_node->GetOpDesc(),
                                ATTR_NAME_TP_RESHARD_ATTR,
                                ReshardByMultiOps()));
  ASSERT_TRUE(AttrUtils::SetStr(netoutput_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_ReshardBool) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  DEF_GRAPH(g1) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_BOOL, {4, 8}).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG);
    CHAIN(NODE("data", data)->EDGE(0, 0)->NODE("neg", neg)->NODE("Node_Output", NETOUTPUT));
  };

  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  auto data_node = compute_graph->FindNode("data");
  auto neg_node = compute_graph->FindNode("neg");
  auto netoutput_node = compute_graph->FindNode("Node_Output");
  ASSERT_TRUE(AttrUtils::SetStr(data_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(data_node->GetOpDesc()->MutableOutputDesc(0),
                                ATTR_NAME_TENSOR_DEPLOYMENT,
                                TensorDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(neg_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  ASSERT_TRUE(AttrUtils::SetStr(neg_node->GetOpDesc(),
                                ATTR_NAME_TP_RESHARD_ATTR,
                                ReshardByAllGatherAndAllToAll()));
  ASSERT_TRUE(AttrUtils::SetStr(netoutput_node->GetOpDesc(),
                                ATTR_NAME_NODE_DEPLOYMENT,
                                SrcNodeDeploymentAttr()));
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_SuspendVarInit) {
  auto session_0_var_manager = VarManager::Instance(0);
  session_0_var_manager->Init(0,0,0,0);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace("ge.variableMemoryMaxSize", "5368709120");
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  auto var_init_graph = GraphUtilsEx::CreateGraphFromComputeGraph(VarInitGraph());
  session.AddGraph(1, var_init_graph);

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    return SUSPEND;
  };

  auto het_var_manager = HeterogeneousVarManager::GetInstance(session.GetSessionId());
  ASSERT_NE(het_var_manager, nullptr);
  ASSERT_TRUE(het_var_manager->GetInitGraphNodes().empty());

  std::vector<Tensor> inputs(2);
  std::vector<Tensor> outputs;

  // Var init graph, SUSPEND, will not Load and Run
  auto ret = session.RunGraph(1, inputs, outputs);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_FALSE(het_var_manager->GetInitGraphNodes().empty());

  auto train_graph = GraphUtilsEx::CreateGraphFromComputeGraph(TrainGraph());
  session.AddGraph(2, train_graph);

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    SetDefaultGraphDeployment(compute_graph);
    return SUCCESS;
  };

  std::vector<Tensor> empty_inputs;
  ret = session.RunGraph(2, empty_inputs, outputs);
  ASSERT_EQ(ret, SUCCESS);  // todo support load multiple model

  session.RemoveGraph(1);
  session.RemoveGraph(2);
  ExecutionRuntime::SetExecutionRuntime(nullptr);
  session_0_var_manager->Destory();
  VarManagerPool::Instance().RemoveVarManager(0);
}

TEST_F(ParallelPartitionTest, TensorParallel_SuspendVarInit_RunGraphAsync) {
  auto session_0_var_manager = VarManager::Instance(0);
  session_0_var_manager->Init(0,0,0,0);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace("ge.variableMemoryMaxSize", "5368709120");
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  auto var_init_graph = GraphUtilsEx::CreateGraphFromComputeGraph(VarInitGraph());
  session.AddGraph(1, var_init_graph);

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    return SUSPEND;
  };

  auto het_var_manager = HeterogeneousVarManager::GetInstance(session.GetSessionId());
  ASSERT_NE(het_var_manager, nullptr);
  ASSERT_TRUE(het_var_manager->GetInitGraphNodes().empty());

  std::vector<Tensor> inputs(2);
  std::vector<Tensor> outputs;

  // Var init graph, SUSPEND, will not Load and Run
  Synchronizer sync;
  Status run_ret;
  auto ret = session.RunGraphAsync(1, inputs, [&run_ret, &sync](Status result, std::vector<ge::Tensor> &) {
    run_ret = result;
    sync.OnDone();
  });
  ASSERT_EQ(ret, SUCCESS);
  sync.WaitFor(10);
  EXPECT_EQ(run_ret, SUCCESS);
  ASSERT_FALSE(het_var_manager->GetInitGraphNodes().empty());

  auto train_graph = GraphUtilsEx::CreateGraphFromComputeGraph(TrainGraph());
  session.AddGraph(2, train_graph);

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    SetDefaultGraphDeployment(compute_graph);
    return SUCCESS;
  };

  std::vector<Tensor> empty_inputs;
  ret = session.RunGraphAsync(2, empty_inputs, [&run_ret, &sync](Status result, std::vector<ge::Tensor> &) {
    run_ret = result;
    sync.OnDone();
  });
  ASSERT_EQ(ret, SUCCESS);  // todo support load multiple model
  sync.WaitFor(10);
  EXPECT_EQ(run_ret, SUCCESS);

  session.RemoveGraph(1);
  session.RemoveGraph(2);
  ExecutionRuntime::SetExecutionRuntime(nullptr);
  session_0_var_manager->Destory();
  VarManagerPool::Instance().RemoveVarManager(0);
}

void ParallelPartitionTest::EXPECT_RunManualTpTest(const string &run_flag) {
  auto session_0_var_manager = VarManager::Instance(0);
  session_0_var_manager->Init(0,0,0,0);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(RUN_FLAG.c_str(), "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  Session session(options);

  auto var_init_graph = GraphUtilsEx::CreateGraphFromComputeGraph(VarInitGraph());
  session.AddGraph(1, var_init_graph);

  auto het_var_manager = HeterogeneousVarManager::GetInstance(session.GetSessionId());
  ASSERT_NE(het_var_manager, nullptr);
  ASSERT_TRUE(het_var_manager->GetInitGraphNodes().empty());

  std::vector<Tensor> inputs(2);
  std::vector<Tensor> outputs;

  // Var init graph, SUSPEND, will not Load and Run
  auto ret = session.RunGraph(1, inputs, outputs);
  ASSERT_EQ(ret, SUCCESS);
  ASSERT_FALSE(het_var_manager->GetInitGraphNodes().empty());

  auto train_graph = GraphUtilsEx::CreateGraphFromComputeGraph(TrainGraph());
  std::map<AscendString, AscendString> graph_options;
  graph_options.emplace(OPTION_DISABLE_OPTIMIZATIONS, "RemoveSameConstPass");
  session.AddGraph(2, train_graph, graph_options);

  std::vector<Tensor> empty_inputs;
  ret = session.RunGraph(2, empty_inputs, outputs);
  ASSERT_EQ(ret, SUCCESS);  // todo support load multiple model

  session.RemoveGraph(1);
  session.RemoveGraph(2);
  ExecutionRuntime::SetExecutionRuntime(nullptr);
  session_0_var_manager->Destory();
  VarManagerPool::Instance().RemoveVarManager(0);
}

TEST_F(ParallelPartitionTest, TensorParallel_SuspendVarInit_Manual_RunFalgOff) {
  EXPECT_RunManualTpTest("0");
}

TEST_F(ParallelPartitionTest, TensorParallel_SuspendVarInit_Manual_RunFalgOn) {
  EXPECT_RunManualTpTest("1");
}

TEST_F(ParallelPartitionTest, ReshardWithControlEdge) {
  std::vector<int64_t> shape{4, 8};
  GeShape ge_shape(shape);
  GeTensorDesc tensor_desc(ge_shape);
  GeTensor tensor(tensor_desc);
  tensor.SetData(std::vector<uint8_t>(4 * 8 * 4));

  DEF_GRAPH(test_graph) {
    auto variable = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto identity = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto variable_1 = OP_CFG(VARIABLE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, shape);
    auto assign = OP_CFG(ASSIGN).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("var", variable)->EDGE(0, 0)->NODE("read_variable", identity)->NODE("Node_Output", net_output));
    CHAIN(NODE("var", variable)->EDGE(0, 0)->NODE("assign", assign)->CTRL_EDGE()->NODE("Node_Output", net_output));
    CHAIN(NODE("arg_0", variable_1)->EDGE(0, 1)->NODE("assign", assign));
    CHAIN(NODE("assign", assign)->CTRL_EDGE()->NODE("read_variable", identity));
  };

  ComputeGraphPtr root_graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(root_graph != nullptr);
  root_graph->TopologicalSorting();

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    SetDefaultGraphDeployment(compute_graph);
    const auto &variable_node =  compute_graph->FindFirstNodeMatchType(VARIABLE);
    tp::CommGroup comm_group;
    comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 0}});
    comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 1}});
    comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 2}});
    comm_group.device_indices.emplace_back(DeviceIndex{"NPU", {0, 0, 3}});
    tp::CommStep comm_step;
    comm_step.id = 1;
    comm_step.comm_task.task_type = kCommTaskTypeHcomAllReduce;
    comm_step.comm_task.all_reduce_reshard_task = MakeShared<AllReduceReshardTask>();
    comm_step.comm_task.all_reduce_reshard_task->comm_groups.emplace_back(std::move(comm_group));
    OutputReshardRes reshard_res;
    reshard_res.comm_steps.emplace_back(std::move(comm_step));
    reshard_res.peer_inputs.emplace_back(PeerInput{1, "read_variable", 0});
    ReshardAttr reshard_attr;
    reshard_attr.reshard_infos.resize(1U);
    reshard_attr.reshard_infos[0].emplace_back(std::move(reshard_res));
    AttrUtils::SetStr(variable_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, TensorParallelAttrs::ToJson(reshard_attr));

    ComputeGraphPtr new_graph;
    GE_CHK_STATUS_RET_NOLOG(GraphDeploymentOptimizer::OptimizeForAutoDeploy(compute_graph, new_graph));
    compute_graph = new_graph;
    return SUCCESS;
  };

  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  std::vector<std::string> engine_list = {"AIcoreEngine"};
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(RUN_FLAG.c_str(), "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, "[0]");
  Session session(options);

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  session.AddGraph(1, graph);
  std::vector<Tensor> inputs;
  ASSERT_EQ(session.BuildGraph(1, inputs), SUCCESS);
  mock_gen_deploy_plan = nullptr;
}

static std::string TensorDeploymentAttrForNeg() {
  const std::string &tensor_deployment_attr =
      R"(
{
  "shard_deployment": {
    "device_indices_each_slice": [
      [{"engine_type": "NPU", "index": [0, 0, 0]}],
      [{"engine_type": "NPU", "index": [0, 0, 1]}],
      [{"engine_type": "NPU", "index": [0, 0, 2]}],
      [{"engine_type": "NPU", "index": [0, 0, 3]}]
    ],
    "axis_slices": [
      [[0, 2], [2, 4], [4, 6], [6, 8]],
      [[0, 4]]
    ]
  }
}
)";
  return tensor_deployment_attr;
}

static std::string ReshardResFor4SliceAnd4SendRecvForSquare() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [0, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 1,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [2, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 2,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [4, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 3,
          "input_ids": [],
          "comm_task": {
            "task_type": "Slice",
            "axes":[1, 2],
            "offsets": [6, 0],
            "size": [2, 0]
          }
        },
        {
          "id": 4,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 2]}
              }
            ]
          }
        },
        {
          "id": 4,
          "input_ids": [[3, 0]],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 3]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 4, "node_name": "Neg", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor4SendRecvAndUniqueConcat() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 1]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 2]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              },
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 3]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "UniqueConcat",
            "unique_id": "unique_concat_0",
            "concat_dim": 0,
            "src_device_indices": [
              {"engine_type": "NPU", "index": [0, 0, 0]},
              {"engine_type": "NPU", "index": [0, 0, 1]},
              {"engine_type": "NPU", "index": [0, 0, 2]},
              {"engine_type": "NPU", "index": [0, 0, 3]}
            ],
            "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 1, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}

//     Data
//      |
//     Neg (切dim0)
//      |
//   NetOutput
TEST_F(ParallelPartitionTest, TensorParallel_MasterSlave_WithPP) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(g1) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("NetOutput", netoutput));
  };
  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  GE_DUMP(compute_graph, "origin_graph");
  auto data_node = compute_graph->FindNode("Data");
  auto neg_node = compute_graph->FindNode("Neg");
  auto netoutput_node = compute_graph->FindNode("NetOutput");

  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());
  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_pp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  // TODO currently not support pp
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

//     Data
//      |
//     Neg (切dim0)
//      |
//   NetOutput
TEST_F(ParallelPartitionTest, TensorParallel_MasterSlave) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(g1) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("NetOutput", netoutput));
  };
  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  GE_DUMP(compute_graph, "origin_graph");
  auto data_node = compute_graph->FindNode("Data");
  auto neg_node = compute_graph->FindNode("Neg");
  auto netoutput_node = compute_graph->FindNode("NetOutput");

  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());
  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

//     Data0   Const
//      |    /(控制边)
//     Neg
//      |
//    NetOutput
TEST_F(ParallelPartitionTest, TensorParallel_InputControlConstNode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(g1) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto constant = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Constant", constant)->Ctrl()->NODE("Neg", neg));
  };
  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  auto data_node = compute_graph->FindNode("Data");
  auto constant_node = compute_graph->FindNode("Constant");
  auto neg_node = compute_graph->FindNode("Neg");
  auto netoutput_node = compute_graph->FindNode("NetOutput");

  std::vector<uint8_t> float_value(4 * 8 * sizeof(DT_FLOAT));
  auto *int_value = reinterpret_cast<float32_t *>(float_value.data());
  for (int32_t i = 0; i < 32; ++i) {
    int_value[i] = i;
  }
  auto value_tensor = std::make_shared<GeTensor>();
  value_tensor->SetData(float_value);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1HostCpu());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrFor1HostCpu());

  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());
  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  compute_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  tp::TensorParallelPartitioner partitioner(compute_graph);
  ComputeGraphPtr shard_graph;
  ASSERT_EQ(partitioner.BuildShardedGraph(shard_graph), SUCCESS);
}

//     Data
//      |
//     Neg (切dim0)
//      |
//   NetOutput
TEST_F(ParallelPartitionTest, TensorParallel_MasterSlaveDlopenErr) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaErr>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(g1) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("NetOutput", netoutput));
  };
  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  GE_DUMP(compute_graph, "origin_graph");
  auto data_node = compute_graph->FindNode("Data");
  auto neg_node = compute_graph->FindNode("Neg");
  auto netoutput_node = compute_graph->FindNode("NetOutput");

  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());
  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrForNeg());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SendRecvAndUniqueConcat());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  session.RemoveGraph(1);
}

static std::string DstNodeDeploymentAttrForHostCpu() {
  const std::string &node_deployment_attr =
      R"(
{
  "devices": [
    {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
  ]
}
        )";
  return node_deployment_attr;
}

static std::string ReshardResForAllGatherTranspose() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "HcomAllGather",
              "parallel_group": "-1",
              "output_allocator": "BufferPool",
              "comm_groups": [
                [
                  {"engine_type": "NPU", "index": [0, 0, 0]},
                  {"engine_type": "NPU", "index": [0, 0, 1]},
                  {"engine_type": "NPU", "index": [0, 0, 2]},
                  {"engine_type": "NPU", "index": [0, 0, 3]}
                ]
              ],
              "axis": 0
          }
        },
        {
          "id": 1,
          "input_ids": [[0, 0]],
          "comm_task": {
            "task_type": "Reshape",
            "shape": [4, -1, 2, 1]
          }
        },
        {
          "id": 2,
          "input_ids": [[1, 0]],
          "comm_task": {
            "task_type": "Transpose",
            "perm": [1, 2, 3, 0]
          }
        },
        {
          "id": 3,
          "input_ids": [[2, 0]],
          "comm_task": {
            "task_type": "Reshape",
            "shape": [-1, 2, 4]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 3, "node_name": "Relu", "input_index": 0}
      ]
    }
  ]
]
    )";
}

static std::string ReshardResFor4NPU1SendRecv() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]},
        {"engine_type": "NPU", "index": [0, 0, 1]},
        {"engine_type": "NPU", "index": [0, 0, 2]},
        {"engine_type": "NPU", "index": [0, 0, 3]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}

//     Data                       Data                        Data
//      |                          |  \\_______   \____        |
//    Square (切dim1)            Slice Slice  Slice   Slice   Square
//      |               -->        |  / _____/  ______/    +   |
//     Relu (不可切)             NetOutput                     AllGather
//      |                                                      |
//   NetOutput                                                Reshape(New)
//                                                             |
//                                                            Transpose(New)
//                                                             |
//                                                            Reshape(New)
//                                                             |
//                                                            Relu
//                                                             |
//                                                            NetOutput
TEST_F(ParallelPartitionTest, TensorParallel_MasterSlaveTranspose) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<int64_t> shape{-1, 2, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto relu = OP_CFG(RELU).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Neg", NEG)->NODE("Relu", relu)->NODE("NetOutput", netoutput));
  };
  auto compute_graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(compute_graph != nullptr);
  compute_graph->TopologicalSorting();
  auto data_node = compute_graph->FindNode("Data");
  auto neg_node = compute_graph->FindNode("Neg");
  auto relu_node = compute_graph->FindNode("Relu");
  auto netoutput_node = compute_graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrForHostCpu());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, DstNodeDeploymentAttrForHostCpu());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceAnd4SendRecvForSquare());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForAllGatherTranspose());
  AttrUtils::SetStr(relu_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4NPU1SendRecv());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

//     Data                   Data
//      |                      |
//    Square (切dim1) --->    SliceByAxes
//      |                      |
//   NetOutput                AllGather
//                             |
//                            Square
//                             |
//                            NetOutput
TEST_F(ParallelPartitionTest, BuildShardGraph_MasterSlave_SliceByAxes) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  std::vector<int64_t> shape{8, 4, -1};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto square = OP_CFG(SQUARE).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Square", square)->NODE("NetOutput", netoutput));
  };
  slice_by_axes_infer_output_shape_ = Shape({2, 4, -1});
  auto graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(graph != nullptr);
  graph->TopologicalSorting();
  auto data_node = graph->FindNode("Data");
  auto square_node = graph->FindNode("Square");
  auto netoutput_node = graph->FindNode("NetOutput");

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(square_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor4SliceByAxesAndAllGather());

  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());

  auto root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  Session session(options);

  session.AddGraph(1, root_graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
  slice_by_axes_infer_output_shape_ = {};
  RuntimeStub::Reset();
}

static std::string ReshardResForHostCpu1SendRecv() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "HOST_CPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "NPU", "index": [0, 0, 0]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "Neg", "input_index": 0}
      ]
    }
  ]
]
)";
}

static std::string ReshardResFor1NPU1SendRecv() {
  return R"(
[
  [
    {
      "device_list": [
        {"engine_type": "NPU", "index": [0, 0, 0]}
      ],
      "comm_steps": [
        {
          "id": 0,
          "input_ids": [],
          "comm_task": {
            "task_type": "SendReceive",
            "comm_pairs": [
              {
                "src_device_index": {"engine_type": "NPU", "index": [0, 0, 0]},
                "dst_device_index": {"engine_type": "HOST_CPU", "index": [0, 0, 1]}
              }
            ]
          }
        }
      ],
      "peer_inputs": [
        {"step_id": 0, "node_name": "NetOutput", "input_index": 0}
      ]
    }
  ]
]
)";
}

/**
 *           Data
 *            |
 *           Neg (不切)
 *        /        \
 *      NoOp        |
 *        \        /
 *         NetOutput
 */
TEST_F(ParallelPartitionTest, TensorParallel_MasterSlave_1) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  std::vector<int64_t> shape{8, 4};
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    auto noop = OP_CFG(NOOP).InCnt(0).OutCnt(0);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_FLOAT, shape);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("NetOutput", netoutput));
    CHAIN(NODE("Neg", neg)->Ctrl()->NODE("NoOp", noop)->Ctrl()->NODE("NetOutput", netoutput));
  };
  auto compute_graph = ToComputeGraph(test_graph);
  ASSERT_TRUE(compute_graph != nullptr);
  compute_graph->TopologicalSorting();
  auto data_node = compute_graph->FindNode("Data");
  auto neg_node = compute_graph->FindNode("Neg");
  auto noop_node = compute_graph->FindNode("NoOp");
  auto netoutput_node = compute_graph->FindNode("NetOutput");

  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(noop_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());

  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(neg_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());

  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForHostCpu1SendRecv());
  AttrUtils::SetStr(neg_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResFor1NPU1SendRecv());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_PartitionedCall) {
  auto session_0_var_manager = VarManager::Instance(0);
  session_0_var_manager->Init(0,0,0,0);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ComputeGraphPtr root_graph;
  ComputeGraphPtr subgraph;
  CreateGraphWithPartitionedCall(root_graph, subgraph);
  ASSERT_TRUE(root_graph != nullptr);
  auto root_data = root_graph->FindNode("root_data");
  auto partitioned_call_node = root_graph->FindNode("root_PartitionedCall");
  auto root_netoutput = root_graph->FindNode("root_netoutput");

  auto pc_data = subgraph->FindNode("pc_data");
  auto pc_add_node = subgraph->FindNode("dst_node");
  auto var_node = subgraph->FindNode("var");
  auto pc_netoutput_node = subgraph->FindNode("pc_NetOutput");
  auto input_desc = pc_netoutput_node->GetOpDesc()->MutableInputDesc(0);
  (void) AttrUtils::SetInt(input_desc, ATTR_NAME_PARENT_NODE_INDEX, 0);


  AttrUtils::SetStr(root_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(root_data->GetOpDesc()->MutableOutputDesc(0), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(root_netoutput->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(root_netoutput->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());

  AttrUtils::SetStr(pc_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(pc_data->GetOpDesc()->MutableOutputDesc(0), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(pc_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(pc_add_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(pc_add_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, TensorParallel_PartitionedCall_Deploy2Dev) {
  auto session_0_var_manager = VarManager::Instance(0);
  session_0_var_manager->Init(0,0,0,0);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ComputeGraphPtr root_graph;
  ComputeGraphPtr subgraph;
  CreateGraphWithPartitionedCall(root_graph, subgraph);
  ASSERT_TRUE(root_graph != nullptr);
  auto root_data = root_graph->FindNode("root_data");
  auto partitioned_call_node = root_graph->FindNode("root_PartitionedCall");
  auto root_netoutput = root_graph->FindNode("root_netoutput");

  auto pc_data = subgraph->FindNode("pc_data");
  auto pc_add_node = subgraph->FindNode("dst_node");
  auto var_node = subgraph->FindNode("var");
  auto pc_netoutput_node = subgraph->FindNode("pc_NetOutput");
  auto input_desc = pc_netoutput_node->GetOpDesc()->MutableInputDesc(0);
  (void) AttrUtils::SetInt(input_desc, ATTR_NAME_PARENT_NODE_INDEX, 0);


  AttrUtils::SetStr(root_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(root_data->GetOpDesc()->MutableOutputDesc(0), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(root_netoutput->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(root_netoutput->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());

  AttrUtils::SetStr(pc_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(pc_data->GetOpDesc()->MutableOutputDesc(0), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(pc_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(pc_add_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(var_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor2NPU());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSliceOn2Dev());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  Session session(options);

  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  std::string option_value;
  ASSERT_EQ(ge::GetContext().GetOption("ge.exec.variable_acc", option_value), GRAPH_SUCCESS);
  EXPECT_EQ(option_value, "0");
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, GraphSlicingWithSplitAndConcatNode) {
  // register infer func
  OperatorFactoryImpl::operator_infershape_funcs_->erase(CONCAT_V2);
  OperatorFactoryImpl::operator_infershape_funcs_->erase(SPLIT);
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
TEST_F(ParallelPartitionTest, GraphSlicingWithReduceNode) {
  OperatorFactoryImpl::operator_infershape_funcs_->erase(CONCAT_V2);
  OperatorFactoryImpl::operator_infershape_funcs_->erase(REDUCESUM);
  OperatorFactoryImpl::operator_infershape_funcs_->erase(EXPANDDIMS);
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
TEST_F(ParallelPartitionTest, TestInheritNodesScope) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test_graph");
  MakeGraphWithGraphSlicingScope(graph, "SliceNum-1-NpuGraphSlicing", "SliceNum-2-NpuGraphSlicing");
  GraphSlicingPass graph_slicing_pass;
  graph_slicing_pass.Run(graph);
  auto pow = graph->FindNode("pow");
  EXPECT_EQ(pow != nullptr, true);
  std::string scope_name;
  std::string slice_num;
  (void)AttrUtils::GetStr(pow->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
  (void)AttrUtils::GetStr(pow->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, slice_num);
  EXPECT_EQ(scope_name, "SliceNum-1-NpuGraphSlicing");
  EXPECT_EQ(slice_num, "2");
  auto pow_1 = graph->FindNode("pow_1");
  EXPECT_EQ(pow_1 != nullptr, true);
  std::string pow_1_scope_name;
  std::string pow_1_slice_num;
  (void)AttrUtils::GetStr(pow_1->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, pow_1_scope_name);
  (void)AttrUtils::GetStr(pow_1->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, pow_1_slice_num);
  EXPECT_EQ(pow_1_scope_name.empty(), true);
  EXPECT_EQ(pow_1_slice_num.empty(), true);
  for (const auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "partitioncall_0_const1") {
      std::string subgraph_scope_name;
      std::string subgraph_slice_num;
      (void)AttrUtils::GetStr(node->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, subgraph_scope_name);
      (void)AttrUtils::GetStr(node->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, subgraph_slice_num);
      EXPECT_EQ(subgraph_scope_name, "SliceNum-2-NpuGraphSlicing");
      EXPECT_EQ(subgraph_slice_num, "4");
    }
  }
  auto var = graph->FindNode("SliceNum-1-NpuGraphSlicing/x");
  EXPECT_EQ(var != nullptr, true);
  std::string var_scope_name;
  std::string var_slice_num;
  (void)AttrUtils::GetStr(var->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, var_scope_name);
  (void)AttrUtils::GetStr(var->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, var_slice_num);
  EXPECT_EQ(var_scope_name, "NpuGraphSlicing");
  EXPECT_EQ(var_slice_num, "1");

  auto output = graph->FindNode("SliceNum-None-NpuGraphSlicing/NetOutput");
  EXPECT_EQ(output != nullptr, true);
  std::string out_scope_name;
  std::string out_slice_num;
  (void)AttrUtils::GetStr(output->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, out_scope_name);
  (void)AttrUtils::GetStr(output->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, out_slice_num);
  EXPECT_EQ(out_scope_name, "NpuGraphSlicing");
  EXPECT_EQ(out_slice_num.empty(), true);
}

TEST_F(ParallelPartitionTest, EngineParallelSlicing) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };

  auto graph = ToGeGraph(test_graph);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace("ge.exec.enableEngineParallel", "1");
  options.emplace("ge.exec.engineParallelConfigPath", (json_path + "engine_parallel_option_auto_config.json").c_str());

  Session session(options);
  session.AddGraph(1, graph);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  session.RemoveGraph(1);
}

TEST_F(ParallelPartitionTest, ShardGraphAutoDumpMode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    SetDefaultGraphDeployment(compute_graph);
    return SUCCESS;
  };
  auto graph = ToGeGraph(test_graph);
  GraphManager graph_manager;
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<std::string, std::string> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  (void)GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(graph_manager.Initialize(options), SUCCESS);
  graph_manager.AddGraph(0, graph, options, domi::GetContext());
  EXPECT_EQ(graph_manager.ShardGraphsToFile(0, "./"), SUCCESS);
  EXPECT_EQ(graph_manager.RemoveGraph(0), SUCCESS);
  EXPECT_EQ(graph_manager.Finalize(), SUCCESS);
  (void)remove("test_graph.pb");
}

TEST_F(ParallelPartitionTest, ShardGraphLoadAndEvalMode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(eval_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };

  auto graph = ToGeGraph(eval_graph);
  GraphManager graph_manager;
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_and_eval_strategy.json").c_str(), path) !=
      nullptr);
  std::map<std::string, std::string> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  (void)GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(graph_manager.Initialize(options), SUCCESS);
  graph_manager.AddGraph(0, graph, options, domi::GetContext());
  EXPECT_EQ(graph_manager.ShardGraphsToFile(0, "./"), SUCCESS);
  GraphNodePtr out;
  EXPECT_EQ(graph_manager.GetGraphNode(0U, out), SUCCESS);
  ASSERT_NE(out, nullptr);
  const auto out_graph = out->GetComputeGraph();
  ASSERT_NE(out_graph, nullptr);
  bool is_evaled = false;
  EXPECT_TRUE(AttrUtils::GetBool(out_graph, kHasEvalStrategy, is_evaled));
  EXPECT_TRUE(is_evaled);
  EXPECT_EQ(graph_manager.RemoveGraph(0), SUCCESS);
  EXPECT_EQ(graph_manager.Finalize(), SUCCESS);
}

TEST_F(ParallelPartitionTest, ShardGraphAutoStrategyMode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };

  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    SetDefaultGraphDeployment(compute_graph);
    return SUCCESS;
  };
  auto graph = ToGeGraph(test_graph);
  GraphManager graph_manager;
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_strategies.json").c_str(), path) !=
              nullptr);
  std::map<std::string, std::string> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  (void)GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(graph_manager.Initialize(options), SUCCESS);
  graph_manager.AddGraph(0, graph, options, domi::GetContext());
  EXPECT_EQ(graph_manager.ShardGraphsToFile(0, "./"), SUCCESS);
  EXPECT_EQ(graph_manager.RemoveGraph(0), SUCCESS);
  EXPECT_EQ(graph_manager.Finalize(), SUCCESS);
}

TEST_F(ParallelPartitionTest, ShardGraphAutoInvalidInteractiveMode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };

  auto graph = ToGeGraph(test_graph);
  GraphManager graph_manager;
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_invalid_mode.json").c_str(), path) != nullptr);
  std::map<std::string, std::string> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  (void)GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(graph_manager.Initialize(options), SUCCESS);
  graph_manager.AddGraph(0, graph, options, domi::GetContext());
  EXPECT_EQ(graph_manager.ShardGraphsToFile(0, "./"), PARAM_INVALID);
  EXPECT_EQ(graph_manager.RemoveGraph(0), SUCCESS);
  EXPECT_EQ(graph_manager.Finalize(), SUCCESS);
}

TEST_F(ParallelPartitionTest, ShardGraphManualDumpMode) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(train_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };
  mock_gen_deploy_plan = [](const std::map<std::string, std::string> &options,
                            ComputeGraphPtr &compute_graph) {
    SetDefaultGraphDeployment(compute_graph);
    return SUCCESS;
  };

  auto graph = ToGeGraph(train_graph);
  GraphManager graph_manager;
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<std::string, std::string> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  (void)GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(graph_manager.Initialize(options), SUCCESS);
  graph_manager.AddGraph(0, graph, options, domi::GetContext());
  EXPECT_EQ(graph_manager.ShardGraphsToFile(0, "./"), SUCCESS);
  EXPECT_EQ(graph_manager.Finalize(), SUCCESS);
  (void)remove("train_graph.pb");
}

static ComputeGraphPtr BuildInitGraph(const std::string &graph_name, const bool set_var_deployment) {
  DEF_GRAPH(g0) {
    auto variable = OP_CFG(VARIABLE)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto assign = OP_CFG(ASSIGN)
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto const_node = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto netoutput = OP_CFG(NETOUTPUT)
        .InCnt(0)
        .OutCnt(0);

    CHAIN(NODE("var_1", variable)->NODE("assign", assign)->NODE("netoutput", netoutput));
    CHAIN(NODE(graph_name + "_const_node", const_node)->NODE("assign", assign));
  };
  auto graph = ToComputeGraph(g0);
  graph->TopologicalSorting();
  auto var_node = graph->FindFirstNodeMatchType(VARIABLE);
  GE_ASSERT_NOTNULL(var_node);
  auto constant_node = graph->FindFirstNodeMatchType(CONSTANT);
  GE_ASSERT_NOTNULL(constant_node);
  auto netoutput_node = graph->FindFirstNodeMatchType(NETOUTPUT);
  GE_ASSERT_NOTNULL(netoutput_node);
  auto assign_node = graph->FindFirstNodeMatchType(ASSIGN);
  GE_ASSERT_NOTNULL(assign_node);
  if (set_var_deployment) {
    AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
    AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT, TensorDeploymentAttr());
  }
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(assign_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(constant_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(constant_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttr());
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  graph->SetName(graph_name);
  return graph;
}

static ComputeGraphPtr BuildTrainGraphWithConst(const std::string &graph_name) {
  DEF_GRAPH(g1) {
    auto pc_data = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto const_node = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto variable = OP_CFG(VARIABLE)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto add_n = OP_CFG(ADDN)
        .InCnt(3)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {4, 8});
    CHAIN(NODE(graph_name + "_pc_data", pc_data)
              ->NODE(graph_name + "_dst_node", add_n)
              ->NODE(graph_name + "_pc_NetOutput", net_output));
    CHAIN(NODE(graph_name + "_const_node", const_node)->NODE(graph_name + "_dst_node", add_n));
    CHAIN(NODE("var_1", variable)->NODE(graph_name + "_dst_node", add_n));
  };
  auto graph = ToComputeGraph(g1);
  graph->SetName(graph_name);
  std::vector<uint8_t> float_value(4 * 8 * sizeof(int32_t));
  auto *int_value = reinterpret_cast<int32_t *>(float_value.data());
  for (int32_t i = 0; i < 32; ++i) {
    int_value[i] = i;
  }
  auto constant_node = graph->FindNode(graph_name + "_const_node");
  GE_ASSERT_NOTNULL(constant_node);
  auto value_tensor = std::make_shared<GeTensor>();
  GE_ASSERT_NOTNULL(value_tensor);
  value_tensor->SetData(float_value);
  value_tensor->MutableTensorDesc() = constant_node->GetOpDesc()->GetOutputDesc(0);
  AttrUtils::SetTensor(constant_node->GetOpDesc(), ATTR_NAME_WEIGHTS, value_tensor);

  graph->TopologicalSorting();
  auto data_node = graph->FindFirstNodeMatchType(DATA);
  GE_ASSERT_NOTNULL(data_node);
  auto add_node = graph->FindFirstNodeMatchType(ADDN);
  GE_ASSERT_NOTNULL(add_node);
  auto var_node = graph->FindFirstNodeMatchType(VARIABLE);
  GE_ASSERT_NOTNULL(var_node);
  auto netoutput_node = graph->FindFirstNodeMatchType(NETOUTPUT);
  GE_ASSERT_NOTNULL(netoutput_node);
  auto const_node = graph->FindFirstNodeMatchType(CONSTANT);
  GE_ASSERT_NOTNULL(const_node);
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(const_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttr());
  AttrUtils::SetStr(data_node->GetOpDesc(), ATTR_NAME_TP_RESHARD_ATTR, ReshardResForAllGatherTranspose());
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceIndexToLogicDeviceMap());
  graph->SetName(graph_name);
  return graph;
}

/**
 *  Master/Slave模式，顺序输入init+全量图+增量图，调用BuildGraph
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, RunGraphWithInitFirstSecondGraph_AutoDumpModeAndLoadMode_Success) {
  auto session_0_var_manager = VarManager::Instance(0);
  session_0_var_manager->Init(0,0,0,0);
  // on master slave
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto init_graph = BuildInitGraph("init_var_graph", false);
  auto first_graph = BuildTrainGraphWithConst("first_graph");
  auto second_graph = BuildTrainGraphWithConst("second_graph");
  ASSERT_TRUE(first_graph != nullptr);
  ASSERT_TRUE(second_graph != nullptr);
  auto init_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(init_graph);
  auto first_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(first_graph);
  auto second_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(second_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, init_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(1, first_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(2, second_root_graph), SUCCESS);
    std::vector<InputTensorInfo> inputs;
    auto ret = session.BuildGraph(0, inputs);
    ASSERT_EQ(ret, SUCCESS);
    ret = session.BuildGraph(1, inputs);
    ASSERT_EQ(ret, SUCCESS);
    ret = session.BuildGraph(2, inputs);
    ASSERT_EQ(ret, SUCCESS);
    session.RemoveGraph(0);
    session.RemoveGraph(1);
    session.RemoveGraph(2);
  }
  mock_gen_deploy_plan = nullptr;
}

/**
 *  描述：Master/Slave模式，AOE ShardGraphAndStrategies模式，顺序输入init+全量图+增量图，调用ShardGraphs
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, ShardGraphWithInitFirstSecondGraph_AutoDumpModeAndLoadMode_Success) {
  // on master slave
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto init_graph = BuildInitGraph("init_var_graph", false);
  auto first_graph = BuildTrainGraphWithConst("first_graph");
  auto second_graph = BuildTrainGraphWithConst("second_graph");
  ASSERT_TRUE(first_graph != nullptr);
  ASSERT_TRUE(second_graph != nullptr);
  auto init_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(init_graph);
  auto first_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(first_graph);
  auto second_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(second_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, init_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(1, first_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(2, second_root_graph), SUCCESS);
    auto ret = session.ShardGraphs();
    ASSERT_EQ(ret, SUCCESS);
    ret = session.SaveGraphsToPb("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
    session.RemoveGraph(0);
    session.RemoveGraph(1);
    session.RemoveGraph(2);
  }

  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
              nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_init;
    Graph graph_for_first;
    Graph graph_for_second;
    EXPECT_EQ(graph_for_init.LoadFromFile("./shard_graphs/init_var_graph_0.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_first.LoadFromFile("./shard_graphs/first_graph_1.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_second.LoadFromFile("./shard_graphs/second_graph_2.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(0, graph_for_init), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(1, graph_for_first), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(2, graph_for_second), GRAPH_SUCCESS);
    const auto &init_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_init);
    const auto &first_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_first);
    const auto &second_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_second);
    // check if graph is harded
    EXPECT_EQ(init_compute_graph->GetAllSubgraphs().size(), 4);
    EXPECT_EQ(first_compute_graph->GetAllSubgraphs().size(), 4);
    EXPECT_EQ(second_compute_graph->GetAllSubgraphs().size(), 4);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(1, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(2, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(1), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(2), SUCCESS);
    system("rm -rf ./shard_graphs/");
  }
  mock_gen_deploy_plan = nullptr;
}
/**
 *  描述：SPMD模式，AOE ShardGraphAndStrategies模式，顺序输入init+全量图+增量图，调用ShardGraphs
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, ShardGraphWithInitFirstSecondGraph_AutoDumpModeAndLoadModeOnSPMD_Success) {
  // on master slave
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto init_graph = BuildInitGraph("init_var_graph", false);
  auto first_graph = BuildTrainGraphWithConst("first_graph");
  auto second_graph = BuildTrainGraphWithConst("second_graph");
  ASSERT_TRUE(first_graph != nullptr);
  ASSERT_TRUE(second_graph != nullptr);
  auto init_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(init_graph);
  auto first_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(first_graph);
  auto second_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(second_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, init_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(1, first_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(2, second_root_graph), SUCCESS);
    auto ret = session.ShardGraphsToFile("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
  }

  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
              nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0]";
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_init;
    Graph graph_for_first;
    Graph graph_for_second;
    ASSERT_EQ(graph_for_init.LoadFromFile("./shard_graphs/init_var_graph_0_0_0_V0_0.pb"), GRAPH_SUCCESS);
    ASSERT_EQ(graph_for_first.LoadFromFile("./shard_graphs/first_graph_0_0_0_V0_1.pb"), GRAPH_SUCCESS);
    ASSERT_EQ(graph_for_second.LoadFromFile("./shard_graphs/second_graph_0_0_0_V0_2.pb"), GRAPH_SUCCESS);
    ASSERT_EQ(session_for_load.AddGraph(0, graph_for_init), GRAPH_SUCCESS);
    ASSERT_EQ(session_for_load.AddGraph(1, graph_for_first), GRAPH_SUCCESS);
    ASSERT_EQ(session_for_load.AddGraph(2, graph_for_second), GRAPH_SUCCESS);
    const auto &init_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_init);
    const auto &first_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_first);
    const auto &second_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_second);
    // check if graph is partitioned success
    EXPECT_EQ(init_compute_graph->GetAllSubgraphs().size(), 1);
    EXPECT_EQ(first_compute_graph->GetAllSubgraphs().size(), 1);
    EXPECT_EQ(second_compute_graph->GetAllSubgraphs().size(), 1);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(1, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(2, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(1), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(2), SUCCESS);
    system("rm -rf ./shard_graphs/");
  }
  mock_gen_deploy_plan = nullptr;
}

/**
 *  描述：SPMD模式，AOE默认模式，顺序输入init+全量图+增量图，调用ShardGraphs
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, ShardGraphWithInitFirstSecondGraph_AutoDefaultModeAndLoadModeOnSPMD_Success) {
  // on master slave
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto init_graph = BuildInitGraph("init_var_graph", false);
  auto first_graph = BuildTrainGraphWithConst("first_graph");
  auto second_graph = BuildTrainGraphWithConst("second_graph");
  ASSERT_TRUE(first_graph != nullptr);
  ASSERT_TRUE(second_graph != nullptr);
  auto init_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(init_graph);
  auto first_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(first_graph);
  auto second_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(second_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, init_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(1, first_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(2, second_root_graph), SUCCESS);
    auto ret = session.ShardGraphsToFile("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
  }

  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
              nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0]";
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_init;
    Graph graph_for_first;
    Graph graph_for_second;
    EXPECT_EQ(graph_for_init.LoadFromFile("./shard_graphs/init_var_graph_0_0_0_V0_0.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_first.LoadFromFile("./shard_graphs/first_graph_0_0_0_V0_1.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_second.LoadFromFile("./shard_graphs/second_graph_0_0_0_V0_2.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(0, graph_for_init), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(1, graph_for_first), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(2, graph_for_second), GRAPH_SUCCESS);
    const auto &init_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_init);
    const auto &first_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_first);
    const auto &second_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_second);
    // check if graph is partitioned success
    EXPECT_EQ(init_compute_graph->GetAllSubgraphs().size(), 1);
    EXPECT_EQ(first_compute_graph->GetAllSubgraphs().size(), 1);
    EXPECT_EQ(second_compute_graph->GetAllSubgraphs().size(), 1);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(1, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(2, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(1), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(2), SUCCESS);
    system("rm -rf ./shard_graphs/");
  }
  mock_gen_deploy_plan = nullptr;
}

/**
 *  描述：SPMD模式，AOE load strategy mode，顺序输入init+全量图+增量图，调用ShardGraphs
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, ShardGraphWithInitFirstSecondGraph_AutoLoadStrategyModeOnSPMD_Success) {
  // on master slave
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto init_graph = BuildInitGraph("init_var_graph", false);
  auto first_graph = BuildTrainGraphWithConst("first_graph");
  auto second_graph = BuildTrainGraphWithConst("second_graph");
  ASSERT_TRUE(first_graph != nullptr);
  ASSERT_TRUE(second_graph != nullptr);
  auto init_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(init_graph);
  auto first_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(first_graph);
  auto second_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(second_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_strategy.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, init_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(1, first_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(2, second_root_graph), SUCCESS);
    auto ret = session.ShardGraphsToFile("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
  }

  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
      nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0]";
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_init;
    Graph graph_for_first;
    Graph graph_for_second;
    EXPECT_EQ(graph_for_init.LoadFromFile("./shard_graphs/init_var_graph_0_0_0_V0_0.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_first.LoadFromFile("./shard_graphs/first_graph_0_0_0_V0_1.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_second.LoadFromFile("./shard_graphs/second_graph_0_0_0_V0_2.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(0, graph_for_init), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(1, graph_for_first), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(2, graph_for_second), GRAPH_SUCCESS);
    const auto &init_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_init);
    const auto &first_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_first);
    const auto &second_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_second);
    // check if graph is partitioned success
    EXPECT_EQ(init_compute_graph->GetAllSubgraphs().size(), 1);
    EXPECT_EQ(first_compute_graph->GetAllSubgraphs().size(), 1);
    EXPECT_EQ(second_compute_graph->GetAllSubgraphs().size(), 1);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(1, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(2, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(1), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(2), SUCCESS);
    system("rm -rf ./shard_graphs/");
  }
  mock_gen_deploy_plan = nullptr;
}

/**
 *  描述：SPMD模式+Offload，AOE ShardGraphAndStrategies模式，顺序输入init+全量图+增量图，调用ShardGraphs
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, ShardGraphWithOffload_AutoDumpModeAndLoadModeOnSPMD_Success) {
  // on master slave
//  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto offload_graph = CreateOffloadGraph();
  ASSERT_TRUE(offload_graph != nullptr);
  auto offload_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(offload_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, offload_root_graph), SUCCESS);
    auto ret = session.ShardGraphsToFile("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
  }

  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
              nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0]";
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_offload;
    EXPECT_EQ(graph_for_offload.LoadFromFile("./shard_graphs/g1_0_0_0_V0_0.pb"), GRAPH_SUCCESS);
    const auto &offload_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_offload);
    // check if graph is partitioned success
    EXPECT_EQ(offload_compute_graph->GetAllSubgraphs().size(), 2);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.AddGraph(0, graph_for_offload), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    system("rm -rf ./shard_graphs/");
  }
  mock_gen_deploy_plan = nullptr;
}

TEST_F(ParallelPartitionTest, ShardGraphWithPartitionedCallOnSPMD_Success) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  ComputeGraphPtr root_graph;
  ComputeGraphPtr subgraph;
  CreateGraphWithPartitionedCall(root_graph, subgraph);
  ASSERT_TRUE(root_graph != nullptr);
  auto root_data = root_graph->FindNode("root_data");
  auto partitioned_call_node = root_graph->FindNode("root_PartitionedCall");
  auto root_netoutput = root_graph->FindNode("root_netoutput");

  auto pc_data = subgraph->FindNode("pc_data");
  auto pc_add_node = subgraph->FindNode("dst_node");
  auto var_node = subgraph->FindNode("var");
  auto pc_netoutput_node = subgraph->FindNode("pc_NetOutput");
  auto input_desc = pc_netoutput_node->GetOpDesc()->MutableInputDesc(0);
  (void) AttrUtils::SetInt(input_desc, ATTR_NAME_PARENT_NODE_INDEX, 0);


  AttrUtils::SetStr(root_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(root_data->GetOpDesc()->MutableOutputDesc(0), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(partitioned_call_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(root_netoutput->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(root_netoutput->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());

  AttrUtils::SetStr(pc_data->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(pc_data->GetOpDesc()->MutableOutputDesc(0), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(pc_add_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(pc_add_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(var_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(var_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(var_node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(pc_add_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, SrcNodeDeploymentAttrFor1NPU());
  AttrUtils::SetStr(pc_netoutput_node->GetOpDesc()->MutableInputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                    TensorDeploymentAttrNoSlice());

  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_manual_config_tp.json").c_str(), path) != nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");

  {
    Session session(options);
    session.AddGraph(0, graph);
    auto ret = session.ShardGraphsToFile("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
  }

  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
      nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_load;
    EXPECT_EQ(graph_for_load.LoadFromFile("./shard_graphs/g0_0_0_0_V0_0.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(0, graph_for_load), GRAPH_SUCCESS);
    const auto &compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_load);
    EXPECT_EQ(compute_graph->GetAllSubgraphs().size(), 2);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    system("rm -rf ./shard_graphs/");
  }

}

/**
 *  描述：Master/Slave模式，AOE ShardGraphAndStrategies模式，顺序输入全量图+增量图+init，调用ShardGraphs
 *  期望结果：执行成功，图被成功切分
 */
TEST_F(ParallelPartitionTest, ShardGraphWithFirstSecondInitGraph_AutoDumpModeAndLoadMode_Success) {
  // on master slave
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  gert::OpImplSpaceRegistryPtr space_registry = MakeShared<gert::OpImplSpaceRegistry>();
  // construct graphs
  auto init_graph = BuildInitGraph("init_var_graph", false);
  auto first_graph = BuildTrainGraphWithConst("first_graph");
  auto second_graph = BuildTrainGraphWithConst("second_graph");
  ASSERT_TRUE(first_graph != nullptr);
  ASSERT_TRUE(second_graph != nullptr);
  auto init_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(init_graph);
  auto first_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(first_graph);
  auto second_root_graph = GraphUtilsEx::CreateGraphFromComputeGraph(second_graph);
  char_t path[4096]{};
  // Dump mode
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);
  std::map<AscendString, AscendString> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  options.emplace(DISTRIBUTED_CLUSTER_BUILD.c_str(), "1");
  options.emplace(SOC_VERSION.c_str(), "Ascend910B");
  {
    Session session(options);
    ASSERT_EQ(session.AddGraph(0, first_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(1, second_root_graph), SUCCESS);
    ASSERT_EQ(session.AddGraph(2, init_root_graph), SUCCESS);
    auto ret = session.ShardGraphsToFile("./shard_graphs/");
    ASSERT_EQ(ret, SUCCESS);
  }
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_load_shard_graph.json").c_str(), path) !=
              nullptr);
  options[GRAPH_PARALLEL_OPTION_PATH] = path;
  // Load mode
  {
    Session session_for_load(options);
    Graph graph_for_init;
    Graph graph_for_first;
    Graph graph_for_second;
    EXPECT_EQ(graph_for_init.LoadFromFile("./shard_graphs/init_var_graph_2.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_first.LoadFromFile("./shard_graphs/first_graph_0.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(graph_for_second.LoadFromFile("./shard_graphs/second_graph_1.pb"), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(0, graph_for_init), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(1, graph_for_first), GRAPH_SUCCESS);
    EXPECT_EQ(session_for_load.AddGraph(2, graph_for_second), GRAPH_SUCCESS);
    const auto &init_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_init);
    const auto &first_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_first);
    const auto &second_compute_graph = GraphUtilsEx::GetComputeGraph(graph_for_second);
    EXPECT_EQ(init_compute_graph->GetAllSubgraphs().size(), 4);
    EXPECT_EQ(first_compute_graph->GetAllSubgraphs().size(), 4);
    EXPECT_EQ(second_compute_graph->GetAllSubgraphs().size(), 4);
    std::vector<InputTensorInfo> inputs;
    EXPECT_EQ(session_for_load.BuildGraph(0, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(1, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.BuildGraph(2, inputs), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(0), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(1), SUCCESS);
    EXPECT_EQ(session_for_load.RemoveGraph(2), SUCCESS);
  }
  system("rm -rf ./shard_graphs/");
  mock_gen_deploy_plan = nullptr;
}

TEST_F(ParallelPartitionTest, RunGraphDistributeTest) {
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  DEF_GRAPH(test_graph) {
    auto data = OP_CFG(DATA).InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1);
    auto hcom_all_gather = OP_CFG(HCOMALLGATHER).InCnt(1).OutCnt(1);
    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1);
    CHAIN(NODE("Data", data)->NODE("Neg", neg)->NODE("HcomAllGather", hcom_all_gather)->NODE("NetOutput", net_output));
  };

  auto graph = ToGeGraph(test_graph);
  GraphManager graph_manager;
  char_t path[4096]{};
  ASSERT_TRUE(realpath((json_path + "graph_parallel_option_auto_config_search_and_shard_graph.json").c_str(), path) !=
              nullptr);

  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GeRootModelPtr ge_root_model = MakeShared<GeRootModel>();
  EXPECT_EQ(ge_root_model->Initialize(compute_graph), SUCCESS);
  auto flow_root_compute_graph = MakeShared<ComputeGraph>("test_graph");
  flow_root_compute_graph->SetAllSubgraphs({compute_graph});
  auto flow_model = MakeShared<FlowModel>(flow_root_compute_graph);
  GeModelPtr ge_model = MakeShared<GeModel>();
  ge_model->SetGraph(compute_graph);
  shared_ptr<domi::ModelTaskDef> model_task_def = std::make_shared<domi::ModelTaskDef>();
  ge_model->SetModelTaskDef(model_task_def);
  ge_root_model->SetSubgraphInstanceNameToModel(compute_graph->GetName(), ge_model);
  flow_model->AddSubModel(ge_root_model, "pne_npu");
  OmgContext context;

  std::map<std::string, std::string> options;
  options.emplace(configure_option::RUN_FLAG, "0");
  options.emplace(ENABLE_GRAPH_PARALLEL, "1");
  options.emplace(GRAPH_PARALLEL_OPTION_PATH, path);
  (void)GetThreadLocalContext().SetGlobalOption(options);
  ModelExecutor executor;
  EXPECT_EQ(graph_manager.Initialize(options, &executor), SUCCESS);
  Status status = graph_manager.CreateGraphNode(0, options, flow_model);
  EXPECT_EQ(status, ge::SUCCESS);
  EXPECT_EQ(graph_manager.CreateGraphNode(0, options, flow_model), ge::FAILED);

  graph_manager.AddGraph(0, graph, options, domi::GetContext());
  std::vector<Tensor> inputs(2);
  std::map<int32_t, std::vector<Tensor>> device_to_inputs;
  device_to_inputs.insert({-1, inputs});
  std::map<int32_t, std::vector<Tensor>> device_to_outputs;
  EXPECT_NE(graph_manager.RunGraphDistribute(0, device_to_inputs, device_to_outputs), SUCCESS);
  graph_manager.Finalize();
}
}  // namespace ge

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
#include <queue>
#include <numeric>
#include "utils/autofuse_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/backend/asc_backend_fusion_decider.h"
#include "utils/graph_utils.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "common/ge_common/ge_types.h"
#include "utils/node_utils.h"
#include "can_fuse/backend/backend_utils.h"
#include "graph/detail/model_serialize_imp.h"
#include "graph/operator_reg.h"
#include "ascir_ops.h"
#include "proto/ge_ir.pb.h"
#include "attribute_group/attr_group_shape_env.h"
#include "ascgen_log.h"

namespace ge {
class AutofuseUtilsTest : public testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
};

namespace {
class GraphInputShapeSourceStub : public Source {
public:
  GraphInputShapeSourceStub(int32_t input_data_idx, size_t dim_idx)
      : input_data_idx_(input_data_idx), dim_idx_(dim_idx) {}

  std::string GetSourceStr() const override {
    return R"([&]() -> int64_t {
      const auto *tensor = context->GetGraphInputTensor()" + std::to_string(input_data_idx_) + R"();
      if (tensor == nullptr) {
        return -1;
      }
      return tensor->GetOriginShape().GetDim()" + std::to_string(dim_idx_) + R"();
    }())";
  }

private:
  int32_t input_data_idx_;  // Data的index，描述symbol来自于graph输入中第几个输入data
  size_t dim_idx_;          // 描述symbol来自于data中对应shape的第几个dim
};
class GraphBuilder {
 public:
  GraphBuilder(const std::string &name) {
    graph_ = std::make_shared<ComputeGraph>(name);
  }

  GraphBuilder(const std::string &name, const std::string &node_type) {
    graph_ = std::make_shared<ComputeGraph>(name);
    node_type_ = node_type;
  }

  NodePtr AddNode(const std::string &name, const std::string &type, int32_t in_cnt, int32_t out_cnt,
                  Format format = FORMAT_NCHW, DataType data_type = DT_FLOAT,
                  std::vector<int64_t> shape = {1, 1, 1, 1}) {
    auto tensor_desc = std::make_shared<GeTensorDesc>();
    tensor_desc->SetShape(GeShape(std::move(shape)));
    tensor_desc->SetFormat(format);
    tensor_desc->SetDataType(data_type);
    tensor_desc->GetOrCreateAttrsGroup<ge::SymbolicDescAttr>();

    auto op_desc = std::make_shared<OpDesc>(name, (node_type_ == "") ? type : "AscBackend");
    for (int32_t i = 0; i < in_cnt; ++i) {
      op_desc->AddInputDesc(tensor_desc->Clone());
    }
    for (int32_t i = 0; i < out_cnt; ++i) {
      op_desc->AddOutputDesc(tensor_desc->Clone());
    }
    op_desc->AddInferFunc([](Operator &op) { return GRAPH_SUCCESS; });
    return graph_->AddNode(op_desc);
  }

  void AddDataEdge(const NodePtr &src_node, int32_t src_idx, const NodePtr &dst_node, int32_t dst_idx) {
    GraphUtils::AddEdge(src_node->GetOutDataAnchor(src_idx), dst_node->GetInDataAnchor(dst_idx));
  }

  NodePtr AddNodeByIr(const std::string &op_name, const std::string &op_type) {
    auto op = ge::OperatorFactory::CreateOperator(op_name.c_str(), op_type.c_str());
    if (op.IsEmpty()) {
      return nullptr;
    }
    OpDescPtr op_desc = ge::OpDescUtils::GetOpDescFromOperator(op);
    return graph_->AddNode(op_desc);
  }

  void AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node) {
    GraphUtils::AddEdge(src_node->GetOutControlAnchor(), dst_node->GetInControlAnchor());
  }

  ComputeGraphPtr GetGraph() {
    graph_->TopologicalSorting();
    return graph_;
  }

 private:
  ComputeGraphPtr graph_;
  std::string node_type_;
};

/**
 *      netoutput1
 *         |
 *       shapeNo1
 *        |
 *      addnYes1
 *     /    \.
 *   /       \.
 * const1   const2
 */
ComputeGraphPtr BuildGraph1(const std::string node_type = "") {
  auto builder = GraphBuilder("test", node_type);
  auto const1 = builder.AddNode("const1", "CONSTANT", 0, 1);
  auto const2 = builder.AddNode("const2", "CONSTANT", 0, 1);
  auto addn1 = builder.AddNode("addn1", "AddNYes", 2, 1);
  auto shape1 = builder.AddNode("shape1", "ShapeNo", 1, 1);
  auto netoutput1 = builder.AddNode("netoutput", "NETOUTPUT", 1, 0);

  builder.AddDataEdge(const1, 0, addn1, 0);
  builder.AddDataEdge(const2, 0, addn1, 1);
  builder.AddDataEdge(addn1, 0, shape1, 0);
  builder.AddDataEdge(shape1, 0, netoutput1, 0);

  return builder.GetGraph();
}

std::shared_ptr<AscGraph> CreatAddAscGraphOnlyDataLoad(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto d = graph.CreateAxis("D", D);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);

  ge::ascir_op::Data x1("x1_1", graph);
  x1.attr.sched.axis = {b.id, c.id, d.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {d.id, b.id, c.id};
  *x1.y.repeats = {D, B, C};
  *x1.y.strides = {B * C * D, C * D, D, ONE};
  //
  ge::ascir_op::Load xLocal1("xLocal1");
  xLocal1.x = x1.y;
  xLocal1.attr.sched.axis = {b.id, c.id, d.id};
  xLocal1.attr.sched.loop_axis = c.id;
  *xLocal1.y.axis = {d.id, b.id, c.id};
  *xLocal1.y.repeats = {D, B, C};
  *xLocal1.y.strides = {B * C * D, C * D, D, ONE};

  auto x_out_node = graph.FindNode("xLocal1");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

std::shared_ptr<AscGraph> CreatAddAscGraph(ge::AscGraph &graph) {
  auto ONE = Symbol(1);
  const Expression A = graph.CreateSizeVar("A");
  const Expression B = graph.CreateSizeVar("B");
  const Expression C = graph.CreateSizeVar("C");
  const Expression D = graph.CreateSizeVar("D");
  const Expression E = graph.CreateSizeVar("E");

  auto a = graph.CreateAxis("A", A);
  auto b = graph.CreateAxis("B", B);
  auto c = graph.CreateAxis("C", C);
  auto d = graph.CreateAxis("D", D);
  auto e = graph.CreateAxis("E", E);

  ge::ascir_op::Data x1("x1_1", graph);
  x1.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x1.attr.sched.loop_axis = c.id;
  *x1.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1.y.repeats = {A, B, C, D, E};
  *x1.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x1Local("x1Local_2");
  x1Local.x = x1.y;
  x1Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x1Local.y.repeats = {A, B, C, D, E};
  *x1Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Data x2("x2_3", graph);
  x2.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x2.attr.sched.loop_axis = c.id;
  *x2.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2.y.repeats = {A, B, C, D, E};
  *x2.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Load x2Local("x2Local_4");
  x2Local.x = x2.y;
  x2Local.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x2Local.y.repeats = {A, B, C, D, E};
  *x2Local.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Add add("add_4");
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;
  add.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  *add.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *add.y.repeats = {A, B, C, D, E};
  *add.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};

  ge::ascir_op::Store x_out("x_out_5");
  x_out.x = add.y;
  x_out.attr.sched.axis = {a.id, b.id, c.id, d.id, e.id};
  x_out.attr.sched.loop_axis = c.id;
  *x_out.y.axis = {a.id, b.id, c.id, d.id, e.id};
  *x_out.y.repeats = {A, B, C, D, E};
  *x_out.y.strides = {B * C * D * E, C * D * E, D * E, E, ONE};
  auto x_out_node = graph.FindNode("x_out_5");
  auto compute_graph = x_out_node->GetOwnerComputeGraph();
  std::vector<std::pair<NodePtr, int32_t>> output_nodes{{x_out_node, 0}};
  compute_graph->SetOutputSize(1U);
  compute_graph->SetGraphOutNodesInfo(output_nodes);
  return std::shared_ptr<ge::AscGraph>(new ge::AscGraph(graph));
}

// 这里将decider中的FuseNode函数及其相关函数移植过来，用于生成一个类型是FusedAscBackend的节点
class MockAscBackendFusionDecider {
 public:
  Status UpdateNewNodeAttrInTest(const OpDescPtr op, const NodePtr &node1, const NodePtr &node2,
                                 const NodeFuseInfo &node_fuse_info) {
    auto attr = GetOrCreateAutoFuseAttrs(op);
    GE_ASSERT_NOTNULL(attr);
    auto autofuse_attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
    GE_ASSERT_NOTNULL(autofuse_attr1);
    auto autofuse_attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
    GE_ASSERT_NOTNULL(autofuse_attr2);
    GetInterAttrs(attr).origin_nodes = GetInterAttrs(autofuse_attr1).origin_nodes;
    GetInterAttrs(attr).origin_nodes.insert(GetInterAttrs(attr).origin_nodes.end(),
                                            GetInterAttrs(autofuse_attr2).origin_nodes.begin(),
                                            GetInterAttrs(autofuse_attr2).origin_nodes.end());
    GetInterAttrs(autofuse_attr1).origin_nodes.clear();
    GetInterAttrs(autofuse_attr2).origin_nodes.clear();

    auto merge_output_buffer = [](const std::vector<ge::OutDataAnchor *> &vec, const std::vector<int32_t> &indices,
                                  std::vector<ge::OutDataAnchor *> &result) -> Status {
      if (vec.empty()) {
        return SUCCESS;
      }
      for (const auto &index : indices) {
        if (index == -1) {
          continue;
        }
        GE_ASSERT_TRUE(static_cast<size_t>(index) < vec.size());
        result.push_back(vec[index]);
      }
      return SUCCESS;
    };
    GE_ASSERT_SUCCESS(merge_output_buffer(GetInterAttrs(autofuse_attr1).output_buffers,
                                          node_fuse_info.GetNode1OutputMap(), GetInterAttrs(attr).output_buffers));
    GE_ASSERT_SUCCESS(merge_output_buffer(GetInterAttrs(autofuse_attr2).output_buffers,
                                          node_fuse_info.GetNode2OutputMap(), GetInterAttrs(attr).output_buffers));

    auto &subgraph1_output_nodes = GetInterAttrs(autofuse_attr1).fused_subgraph_outputs;
    auto &subgraph2_output_nodes = GetInterAttrs(autofuse_attr2).fused_subgraph_outputs;
    GetInterAttrs(attr).fused_subgraph_outputs = subgraph1_output_nodes;
    GetInterAttrs(attr).fused_subgraph_outputs.insert(GetInterAttrs(attr).fused_subgraph_outputs.end(),
                                                      subgraph2_output_nodes.begin(), subgraph2_output_nodes.end());

    auto fuse_type = MergeFuseType(GetInterAttrs(autofuse_attr1).fuse_type, GetInterAttrs(autofuse_attr1).fuse_type);
    attr->SetAscGraph(BackendUtils::GetNodeFusedAscGraph(node1));
    GetInterAttrs(attr).fuse_type = fuse_type;

    return SUCCESS;
  }

  NodePtr FuseNode(NodePtr node1, NodePtr node2, const ComputeGraphPtr merged_graph,
                   const NodeFuseInfo &node_fuse_info) {
    auto graph = node1->GetOwnerComputeGraph();
    GE_ASSERT_EQ(graph, node2->GetOwnerComputeGraph());

    // 创建一个融合node
    auto node_name = "fused_graph_" + std::to_string(AutofuseUtils::GenUniqueNumber());
    auto op =
        ComGraphMakeShared<OpDesc>(node_name, ((merged_graph == nullptr) ? kFusedAscBackendType : kAscBackendType));
    GE_ASSERT_NOTNULL(op);
    if (merged_graph != nullptr) {
      merged_graph->SetName(node_name);
    }
    GE_ASSERT_SUCCESS(UpdateNewNodeAttrInTest(op, node1, node2, node_fuse_info));
    auto new_node = graph->AddNode(op);
    GE_ASSERT_NOTNULL(new_node);
    GE_ASSERT_SUCCESS(new_node->SetOwnerComputeGraph(graph));

    GE_ASSERT_GRAPH_SUCCESS(ge::NodeUtils::AppendInputAnchor(new_node, node_fuse_info.GetNode2InputMap().size()));
    GE_ASSERT_GRAPH_SUCCESS(ge::NodeUtils::AppendOutputAnchor(new_node, node_fuse_info.GetNode2OutputMap().size()));

    GELOGI("replace data anchord from node %s(%s) to node %s(%s), input map %s, output map %s.", node1->GetNamePtr(),
           node1->GetType().c_str(), new_node->GetNamePtr(), new_node->GetType().c_str(),
           AutofuseUtils::VectorToStr(node_fuse_info.GetNode1InputMap()).c_str(),
           AutofuseUtils::VectorToStr(node_fuse_info.GetNode1OutputMap()).c_str());
    GELOGI("replace data anchord from node %s(%s) to node %s(%s), input map %s, output map %s.", node2->GetNamePtr(),
           node2->GetType().c_str(), new_node->GetNamePtr(), new_node->GetType().c_str(),
           AutofuseUtils::VectorToStr(node_fuse_info.GetNode2InputMap()).c_str(),
           AutofuseUtils::VectorToStr(node_fuse_info.GetNode2OutputMap()).c_str());
    // 为新节点的每个输出描述创建属性组
    GE_ASSERT_SUCCESS(BackendUtils::CreateNewNodeOutputDescAttr(
        new_node, node1, node2, node_fuse_info.GetNode1OutputMap(), node_fuse_info.GetNode2OutputMap()));

    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeDataAnchors(new_node, node1, node_fuse_info.GetNode1InputMap(),
                                                               node_fuse_info.GetNode1OutputMap()));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::ReplaceNodeDataAnchors(new_node, node2, node_fuse_info.GetNode2InputMap(),
                                                               node_fuse_info.GetNode2OutputMap()));
    GE_ASSERT_SUCCESS(BackendUtils::TryRemoveNodesCtrEdges(node1, node2));
    GE_ASSERT_SUCCESS(BackendUtils::TryRemoveNodesCtrEdges(node2, node1));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveInCtrlEdges(node1, new_node));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveInCtrlEdges(node2, new_node));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveOutCtrlEdges(node1, new_node));
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveOutCtrlEdges(node2, new_node));
    GELOGI("node %s(%s) and node %s(%s) fuse success.", node1->GetNamePtr(), node1->GetType().c_str(),
           node2->GetNamePtr(), node2->GetType().c_str());
    // 原图上清理掉融合后的节点
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNodes(graph, {node1, node2}));
    NodeUtils::UnlinkAll(*node1);
    NodeUtils::UnlinkAll(*node2);
    return new_node;
  }

  ComputeGraphPtr CreateAscBackendNodeSubGraph(const NodePtr &node, uint32_t in_nums, uint32_t out_nums,
                                               const std::vector<uint32_t> &node_output_index,
                                               const std::vector<std::pair<ge::NodePtr, int32_t>> &pre_nodes) {
    const auto &sub_graph = ComGraphMakeShared<ComputeGraph>("FusedAscBackendNode_graph_" +
                                                             std::to_string(AutofuseUtils::GenUniqueNumber()));
    GE_ASSERT_NOTNULL(sub_graph);
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveNodeToGraph(node, *sub_graph));
    GE_ASSERT_SUCCESS(BackendUtils::CreateSubGraphInput(sub_graph, node, in_nums, pre_nodes));
    GE_ASSERT_SUCCESS(BackendUtils::CreateSubGraphOutput(sub_graph, node, out_nums, node_output_index));
    return sub_graph;
  }
};

// node是AscBackendNode的场景
TEST_F(AutofuseUtilsTest, ConvertAscBackendNodeToAscGraphNode_ok1) {
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto const1 = compute_graph->FindNode("const1");
  ASSERT_NE(const1, nullptr);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);

  auto op_desc1 = const1->GetOpDescBarePtr();
  auto op_desc2 = addn1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  // 测试符号序列化
  op_desc2->MutableOutputDesc(0)->GetAttrsGroup<ge::SymbolicDescAttr>()->
      symbolic_tensor.MutableOriginSymbolShape().MutableDims().push_back(Symbol("s1"));
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph const_graph1("const");
  attr1->SetAscGraph(CreatAddAscGraphOnlyDataLoad(const_graph1));
  ge::AscGraph add_graph1("add");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph1));

  auto attr3 = compute_graph->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  ASSERT_NE(attr3, nullptr);
  std::string output;
  EXPECT_EQ(AutofuseUtils::SerilizeAscBackend(addn1.get(), output), SUCCESS);
}

// node是FusedAscBackendNode的场景
TEST_F(AutofuseUtilsTest, ConvertAscBackendNodeToAscGraphNode_ok2) {
  MockAscBackendFusionDecider fusion_decider;
  ComputeGraphPtr compute_graph = BuildGraph1("AscBackend");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto const1 = compute_graph->FindNode("const1");
  ASSERT_NE(const1, nullptr);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);

  auto op_desc1 = const1->GetOpDescBarePtr();
  auto op_desc2 = addn1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph const_graph1("const");
  attr1->SetAscGraph(CreatAddAscGraphOnlyDataLoad(const_graph1));
  ge::AscGraph add_graph1("add");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph1));

  NodeFuseInfo node_fuse_info;
  ASSERT_EQ(node_fuse_info.UpdateNodeFuseInfo(const1, addn1), SUCCESS);
  auto fused_node = fusion_decider.FuseNode(const1, addn1, nullptr, node_fuse_info);
  ASSERT_EQ(fused_node->GetType(), kFusedAscBackendType);
  auto attr3 = BackendUtils::GetNodeAutoFuseAttr(fused_node);
  ASSERT_NE(attr3, nullptr);
  attr3->SetFuseComputeGraph(fusion_decider.CreateAscBackendNodeSubGraph(addn1, node_fuse_info.GetNode1InDataSize(),
                                                                         node_fuse_info.GetNode1OutNodeSize(),
                                                                         node_fuse_info.GetNode1OutputIndex(),
                                                                         node_fuse_info.GetNode1PreNodes()));

  auto attr4 = compute_graph->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  ASSERT_NE(attr4, nullptr);
  // 这里加上symbol_to_source是为了覆盖序列化symbol_info部分代码
  Symbol s0 = attr4->CreateSymbol(2, std::make_shared<GraphInputShapeSourceStub>(0, 0));
  std::string output;
  EXPECT_EQ(AutofuseUtils::SerilizeAscBackend(fused_node.get(), output), SUCCESS);
}

// node是非AscBackendNode与FusedAscBackendNode的场景
TEST_F(AutofuseUtilsTest, ConvertAscBackendNodeToAscGraphNode_ok3) {
  ComputeGraphPtr compute_graph = BuildGraph1("");
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 5);
  auto const1 = compute_graph->FindNode("const1");
  ASSERT_NE(const1, nullptr);
  auto addn1 = compute_graph->FindNode("addn1");
  ASSERT_NE(addn1, nullptr);

  auto op_desc1 = const1->GetOpDescBarePtr();
  auto op_desc2 = addn1->GetOpDescBarePtr();
  ASSERT_NE(op_desc1, nullptr);
  ASSERT_NE(op_desc2, nullptr);
  auto attr1 = GetOrCreateAutoFuseAttrs(op_desc1);
  auto attr2 = GetOrCreateAutoFuseAttrs(op_desc2);
  ASSERT_NE(attr1, nullptr);
  ASSERT_NE(attr2, nullptr);
  ge::AscGraph const_graph1("const");
  attr1->SetAscGraph(CreatAddAscGraphOnlyDataLoad(const_graph1));
  ge::AscGraph add_graph1("add");
  attr2->SetAscGraph(CreatAddAscGraph(add_graph1));

  auto attr3 = compute_graph->GetOrCreateAttrsGroup<ShapeEnvAttr>();
  ASSERT_NE(attr3, nullptr);
  std::string output;
  EXPECT_EQ(AutofuseUtils::SerilizeAscBackend(addn1.get(), output), SUCCESS);
}

}  // namespace
}  // namespace ge
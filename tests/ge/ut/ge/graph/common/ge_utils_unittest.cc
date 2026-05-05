/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <gtest/gtest.h>
#include "common/ge_inner_error_codes.h"
#include "framework/common/types.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_tensor.h"
#include "api/gelib/gelib.h"
#include "ge/ge_api.h"

#include "common/env_path.h"
#include "common/share_graph.h"
#include "ge/ge_utils.h"
#include "ge/fusion/subgraph_boundary.h"

namespace ge {
namespace {
const std::string kAicoreEngineName = "AIcoreEngine";
}
class UtestGeUtils : public testing::Test {
 public:
 static void SetUpTestSuite() {
   std::map<string, string> options;
   EXPECT_EQ(GELib::Initialize(options), SUCCESS);
   auto instance = GELib::GetInstance();
   EXPECT_NE(instance, nullptr);
 }
 static void TearDownTestSuite() {
   //GEFinalize();
   GELib::GetInstance()->Finalize();
 }
};

TEST_F(UtestGeUtils, CheckNodeSupportOnAicore_Support) {
  // make node
  OpDescPtr add_op = std::make_shared<OpDesc>("add", "Add");
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("default");
  auto add_node = graph->AddNode(add_op);
  auto add_gnode = NodeAdapter::Node2GNode(add_node);

  bool is_support = false;
  AscendString unsupported_reason;
  dlog_setlevel(GE_MODULE_NAME_U16, 0, 0);
  EXPECT_EQ(GeUtils::CheckNodeSupportOnAicore(add_gnode, is_support, unsupported_reason), SUCCESS);
}

TEST_F(UtestGeUtils, CheckNodeSupportOnAicore_NotSupport) {
  // make node
  OpDescPtr add_op = std::make_shared<OpDesc>("add", "Fool");
  AttrUtils::SetBool(add_op, "is_supported", false);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("default");
  auto add_node = graph->AddNode(add_op);
  auto add_gnode = NodeAdapter::Node2GNode(add_node);

  bool is_support = false;
  AscendString unsupported_reason;
  EXPECT_NE(GeUtils::CheckNodeSupportOnAicore(add_gnode, is_support, unsupported_reason), SUCCESS);
  EXPECT_TRUE(!is_support);
  EXPECT_STREQ(unsupported_reason.GetString(), "Can not get op info by op type Fool");
}

TEST_F(UtestGeUtils, InferShape_SUCCESS) {
  auto compute_graph = gert::ShareGraph::AicoreGraph();
  auto graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);

  const auto stub_infer_func = [](Operator &op) {
    auto input_shape = op.GetInputDesc(0).GetShape();
    TensorDesc output_desc = op.GetOutputDesc(0);
    output_desc.SetShape(input_shape);
    op.UpdateOutputDesc((int)0, output_desc);
    return GRAPH_SUCCESS;
  };
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto output_shape_before_infer = node->GetOpDesc()->GetOutputDesc(0).GetShape();
    node->GetOpDesc()->AddInferFunc(stub_infer_func);
  }

  std::vector<Shape> input_shapes = {Shape({1,2,3,4}), Shape({1,2,3,4})};
  EXPECT_EQ(GeUtils::InferShape(*graph, input_shapes), SUCCESS);
  auto add = compute_graph->FindFirstNodeMatchType(ADD);
  auto output_shape_after_infer = add->GetOpDesc()->GetOutputDesc(0).GetShape();
  EXPECT_EQ(output_shape_after_infer.ToString(), "1,2,3,4");
}

TEST_F(UtestGeUtils, InferShape_input_shape_count_not_match) {
  auto compute_graph = gert::ShareGraph::AicoreGraph();
  auto graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);

  std::vector<Shape> input_shapes = {Shape({1,2,3,4})};
  EXPECT_NE(GeUtils::InferShape(*graph, input_shapes), SUCCESS);
}

// Helper: build a simple replacement ComputeGraph:
//   Data(index=data_index, shape=data_shape, dtype=data_dtype) -> Relu
// All nodes get a stub infer func that propagates input[0] shape/dtype to output[0].
static ComputeGraphPtr BuildReplacementGraphWithRelu(int64_t data_index,
                                                     const GeShape &data_shape,
                                                     DataType data_dtype) {
  auto replacement_compute_graph = std::make_shared<ComputeGraph>("replacement");

  // Data node
  auto data_op = std::make_shared<OpDesc>("data_r", DATA);
  GeTensorDesc data_desc(data_shape, FORMAT_ND, data_dtype);
  data_op->AddInputDesc(data_desc);
  data_op->AddOutputDesc(data_desc);
  AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, data_index);
  auto data_node = replacement_compute_graph->AddNode(data_op);

  // Relu node
  auto relu_op = std::make_shared<OpDesc>("relu_r", "Relu");
  relu_op->AddInputDesc(GeTensorDesc(data_shape, FORMAT_ND, data_dtype));
  relu_op->AddOutputDesc(GeTensorDesc(data_shape, FORMAT_ND, data_dtype));
  auto stub_infer = [](Operator &op) {
    auto input_desc = op.GetInputDesc(0);
    auto output_desc = op.GetOutputDesc(0);
    output_desc.SetShape(input_desc.GetShape());
    output_desc.SetDataType(input_desc.GetDataType());
    op.UpdateOutputDesc((int)0, output_desc);
    return GRAPH_SUCCESS;
  };
  relu_op->AddInferFunc(stub_infer);
  auto relu_node = replacement_compute_graph->AddNode(relu_op);

  GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
  return replacement_compute_graph;
}

/**
 * target graph:  data1(shape={1,2,3}, DT_FLOAT16) -> add1 -> NetOutput
 *                data2(shape={1,2,3}, DT_FLOAT16) --^
 *
 * boundary input[0]: add1 input[0] (producer: data1, shape={1,2,3}, DT_FLOAT16)
 *
 * replacement: data_r(index=0, shape={-1}, DT_FLOAT32) -> relu_r
 *
 * After InferShape: relu_r input/output shape should become {1,2,3} with DT_FLOAT16
 * (shape/dtype/format propagated from boundary producer desc to replacement Data node)
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_BasicShapeDtypeInfer) {
  // Build target graph with known shapes for data nodes
  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  // Set concrete shapes on data1 so boundary provides a known shape
  auto data1 = target_compute_graph->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  GeTensorDesc data1_desc(GeShape({1, 2, 3}), FORMAT_ND, DT_FLOAT16);
  data1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({1, 2, 3}));
  data1->GetOpDesc()->MutableOutputDesc(0)->SetDataType(DT_FLOAT16);
  data1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_ND);

  auto add1 = target_compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  // Build replacement graph: data_r(index=0, shape={-1}, DT_FLOAT32) -> relu_r
  auto replacement_compute_graph = BuildReplacementGraphWithRelu(0, GeShape({-1}), DT_FLOAT);
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // Build SubgraphBoundary: boundary input[0] = add1 input[0] (producer is data1)
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(add1), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // Verify relu_r output shape and dtype were inferred from data1's output desc
  auto relu_r = replacement_compute_graph->FindNode("relu_r");
  ASSERT_NE(relu_r, nullptr);
  const auto output_shape = relu_r->GetOpDesc()->GetOutputDesc(0).GetShape();
  EXPECT_EQ(output_shape.GetDimNum(), 3U);
  EXPECT_EQ(output_shape.GetDim(0), 1);
  EXPECT_EQ(output_shape.GetDim(1), 2);
  EXPECT_EQ(output_shape.GetDim(2), 3);
  EXPECT_EQ(relu_r->GetOpDesc()->GetOutputDesc(0).GetDataType(), DT_FLOAT16);
}

/**
 * target graph:  const1(weight={4,5}, DT_INT64, shape={2}) -> consumer1
 *
 * boundary input[0]: consumer1 input[0] (producer: const1)
 *
 * replacement: Data(index=0, DT_INT64, shape={2}) -> ValueDepOp -> output(shape={-1,-1})
 * ValueDepOp's InferFunc reads GetInputConstData(op, 0) and uses the values as output dims.
 *
 * After InferShape: ValueDepOp output shape should be {4, 5}
 * (const weight propagated via ATTR_NAME_VALUE to consumer input desc,
 *  then correctly read by GetInputConstData in InferFunc)
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_ConstProducerPropagatesValue) {
  // Build target graph: Const(weight={4,5}) -> consumer
  auto target_compute_graph = std::make_shared<ComputeGraph>("target_const");
  GeTensorDesc const_desc(GeShape({2}), FORMAT_ND, DT_INT64);
  auto const_op = std::make_shared<OpDesc>("const1", CONSTANT);
  const_op->AddOutputDesc(const_desc);
  auto const_node = target_compute_graph->AddNode(const_op);
  // Set const weight: int64 tensor {4, 5}
  std::vector<int64_t> weight_vals = {4L, 5L};
  auto weight_tensor = std::make_shared<GeTensor>(
      const_desc, reinterpret_cast<const uint8_t *>(weight_vals.data()), weight_vals.size() * sizeof(int64_t));
  ASSERT_EQ(OpDescUtils::SetWeights(*const_node, {weight_tensor}), GRAPH_SUCCESS);

  auto consumer_op = std::make_shared<OpDesc>("consumer1", "Consumer");
  consumer_op->AddInputDesc(const_desc);
  consumer_op->AddOutputDesc(GeTensorDesc(GeShape({-1, -1}), FORMAT_ND, DT_FLOAT));
  auto consumer_node = target_compute_graph->AddNode(consumer_op);
  ASSERT_EQ(GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), consumer_node->GetInDataAnchor(0)), GRAPH_SUCCESS);

  // Build replacement graph: Data(index=0, DT_INT64) -> ValueDepOp -> output
  auto replacement_compute_graph = std::make_shared<ComputeGraph>("replacement_vdep");
  auto data_op = std::make_shared<OpDesc>("data_r", DATA);
  data_op->AddInputDesc(const_desc);
  data_op->AddOutputDesc(const_desc);
  AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, static_cast<int64_t>(0));
  auto data_node = replacement_compute_graph->AddNode(data_op);

  // ValueDepOp: reads input[0] const data values and uses them as output shape dims
  auto vdep_op = std::make_shared<OpDesc>("vdep", "VDep");
  vdep_op->AddInputDesc(const_desc);
  vdep_op->AddOutputDesc(GeTensorDesc(GeShape({-1, -1}), FORMAT_ND, DT_FLOAT));
  vdep_op->AddInferFunc([](Operator &op) {
    const auto *const_data = OpDescUtils::GetInputConstData(op, 0U);
    if (const_data == nullptr) {
      return GRAPH_FAILED;
    }
    const auto *dims = reinterpret_cast<const int64_t *>(const_data->GetData().GetData());
    const size_t dim_count = const_data->GetData().GetSize() / sizeof(int64_t);
    auto out_desc = op.GetOutputDesc(0U);
    out_desc.SetShape(ge::Shape(std::vector<int64_t>(dims, dims + dim_count)));
    (void)op.UpdateOutputDesc((int)0, out_desc);
    return GRAPH_SUCCESS;
  });
  auto vdep_node = replacement_compute_graph->AddNode(vdep_op);
  ASSERT_EQ(GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), vdep_node->GetInDataAnchor(0)), GRAPH_SUCCESS);

  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // boundary input[0] = consumer1's input[0] (producer is const1)
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(consumer_node), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // Verify ValueDepOp output shape was inferred as {4, 5} via the const weight
  const auto output_shape = vdep_node->GetOpDesc()->GetOutputDesc(0).GetShape();
  EXPECT_EQ(output_shape.GetDimNum(), 2U);
  EXPECT_EQ(output_shape.GetDim(0), 4);
  EXPECT_EQ(output_shape.GetDim(1), 5);
}

/**
 * target graph:  data1(non-const) -> add1
 *
 * boundary input[0]: add1 input[0] (producer: data1, non-const)
 *
 * replacement: data_r(index=0) -> relu_r
 *
 * InferShape should succeed, and relu_r input[0] desc should NOT have ATTR_NAME_VALUE
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_NonConstProducerNoValueSet) {
  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  auto add1 = target_compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  auto replacement_compute_graph = BuildReplacementGraphWithRelu(0, GeShape({-1, -1, -1}), DT_FLOAT);
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // boundary input[0] = add1 input[0] (producer is data1, non-const)
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(add1), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  EXPECT_EQ(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);

  // Verify ATTR_NAME_VALUE was NOT set on relu_r input[0] desc
  auto relu_r = replacement_compute_graph->FindNode("relu_r");
  ASSERT_NE(relu_r, nullptr);
  ConstGeTensorPtr value_tensor;
  EXPECT_FALSE(AttrUtils::GetTensor(relu_r->GetOpDesc()->MutableInputDesc(0), ATTR_NAME_VALUE, value_tensor));
}

/**
 * boundary has 1 input (index=0), but replacement has 2 Data nodes (index=0 and index=1).
 * RefreshReplacementInputDescs will fail when it tries to look up index=1 in the boundary map.
 */
TEST_F(UtestGeUtils, InferShapeFromBoundary_BoundaryInputCountMismatch) {
  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  auto add1 = target_compute_graph->FindNode("add1");
  ASSERT_NE(add1, nullptr);

  // Build replacement graph with 2 Data nodes (index=0 and index=1) -> add_r -> NetOutput
  auto replacement_compute_graph = std::make_shared<ComputeGraph>("replacement_mismatch");
  auto data_op0 = std::make_shared<OpDesc>("data_r0", DATA);
  GeTensorDesc desc0(GeShape({-1}), FORMAT_ND, DT_FLOAT);
  data_op0->AddInputDesc(desc0);
  data_op0->AddOutputDesc(desc0);
  AttrUtils::SetInt(data_op0, ATTR_NAME_INDEX, static_cast<int64_t>(0));
  auto data_node0 = replacement_compute_graph->AddNode(data_op0);

  auto data_op1 = std::make_shared<OpDesc>("data_r1", DATA);
  GeTensorDesc desc1(GeShape({-1}), FORMAT_ND, DT_FLOAT);
  data_op1->AddInputDesc(desc1);
  data_op1->AddOutputDesc(desc1);
  AttrUtils::SetInt(data_op1, ATTR_NAME_INDEX, static_cast<int64_t>(1));
  auto data_node1 = replacement_compute_graph->AddNode(data_op1);

  auto add_op = std::make_shared<OpDesc>("add_r", ADD);
  add_op->AddInputDesc(desc0);
  add_op->AddInputDesc(desc1);
  add_op->AddOutputDesc(desc0);
  auto add_r_node = replacement_compute_graph->AddNode(add_op);

  GraphUtils::AddEdge(data_node0->GetOutDataAnchor(0), add_r_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), add_r_node->GetInDataAnchor(1));
  auto replacement_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(replacement_compute_graph);

  // boundary has only 1 input (index=0); replacement needs index=0 and index=1
  fusion::SubgraphBoundary boundary;
  fusion::SubgraphInput subgraph_input;
  ASSERT_EQ(subgraph_input.AddInput({NodeAdapter::Node2GNode(add1), 0}), SUCCESS);
  ASSERT_EQ(boundary.AddInput(0, subgraph_input), SUCCESS);

  EXPECT_NE(GeUtils::InferShape(*replacement_graph, boundary), SUCCESS);
}
}  // namespace ge

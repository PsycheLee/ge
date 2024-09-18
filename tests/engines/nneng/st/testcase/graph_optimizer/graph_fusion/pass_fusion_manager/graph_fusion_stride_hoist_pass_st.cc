/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "fe_llt_utils.h"

#define protected public
#define private public

#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/stride_hoist_pass.h"
#include "pass_manager.h"
#include "graph/compute_graph.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/fusion_common/fusion_pass_manager.h"
#include "graph_optimizer/node_optimizer/split_n_optimizer.h"

#undef protected
#undef private

using namespace testing;
using namespace ge;
using namespace fe;

namespace fe
{

class NODE_OPTIMIZER_ST : public testing::Test
{
public:
    ComputeGraphPtr graph;

protected:
    void SetUp()
    {
        setenv("DUMP_GE_GRAPH", "2", 2);
    }

    void TearDown()
    {
        unsetenv("DUMP_GE_GRAPH");
    }
};

TEST_F(NODE_OPTIMIZER_ST, stride_hoist_pass_quant_success)
{
    graph = std::make_shared<ComputeGraph>("TestGraph");
    std::string load_path(GetCodeDir() + "/tests/engines/nneng/st/testcase/graph_optimizer/graph_fusion/pass_fusion_manager/ge_proto_00015_OptimizeQuantGraph_FeGraphFusionAfter.txt");
    bool state = GraphUtils::LoadGEGraph(load_path.c_str(), *graph);
    if (state) {
        std::cout << "========== Load Graph Success! ==========\n";
    }
    
    fe::StrideHoistingPass pass;
    vector<fe::GraphPass *> passes = {&pass};
    fe::Status status = fe::PassManager::Run(*graph, passes);
    EXPECT_EQ(fe::SUCCESS, status);
}

TEST_F(NODE_OPTIMIZER_ST, stride_hoist_pass_no_quant_success)
{
    graph = std::make_shared<ComputeGraph>("TestGraph");
    std::string load_path(GetCodeDir() + "/tests/engines/nneng/st/testcase/graph_optimizer/graph_fusion/pass_fusion_manager/ge_proto_00017_OptimizeOriginalGraph_FeGraphFusionAfter.txt");
    bool state = GraphUtils::LoadGEGraph(load_path.c_str(), *graph);
    if (state) {
        std::cout << "========== Load Graph Success! ==========\n";
    }
    
    fe::StrideHoistingPass pass;
    vector<fe::GraphPass *> passes = {&pass};
    fe::Status status = fe::PassManager::Run(*graph, passes);
    
    EXPECT_EQ(fe::SUCCESS, status);
}

TEST_F(NODE_OPTIMIZER_ST, stride_hoist_pass_conv_quant_success)
{
    graph = std::make_shared<ComputeGraph>("TestGraph");
    std::string load_path(GetCodeDir() + "/tests/engines/nneng/st/testcase/graph_optimizer/graph_fusion/pass_fusion_manager/ge_proto_00015_OptimizeQuantGraph_FeGraphFusionAfter.txt");
    bool state = GraphUtils::LoadGEGraph(load_path.c_str(), *graph);
    if (state) {
        std::cout << "========== Load Graph Success! ==========\n";
    }
    
    ge::NodePtr node = graph->FindNode("res3a_branch2c");
    ge::OpDescPtr op_desc = node->GetOpDesc();
    vector<int64_t> strides;
    ge::AttrUtils::GetListInt(op_desc, "strides", strides);
    strides[2] = 2;
    strides[3] = 2;
    ge::AttrUtils::SetListInt(op_desc, "strides", strides);

    fe::StrideHoistingPass pass;
    vector<fe::GraphPass *> passes = {&pass};
    fe::Status status = fe::PassManager::Run(*graph, passes);
    EXPECT_EQ(fe::SUCCESS, status);
    ge::AttrUtils::GetListInt(op_desc, "strides", strides);
    EXPECT_EQ(strides, (vector<int64_t>{1,1,1,1}));
    node = graph->FindNode("res3a_branch2b");
    op_desc = node->GetOpDesc();
    ge::AttrUtils::GetListInt(op_desc, "strides", strides);
    EXPECT_EQ(strides, (vector<int64_t>{1,1,2,2}));
}

TEST_F(NODE_OPTIMIZER_ST, stride_hoist_pass_conv_no_quant_success)
{
    graph = std::make_shared<ComputeGraph>("TestGraph");
    std::string load_path(GetCodeDir() + "/tests/engines/nneng/st/testcase/graph_optimizer/graph_fusion/pass_fusion_manager/ge_proto_00017_OptimizeOriginalGraph_FeGraphFusionAfter.txt");
    bool state = GraphUtils::LoadGEGraph(load_path.c_str(), *graph);
    if (state) {
        std::cout << "========== Load Graph Success! ==========\n";
    }

    ge::NodePtr node = graph->FindNode("res3a_branch2c");
    ge::OpDescPtr op_desc= node->GetOpDesc();
    vector<int64_t> strides;
    ge::AttrUtils::GetListInt(op_desc, "strides", strides);
    strides[2] = 2;
    strides[3] = 2;
    ge::AttrUtils::SetListInt(op_desc, "strides", strides);
    
    fe::StrideHoistingPass pass;
    vector<fe::GraphPass *> passes = {&pass};
    fe::Status status = fe::PassManager::Run(*graph, passes);
    EXPECT_EQ(fe::SUCCESS, status);
    ge::AttrUtils::GetListInt(op_desc, "strides", strides);
    EXPECT_EQ(strides, (vector<int64_t>{1,1,1,1}));
    node = graph->FindNode("res3a_branch2b");
    op_desc = node->GetOpDesc();
    ge::AttrUtils::GetListInt(op_desc, "strides", strides);
    EXPECT_EQ(strides, (vector<int64_t>{1,1,2,2}));
}

void CreateGraph(ge::ComputeGraphPtr &graph, ge::NodePtr &node, string next_op_type) {
  graph = std::make_shared<ComputeGraph>("TestGraph");

  vector<int64_t> dims{1, 2, 3, 4};
  ge::GeShape shape(dims);

  ge::GeTensorDesc tensor(shape);
  ge::OpDescPtr op = std::make_shared<OpDesc>("test", "Test");
  op->AddInputDesc(tensor);
  op->AddOutputDesc(tensor);

  ge::OpDescPtr next_op = std::make_shared<OpDesc>("next", next_op_type);
  next_op->AddInputDesc(tensor);

  node = graph->AddNode(op);
  auto next_node = graph->AddNode(next_op);

  ge::GraphUtils::AddEdge(node->GetOutDataAnchor(0), next_node->GetInDataAnchor(0));
}

TEST_F(NODE_OPTIMIZER_ST, coverage_01) {
  SplitNOptimizer so;
  ge::ComputeGraphPtr test_graph;
  ge::NodePtr node;

  CreateGraph(test_graph, node, "NetOutput");
  EXPECT_EQ(so.OutputCheck(node), false);
}

TEST_F(NODE_OPTIMIZER_ST, coverage_02) {
  SplitNOptimizer so;
  ge::ComputeGraphPtr test_graph;

  ge::NodePtr node;
  CreateGraph(test_graph, node, "Sub");
  EXPECT_EQ(so.OutputCheck(node), false);
}

TEST_F(NODE_OPTIMIZER_ST, coverage_03) {
  SplitNOptimizer so;
  ge::ComputeGraphPtr test_graph;

  ge::NodePtr node;
  CreateGraph(test_graph, node, "Sub");
  for (auto next_node : test_graph->GetDirectNode()) {
    if (next_node->GetName() == "next") {
      (void)ge::AttrUtils::SetInt(next_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);
    }
  }
  EXPECT_EQ(so.OutputCheck(node), true);
}
/*
 *              lrelu
 *            /   /
 *      conv2d  /
 *        |    /
 *     eltwise
 *        |
 *      lrelu
 *        / \
 *   quant1  quant2
 *    \          \
 *    conv2d1     conv2d2
 *
 *    quant1 and quant2 are same output of lrelu, when the pass effective, we need also change the input shape and
 *    outout shape of quant2 and conv2d2, in same time, the stride of conv2d2 also need been changed
 */
TEST_F(NODE_OPTIMIZER_ST, FusionEltwiseCaseMultiOut)
{
  graph = std::make_shared<ComputeGraph>("TestGraph");
  PatternFusionBasePass::Mapping mapping;
  std::shared_ptr<FusionPattern::OpDesc> op_desc1 = std::make_shared<FusionPattern::OpDesc>();
  OpDescPtr elt_node = std::make_shared<OpDesc>("res2c", "Eltwise");
  vector<int64_t> dims{8, 256, 56, 56};
  vector<int64_t> dims1{8, 128, 28, 28};
  ge::GeShape shape(dims);
  ge::GeShape shape1(dims1);
  ge::GeTensorDesc tensor(shape, ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor.SetOriginFormat(ge::FORMAT_NCHW);
  ge::GeTensorDesc conv_out_tensor(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor.SetOriginShape(GeShape({128, 256, 1, 1}));
  conv_out_tensor.SetOriginShape(shape);
  conv_out_tensor.SetOriginFormat(ge::FORMAT_NCHW);
  elt_node->AddInputDesc(tensor);
  elt_node->AddInputDesc(tensor);
  elt_node->AddOutputDesc(tensor);

  op_desc1->id = "Eltwise";
  NodePtr node1 = graph->AddNode(elt_node);
  mapping[op_desc1] = vector<ge::NodePtr>{node1};

  std::shared_ptr<FusionPattern::OpDesc> op_desc2 = std::make_shared<FusionPattern::OpDesc>();
  op_desc2->id = "LRelu";
  OpDescPtr relu_node = std::make_shared<OpDesc>("res2c_relu", "LeakyRelu");
  relu_node->AddInputDesc(tensor);
  relu_node->AddOutputDesc(tensor);
  NodePtr node2 = graph->AddNode(relu_node);
  mapping[op_desc2] = vector<ge::NodePtr>{node2};

  std::shared_ptr<FusionPattern::OpDesc> op_desc3 = std::make_shared<FusionPattern::OpDesc>();
  op_desc3->id = "Quant";
  OpDescPtr quant_node = std::make_shared<OpDesc>("res3a_1", "AscendQuant");
  quant_node->AddInputDesc(tensor);
  quant_node->AddOutputDesc(tensor);
  NodePtr node3 = graph->AddNode(quant_node);
  mapping[op_desc3] = vector<ge::NodePtr>{node3};

  OpDescPtr quant2_node = std::make_shared<OpDesc>("res3a_2", "AscendQuant");
  quant2_node->AddInputDesc(tensor);
  quant2_node->AddOutputDesc(tensor);
  NodePtr node4 = graph->AddNode(quant2_node);

  OpDescPtr conv2d_node1 = std::make_shared<OpDesc>("conv2d_1", "Conv2D");
  conv2d_node1->AddInputDesc(tensor);
  conv2d_node1->AddInputDesc(tensor);
  conv2d_node1->AddOutputDesc(conv_out_tensor);
  NodePtr node5 = graph->AddNode(conv2d_node1);

  vector<int64_t> strides{1,1,2,2};
  vector<int64_t> pads{0,0,0,0};
  vector<int64_t> dilations{1,1,1,1};

  ge::AttrUtils::SetListInt(conv2d_node1, "strides", strides);
  ge::AttrUtils::SetListInt(conv2d_node1, "pads", pads);
  ge::AttrUtils::SetListInt(conv2d_node1, "dilations", dilations);

  OpDescPtr conv2d_node2 = std::make_shared<OpDesc>("conv2d_2", "Conv2D");
  ge::AttrUtils::SetListInt(conv2d_node2, "strides", strides);
  ge::AttrUtils::SetListInt(conv2d_node2, "pads", pads);
  ge::AttrUtils::SetListInt(conv2d_node2, "dilations", dilations);

  conv2d_node2->AddInputDesc(tensor);
  conv2d_node2->AddInputDesc(tensor);
  conv2d_node2->AddOutputDesc(conv_out_tensor);
  NodePtr node6 = graph->AddNode(conv2d_node2);

  OpDescPtr lrelu_node = std::make_shared<OpDesc>("lrelu_node", "LeakyRelu");
  lrelu_node->AddInputDesc(tensor);
  ge::GeTensorDesc tensor7(shape, ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor7.SetOriginShape(GeShape({8, 64, 56, 56}));
  tensor7.SetOriginFormat(ge::FORMAT_NCHW);
  lrelu_node->AddOutputDesc(tensor7);
  NodePtr node7 = graph->AddNode(lrelu_node);

  OpDescPtr conv2d_node3 = std::make_shared<OpDesc>("conv2d_node3", "Conv2D");
  ge::AttrUtils::SetListInt(conv2d_node3, "strides", {1,1,1,1});
  ge::AttrUtils::SetListInt(conv2d_node3, "pads", {1,1,1,1});
  ge::AttrUtils::SetListInt(conv2d_node3, "dilations", dilations);

  conv2d_node3->AddInputDesc(tensor);
  ge::GeTensorDesc tensor1(shape, ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor1.SetOriginFormat(ge::FORMAT_NCHW);
  tensor1.SetOriginShape(GeShape({128, 256, 3, 3}));
  conv2d_node3->AddInputDesc(tensor1);
  conv2d_node3->AddOutputDesc(conv_out_tensor);
  NodePtr node8 = graph->AddNode(conv2d_node3);

  ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(0), node2->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node2->GetOutDataAnchor(0), node3->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node2->GetOutDataAnchor(0), node4->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node3->GetOutDataAnchor(0), node5->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node4->GetOutDataAnchor(0), node6->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node7->GetOutDataAnchor(0), node1->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node8->GetOutDataAnchor(0), node1->GetInDataAnchor(1));
  ge::GraphUtils::AddEdge(node7->GetOutDataAnchor(0), node8->GetInDataAnchor(0));

  fe::StrideHoistingPass pass;
  Status status = pass.FusionEltwiseCase(*graph, mapping);

  auto conv2d_2_node = graph->FindNode("conv2d_2");
  (void)ge::AttrUtils::GetListInt(conv2d_2_node->GetOpDesc(), "strides", strides);
  EXPECT_EQ(1, strides[2]);
  EXPECT_EQ(1, strides[3]);
  EXPECT_EQ(conv2d_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[0], 8);
  EXPECT_EQ(conv2d_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[1], 256);
  EXPECT_EQ(conv2d_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[2], 28);
  EXPECT_EQ(conv2d_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[3], 28);
  auto res3a_2_node = graph->FindNode("res3a_2");
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[0], 8);
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[1], 256);
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[2], 28);
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetInputDescPtr(0)->GetShape().GetDims()[3], 28);

  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetOutputDescPtr(0)->GetShape().GetDims()[0], 8);
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetOutputDescPtr(0)->GetShape().GetDims()[1], 256);
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetOutputDescPtr(0)->GetShape().GetDims()[2], 28);
  EXPECT_EQ(res3a_2_node->GetOpDesc()->GetOutputDescPtr(0)->GetShape().GetDims()[3], 28);
}

TEST_F(NODE_OPTIMIZER_ST, coverage_04) {
  SplitNOptimizer so;
  ge::ComputeGraphPtr test_graph;

  ge::NodePtr node;
  CreateGraph(test_graph, node, "Sub");
  for (auto next_node : test_graph->GetDirectNode()) {
    if (next_node->GetName() == "next") {
      (void)ge::AttrUtils::SetInt(next_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);
      string fusion_virtual_op ="1";
      (void)ge::AttrUtils::SetStr(next_node->GetOpDesc(), ge::ATTR_NAME_FUSION_VIRTUAL_OP, fusion_virtual_op);
    }
  }
  EXPECT_EQ(so.OutputCheck(node), false);
}

TEST_F(NODE_OPTIMIZER_ST, coverage_05) {
  SplitNOptimizer so;
  ge::ComputeGraphPtr test_graph;

  ge::NodePtr node;
  CreateGraph(test_graph, node, "Sub");
  for (auto next_node : test_graph->GetDirectNode()) {
    if (next_node->GetName() == "next") {
      (void)ge::AttrUtils::SetInt(next_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);

      (void)ge::AttrUtils::SetBool(next_node->GetOpDesc(), ge::ATTR_NAME_CONTINUOUS_INPUT, true);
    }
  }
  EXPECT_EQ(so.OutputCheck(node), false);
}

TEST_F(NODE_OPTIMIZER_ST, coverage_06) {
  SplitNOptimizer so;
  ge::ComputeGraphPtr test_graph;

  ge::NodePtr node;
  CreateGraph(test_graph, node, "Sub");
  for (auto next_node : test_graph->GetDirectNode()) {
    if (next_node->GetName() == "next") {
      (void)ge::AttrUtils::SetInt(next_node->GetOpDesc(), ge::ATTR_NAME_IMPLY_TYPE, 1);

      vector<int64_t> output_index = {1,2};
      (void)ge::AttrUtils::SetListInt(next_node->GetOpDesc(), ge::ATOMIC_ATTR_OUTPUT_INDEX, output_index);
    }
  }
  EXPECT_EQ(so.OutputCheck(node), false);
}
} // namespace fe

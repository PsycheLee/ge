/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "ge_graph_dsl/graph_dsl.h"
#define private public
#include "graph/passes/feature/super_kernel_pass.h"
#undef private
#include "graph_builder_utils.h"
#include "utils/op_desc_utils.h"

namespace ge {
namespace {
const std::string super_scope_key = "_super_kernel_scope";
class SuperKernelPassTest : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}

  ComputeGraphPtr BuildGraph() {
    auto builder = ut::GraphBuilder("test");
    auto data = builder.AddNode("data", DATA, 0, 1);
    auto transdata1 = builder.AddNode("transdata1", TRANSDATA, 1, 1);
    auto transdata2 = builder.AddNode("transdata2", TRANSDATA, 1, 1);
    auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
    // set transdata1 format&shape
    auto transdata1_input_desc = transdata1->GetOpDesc()->MutableInputDesc(0);
    transdata1_input_desc->SetFormat(FORMAT_FRACTAL_Z);  //src format
    transdata1_input_desc->SetShape(GeShape({1, 1, 16, 16})); //src shape
    transdata1_input_desc->SetOriginFormat(FORMAT_NCHW); // src origin format
    transdata1_input_desc->SetOriginShape(GeShape({16, 1})); // src orgin shape
    auto transdata1_output_desc = transdata1->GetOpDesc()->MutableOutputDesc(0);
    transdata1_output_desc->SetFormat(FORMAT_NCHW);
    transdata1_output_desc->SetShape(GeShape({1, 16, 1, 1}));
    transdata1_output_desc->SetOriginFormat(FORMAT_NCHW);
    transdata1_output_desc->SetOriginShape(GeShape({16, 1}));

    auto transdata2_input_desc = transdata2->GetOpDesc()->MutableInputDesc(0);
    transdata2_input_desc->SetFormat(FORMAT_NCHW);
    transdata2_input_desc->SetShape(GeShape({16, 1, 1, 1}));
    transdata2_input_desc->SetOriginFormat(FORMAT_NCHW);
    transdata2_input_desc->SetOriginShape(GeShape({16, 1, 1, 1}));
    auto transdata2_output_desc = transdata2->GetOpDesc()->MutableOutputDesc(0);
    transdata2_output_desc->SetFormat(FORMAT_FRACTAL_Z); // dst format
    transdata2_output_desc->SetShape(GeShape({1, 1, 16, 16})); // dst shape
    transdata2_output_desc->SetOriginFormat(FORMAT_NCHW); // dst origin format
    transdata2_output_desc->SetOriginShape(GeShape({16, 1, 1, 1})); //dst origin shape, only orgin shape not symmetry

    builder.AddDataEdge(data, 0, transdata1, 0);
    builder.AddDataEdge(transdata1, 0, transdata2, 0);
    builder.AddDataEdge(transdata2, 0, netoutput, 0);

    AttrUtils::SetStr(transdata1->GetOpDesc(), super_scope_key, "scope_1");
    AttrUtils::SetStr(transdata2->GetOpDesc(), super_scope_key, "scope_1");
    return builder.GetGraph();
  }

};
}  // namespace

TEST_F(SuperKernelPassTest, super_kernel_pass_run_success) {
  auto graph = BuildGraph();
  SuperKernelPass super_kernel_pass;
  Status ret = super_kernel_pass.Run(graph);
  EXPECT_EQ(ret, SUCCESS);
  NodePtr sk_node;
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == "SuperKernel") {
      sk_node = node;
    }
  }
  EXPECT_NE(sk_node, nullptr);
  ComputeGraphPtr sub_graph;
  sub_graph = sk_node->GetOpDesc()->TryGetExtAttr("_sk_sub_graph", sub_graph);
  EXPECT_NE(sub_graph, nullptr);
  EXPECT_TRUE(sub_graph->GetDirectNodesSize() == 4);
}

TEST_F(SuperKernelPassTest, super_kernel_pass_run_stream_id_not_equal) {
  auto graph = BuildGraph();
  auto trans1_node = graph->FindNode("transdata1");
  EXPECT_NE(trans1_node, nullptr);
  trans1_node->GetOpDesc()->SetStreamId(0);
  auto trans2_node = graph->FindNode("transdata2");
  EXPECT_NE(trans2_node, nullptr);
  trans2_node->GetOpDesc()->SetStreamId(1);
  SuperKernelPass super_kernel_pass;
  Status ret = super_kernel_pass.Run(graph);
  EXPECT_EQ(ret, SUCCESS);
  NodePtr sk_node;
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == "SuperKernel") {
      sk_node = node;
    }
  }
  EXPECT_EQ(sk_node, nullptr);
  ComputeGraphPtr sub_graph;
}

TEST_F(SuperKernelPassTest, super_kernel_pass_multi_scope) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("data1", DATA)->EDGE(0, 0)->NODE("trans1", TRANSDATA)->EDGE(0, 0)->NODE("reshape", RESHAPE)
              ->EDGE(0, 0)->NODE("trans2", TRANSDATA)->EDGE(0, 0)->NODE("trans3", TRANSDATA)->EDGE(0, 0)->
              EDGE(0, 0)->NODE("trans4", TRANSDATA)->EDGE(0, 0)->NODE("net_output", NETOUTPUT));
    CHAIN(NODE("const1", CONSTANT)->EDGE(0, 1)->NODE("reshape", RESHAPE));
  };
  auto compute_graph = ToComputeGraph(g1);
  compute_graph->TopologicalSorting();
  auto trans1_node = compute_graph->FindNode("trans1");
  auto reshape_node = compute_graph->FindNode("reshape");
  auto trans2_node = compute_graph->FindNode("trans2");
  auto trans3_node = compute_graph->FindNode("trans3");
  auto trans4_node = compute_graph->FindNode("trans4");

  AttrUtils::SetStr(trans1_node->GetOpDesc(), super_scope_key, "scope_1");

  SuperKernelPass super_kernel_pass;
  Status ret = super_kernel_pass.Run(compute_graph);
  EXPECT_NE(ret, SUCCESS);

  AttrUtils::SetStr(trans2_node->GetOpDesc(), super_scope_key, "scope_1");
  ret = super_kernel_pass.Run(compute_graph);
  EXPECT_EQ(ret, SUCCESS);
  NodePtr sk_node;
  for (auto &node : compute_graph->GetDirectNode()) {
    if (node->GetType() == "SuperKernel") {
      sk_node = node;
    }
  }
  EXPECT_EQ(sk_node, nullptr);

  AttrUtils::SetStr(reshape_node->GetOpDesc(), super_scope_key, "scope_1");
  AttrUtils::SetStr(trans3_node->GetOpDesc(), super_scope_key, "scope_2");
  AttrUtils::SetStr(trans4_node->GetOpDesc(), super_scope_key, "scope_2");
  ret = super_kernel_pass.Run(compute_graph);
  size_t super_cnt = 0;
  for (auto &node : compute_graph->GetDirectNode()) {
    if (node->GetType() == "SuperKernel") {
      sk_node = node;
      ++super_cnt;
    }
  }
  EXPECT_EQ(super_cnt, 2);
  EXPECT_NE(sk_node, nullptr);
  ComputeGraphPtr sub_graph;
  sub_graph = sk_node->GetOpDesc()->TryGetExtAttr("_sk_sub_graph", sub_graph);
  EXPECT_NE(sub_graph, nullptr);
}

} // namespace ge

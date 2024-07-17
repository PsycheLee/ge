/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "graph/utils/graph_utils.h"
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "common/bg_test.h"

#include "framework/common/types.h"
#include "core/builder/graph_node.h"
#include "lowering/graph_converter.h"
#include "op_impl/less_important_op_impl.h"

using namespace ge;
namespace gert {
namespace {
struct NodeFrame {
  explicit NodeFrame(const ge::FastNode *const node) {
    num_all_inputs = node->GetAllInNodes().size();
    num_all_outputs = node->GetAllOutNodes().size();
  }
  size_t num_all_inputs;
  size_t num_all_outputs;
};

const auto kIsZeroInDegree = [](const ge::FastNode *const n) {
  auto op_type = n->GetTypePtr();
  return (IsInnerDataType(op_type) || IsConstType(op_type));
};
// anonymous function to determine weather branch node should be active by branch pivot
const auto kPivotGuard = [](const ge::FastNode *const n) {
  auto op_type = n->GetType();
  if (kIsZeroInDegree(n)) {
    return false;
  }
  const auto &in_nodes = n->GetAllInNodes();
  return std::all_of(in_nodes.begin(), in_nodes.end(), kIsZeroInDegree);
};

#define EXPECT_GRAPH_GUARDED_BY(G, P, D)                                       \
  do {                                                                         \
    for (auto &node : (G)->GetDirectNode()) {                                  \
      if (!kPivotGuard(node)) {                                                \
        continue;                                                              \
      }                                                                        \
      auto nodes = (P)->GetOutControlNodes();                                  \
      EXPECT_TRUE(std::find(nodes.begin(), nodes.end(), node) != nodes.end()); \
    }                                                                          \
                                                                               \
    auto nodes = (D)->GetInControlNodes();                                     \
    auto net_output = ge::ExecuteGraphUtils::FindFirstNodeMatchType((G), "InnerNetOutput");           \
    for (auto &node : net_output->GetAllInNodes()) {                           \
      EXPECT_TRUE(std::find(nodes.begin(), nodes.end(), node) != nodes.end()); \
    }                                                                          \
  } while (false)

#define EXPECT_NODE_ISOLATED(N)                     \
  do {                                              \
    EXPECT_TRUE((N)->GetInDataNodes().empty());     \
    EXPECT_TRUE((N)->GetInControlNodes().empty());  \
    EXPECT_TRUE((N)->GetOutDataNodes().empty());    \
    EXPECT_TRUE((N)->GetOutControlNodes().empty()); \
  } while (false)

}  // namespace

class ReadInWhileNodeUT : public bg::BgTest {};
TEST_F(ReadInWhileNodeUT, ReadInWhileNode) {
  auto main_graph = ShareGraph::WhileGraph();
  ASSERT_NE(main_graph, nullptr);
  auto while_node = main_graph->FindFirstNodeMatchType("While");
  ASSERT_NE(while_node, nullptr);

  MockLessImportantNodeConverter(main_graph, {ge::WHILE, ge::DATA, ge::NETOUTPUT});
  auto root_model = GeModelBuilder(main_graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();

  main_graph->TopologicalSorting();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
  auto lower_3stage_graph = GraphConverter()
                                .SetModelDescHolder(&model_desc_holder)
                                .ConvertComputeGraphToExecuteGraph(main_graph, global_data);
  ASSERT_NE(lower_3stage_graph, nullptr);
  auto lower_graph = ge::FastNodeUtils::GetSubgraphFromNode(
      ExecuteGraphUtils::FindFirstNodeMatchType(lower_3stage_graph.get(), "Main"), 0);
  ASSERT_NE(lower_graph, nullptr);
  auto lower_while_node = ExecuteGraphUtils::FindFirstNodeMatchType(lower_graph, "While");
  ASSERT_NE(lower_while_node, nullptr);

  auto subgraph_names = lower_while_node->GetOpDescBarePtr()->GetSubgraphInstanceNames();
  EXPECT_EQ(subgraph_names.size(), 2);

  NodeFrame node_frame(lower_while_node);
  GraphNode graph_node;
  EXPECT_EQ(GraphNode::ReadInNodeHasSubgraph(lower_while_node), ge::GRAPH_SUCCESS);
  EXPECT_NODE_ISOLATED(lower_while_node);

  auto control_frame_graph = lower_3stage_graph->GetSubGraph(subgraph_names[0]);
  auto body_graph = lower_3stage_graph->GetSubGraph(subgraph_names[1]);
  ASSERT_NE(control_frame_graph, nullptr);
  ASSERT_NE(body_graph, nullptr);

  auto enter = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_frame_graph, "Enter");
  auto exit = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_frame_graph, "Exit");
  EXPECT_EQ(enter->GetInControlNodes().size(), node_frame.num_all_inputs);
  EXPECT_EQ(exit->GetOutControlNodes().size(), node_frame.num_all_outputs);

  auto pivot = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_frame_graph, "BranchPivot");
  auto done = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_frame_graph, "BranchDone");
  ASSERT_NE(pivot, nullptr);
  ASSERT_NE(done, nullptr);
  EXPECT_GRAPH_GUARDED_BY(body_graph, pivot, done);

  auto wait_anyone = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_frame_graph, "WaitAnyone");
  auto in_nodes = wait_anyone->GetInControlNodes();
  EXPECT_TRUE(std::find(in_nodes.begin(), in_nodes.end(), done) != in_nodes.end());

  auto cond_call = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_frame_graph, "SubgraphCall");
  ASSERT_NE(cond_call, nullptr);

  EXPECT_EQ(GraphNode::ReadInNodeHasSubgraph(cond_call), ge::GRAPH_SUCCESS);
  EXPECT_NODE_ISOLATED(cond_call);

  auto cond_frame = lower_3stage_graph->GetSubGraph(cond_call->GetOpDescBarePtr()->GetSubgraphInstanceName(0));
  auto cond_graph = lower_3stage_graph->GetSubGraph(cond_call->GetOpDescBarePtr()->GetSubgraphInstanceName(1));
  ASSERT_NE(cond_frame, nullptr);
  ASSERT_NE(cond_graph, nullptr);
  pivot = ge::ExecuteGraphUtils::FindFirstNodeMatchType(cond_frame, "BranchPivot");
  done = ge::ExecuteGraphUtils::FindFirstNodeMatchType(cond_frame, "BranchDone");
  ASSERT_NE(pivot, nullptr);
  ASSERT_NE(done, nullptr);
  EXPECT_GRAPH_GUARDED_BY(cond_graph, pivot, done);
}
}  // namespace gert
/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_node.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/utils/fast_node_utils.h"
#include "common/checker.h"
#include "common/ge_inner_attrs.h"

namespace gert {
namespace {
bool IsZeroInDegree(const ge::FastNode *const n) {
  const auto op_type = n->GetTypePtr();
  return (IsInnerDataType(op_type) || IsConstType(op_type));
}

bool IsSrcZeroInDegree(const ge::FastEdge *const e) {
  if (e == nullptr) {
    return true;
  }
  return IsZeroInDegree(e->src);
}

// anonymous function to determine weather branch node should be active by branch pivot
bool IsGuardedByPivot(const ge::FastNode *const n) {
  if (IsZeroInDegree(n)) {
    return false;
  }
  const auto &in_data_edges = n->GetAllInDataEdgesRef();
  const auto &in_ctrl_edges = n->GetAllInControlEdgesRef();
  return std::all_of(in_data_edges.begin(), in_data_edges.end(), IsSrcZeroInDegree) &&
         std::all_of(in_ctrl_edges.begin(), in_ctrl_edges.end(), IsSrcZeroInDegree);
}

void RemoveAllEdges(const ge::FastNode *const node) {
  ge::FastNodeUtils::UnlinkAll(const_cast<ge::FastNode *>(node));
}

ge::graphStatus GuardGraphByPivotAndDone(ge::ExecuteGraph *const graph, ge::FastNode *pivot, ge::FastNode *done) {
  for (const auto body_node : graph->GetDirectNode()) {
    if (IsGuardedByPivot(body_node)) {
      GE_ASSERT_NOTNULL(graph->AddEdge(pivot, ge::kControlEdgeIndex, body_node, ge::kControlEdgeIndex));
    }
  }
  auto net_output = ge::ExecuteGraphUtils::FindFirstNodeMatchType(graph, "InnerNetOutput");
  GE_ASSERT_NOTNULL(net_output);
  for (const auto body_output : net_output->GetAllInNodes()) {
    GE_ASSERT_NOTNULL(graph->AddEdge(body_output, ge::kControlEdgeIndex,
                                     done, ge::kControlEdgeIndex));
  }
  for (const auto node : graph->GetDirectNode()) {
    // 除InnerNetOutput之外的所有叶子节点
    if ((node->GetAllOutNodes().empty()) && (node->GetType() != "InnerNetOutput")) {
      GELOGD("Link src node[%s] to dst node[%s]", node->GetNamePtr(), done->GetNamePtr());
      GE_ASSERT_NOTNULL(graph->AddEdge(node, ge::kControlEdgeIndex,
                                       done, ge::kControlEdgeIndex));
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReadInIfOrCase(const ge::FastNode *const node) {
  const auto root_graph = ge::ExecuteGraphUtils::FindRootGraph(node->GetExtendInfo()->GetOwnerGraphBarePtr());
  GE_ASSERT_NOTNULL(root_graph, "Root-graph of node %s not found", node->GetNamePtr());
  const auto cond_graph = ge::FastNodeUtils::GetSubgraphFromNode(node, 0U);
  GE_ASSERT_NOTNULL(cond_graph, "Subgraph of %s named %s not found", root_graph->GetName().c_str(), node->GetNamePtr());

  // full connect control edges between if/case and IO nodes
  const auto switch_notify = ge::ExecuteGraphUtils::FindFirstNodeMatchType(cond_graph, "SwitchNotify");
  GE_ASSERT_NOTNULL(switch_notify, "Key node SwitchNotify not found in cond graph of node %s", node->GetNamePtr());
  for (const auto in : node->GetAllInNodes()) {
    GE_ASSERT_NOTNULL(cond_graph->AddEdge(in, ge::kControlEdgeIndex, switch_notify, ge::kControlEdgeIndex));
  }
  const auto wait_anyone = ge::ExecuteGraphUtils::FindFirstNodeMatchType(cond_graph, "WaitAnyone");
  GE_ASSERT_NOTNULL(wait_anyone, "Key node WaitAnyone not found in cond graph of node %s", node->GetNamePtr());
  for (const auto out : node->GetAllOutNodes()) {
    GE_ASSERT_NOTNULL(cond_graph->AddEdge(wait_anyone, ge::kControlEdgeIndex, out, ge::kControlEdgeIndex));
  }

  // full connect control edges: BranchPivot --> BranchSubgraphNodes --> BranchDone
  for (const auto cond_node : cond_graph->GetDirectNode()) {
    const auto &op_type = cond_node->GetType();
    if ((op_type != "BranchPivot") && (op_type != "BranchDone")) {
      continue;
    }

    int32_t branch_index = -1;
    GE_ASSERT_TRUE(ge::AttrUtils::GetInt(cond_node->GetOpDescBarePtr(), ge::kRelativeBranch, branch_index),
                   "Failed to get attr 'branch' from node %s", cond_node->GetNamePtr());
    auto branch_graph = ge::FastNodeUtils::GetSubgraphFromNode(node, static_cast<uint32_t>(branch_index));
    GE_ASSERT_NOTNULL(branch_graph, "Failed to find branch graph for node %s, index %d", node->GetNamePtr(),
                      branch_index);

    if (op_type == "BranchDone") {
      auto net_output = ge::ExecuteGraphUtils::FindFirstNodeMatchType(branch_graph, "InnerNetOutput");
      GE_ASSERT_NOTNULL(net_output, "No InnerNetOutput node in subgraph %d from node %s", branch_index,
                        node->GetNamePtr());
      for (const auto in : net_output->GetAllInNodes()) {
        GE_ASSERT_NOTNULL(branch_graph->AddEdge(in, ge::kControlEdgeIndex, cond_node, ge::kControlEdgeIndex));
      }
      for (const auto tmp_node : branch_graph->GetDirectNode()) {
        // 除InnerNetOutput之外的所有叶子节点
        if (tmp_node->GetAllOutNodes().empty() && (tmp_node->GetType() != "InnerNetOutput")) {
          GELOGD("Link src node[%s] to dst node[%s]", tmp_node->GetNamePtr(), cond_node->GetNamePtr());
          GE_ASSERT_NOTNULL(branch_graph->AddEdge(tmp_node, ge::kControlEdgeIndex, cond_node, ge::kControlEdgeIndex));
        }
      }
    } else {  // BranchPivot
      for (const auto sub_n : branch_graph->GetDirectNode()) {
        if (IsGuardedByPivot(sub_n)) {
          GE_ASSERT_NOTNULL(branch_graph->AddEdge(cond_node, ge::kControlEdgeIndex, sub_n, ge::kControlEdgeIndex));
        }
      }
    }
  }
  RemoveAllEdges(node);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReadInWhile(const ge::FastNode *const node) {
  const auto root_graph = ge::ExecuteGraphUtils::FindRootGraph(node->GetExtendInfo()->GetOwnerGraphBarePtr());
  GE_ASSERT_NOTNULL(root_graph);

  const auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  const auto control_graph = root_graph->GetSubGraph(op_desc->GetSubgraphInstanceName(0U));
  GE_ASSERT_NOTNULL(control_graph);
  auto enter = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "Enter");
  GE_ASSERT_NOTNULL(enter);
  for (const auto in : node->GetAllInNodes()) {
    GE_ASSERT_NOTNULL(control_graph->AddEdge(in, ge::kControlEdgeIndex,
                                             enter, ge::kControlEdgeIndex));
  }
  auto exit = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "Exit");
  GE_ASSERT_NOTNULL(exit);
  for (const auto out : node->GetAllOutNodes()) {
    GE_ASSERT_NOTNULL(control_graph->AddEdge(exit, ge::kControlEdgeIndex,
                                             out, ge::kControlEdgeIndex));
  }

  auto wait_anyone = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "WaitAnyone");
  auto body_pivot = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "BranchPivot");
  auto body_done = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "BranchDone");
  GE_ASSERT_NOTNULL(wait_anyone);
  GE_ASSERT_NOTNULL(body_pivot);
  GE_ASSERT_NOTNULL(body_done);
  // Go to next iteration
  GE_ASSERT_NOTNULL(control_graph->AddEdge(body_done, ge::kControlEdgeIndex,
                                           wait_anyone, ge::kControlEdgeIndex));

  auto body_graph = root_graph->GetSubGraph(op_desc->GetSubgraphInstanceName(1U));
  GE_ASSERT_NOTNULL(body_graph);

  GE_ASSERT_GRAPH_SUCCESS(GuardGraphByPivotAndDone(body_graph, body_pivot, body_done));

  RemoveAllEdges(node);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReadInSubgraphCall(const ge::FastNode *const node) {
  const auto root_graph = ge::ExecuteGraphUtils::FindRootGraph(node->GetExtendInfo()->GetOwnerGraphBarePtr());
  GE_ASSERT_NOTNULL(root_graph);

  const auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  const auto control_graph = root_graph->GetSubGraph(op_desc->GetSubgraphInstanceName(0U));
  GE_ASSERT_NOTNULL(control_graph);
  auto pivot = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "BranchPivot");
  GE_ASSERT_NOTNULL(pivot);
  for (const auto in : node->GetAllInNodes()) {
    GE_ASSERT_NOTNULL(control_graph->AddEdge(in, ge::kControlEdgeIndex,
                                             pivot, ge::kControlEdgeIndex));
  }
  auto done = ge::ExecuteGraphUtils::FindFirstNodeMatchType(control_graph, "BranchDone");
  GE_ASSERT_NOTNULL(done);
  for (const auto out : node->GetAllOutNodes()) {
    GE_ASSERT_NOTNULL(control_graph->AddEdge(done, ge::kControlEdgeIndex,
                                             out, ge::kControlEdgeIndex));
  }

  auto body_graph = root_graph->GetSubGraph(op_desc->GetSubgraphInstanceName(1U));
  GE_ASSERT_NOTNULL(body_graph);

  GE_ASSERT_GRAPH_SUCCESS(GuardGraphByPivotAndDone(body_graph, pivot, done));

  RemoveAllEdges(node);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus GraphNode::ReadInNodeHasSubgraph(const ge::FastNode *const node) {
  if (IsIfOrCaseType(node->GetTypePtr())) {
    return ReadInIfOrCase(node);
  } else if (IsWhileType(node->GetTypePtr())) {
    return ReadInWhile(node);
  } else if (IsSubgraphCall(node->GetTypePtr())) {
    return ReadInSubgraphCall(node);
  }
  return ge::GRAPH_FAILED;
}
}  // namespace gert

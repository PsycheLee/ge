/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "redundant_control_edge_remove_pass.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "common/checker.h"

namespace ge {

namespace {

constexpr auto kOpTypeConst = "Const";
constexpr auto kOpTypeConstant = "Constant";

bool IsConstNode(const NodePtr &node) {
  return node->GetType() == kOpTypeConst || node->GetType() == kOpTypeConstant;
}

bool HasIncomingControlEdges(const NodePtr &node) {
  return node->GetInControlNodesSize() > 0U;
}

bool IsSingleReferenced(const NodePtr &node) {
  return node->GetOutDataNodesSize() == 1U;
}

bool HasMultipleInputs(const NodePtr &node) {
  return node->GetAllInDataAnchorsSize() >= 2U;
}

bool ShouldRemoveControlEdgeForConst(const NodePtr &node) {
  if (!IsConstNode(node)) {
    return false;
  }
  if (!HasIncomingControlEdges(node)) {
    return false;
  }
  if (!IsSingleReferenced(node)) {
    return false;
  }

  const auto &out_nodes = node->GetOutDataNodes();
  const auto &output_node = out_nodes.at(0);
  if (!HasMultipleInputs(output_node)) {
    return false;
  }

  GELOGD("Const node %s meets removal conditions: single output, output has %d inputs",
         node->GetNamePtr(), output_node->GetAllInDataAnchorsSize());
  return true;
}

graphStatus RemoveIncomingControlEdges(const NodePtr &node) {
  auto in_ctrl_nodes = node->GetInControlNodes();
  for (const auto &ctrl_node : in_ctrl_nodes) {
    auto ret = GraphUtils::RemoveEdge(ctrl_node->GetOutControlAnchor(), node->GetInControlAnchor());
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to remove control edge from %s to %s",
             ctrl_node->GetNamePtr(), node->GetNamePtr());
      return ret;
    }
    GELOGD("Removed control edge: %s -ctrl-> %s",
           ctrl_node->GetNamePtr(), node->GetNamePtr());
  }

  return GRAPH_SUCCESS;
}

}  // namespace

graphStatus RedundantControlEdgeRemovePass::Run(const ComputeGraphPtr &graph, bool &changed) const {
  GE_ASSERT_NOTNULL(graph);

  uint32_t removed_count = 0U;
  for (const auto &node: graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    if (ShouldRemoveControlEdgeForConst(node)) {
      auto ret = RemoveIncomingControlEdges(node);
      if (ret != GRAPH_SUCCESS) {
        GELOGW("Failed to remove control edges for node: %s", node->GetNamePtr());
        continue;
      }
      removed_count++;
    }
  }

  if (removed_count > 0U) {
    GELOGD("Removed control edges for %u const nodes", removed_count);
    changed = true;
  }

  return GRAPH_SUCCESS;
}

}  // namespace ge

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
  if (node == nullptr) {
    return false;
  }
  const auto &type = node->GetType();
  return type == kOpTypeConst || type == kOpTypeConstant;
}

bool HasIncomingControlEdges(const NodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  return node->GetInControlNodesSize() > 0;
}

bool IsSingleReferenced(const NodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  return node->GetOutDataNodesSize() == 1;
}

bool HasMultipleInputs(const NodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  return node->GetAllInDataAnchorsSize() >= 2;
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
  if (out_nodes.empty()) {
    return false;
  }

  const auto &output_node = out_nodes.at(0);
  if (!HasMultipleInputs(output_node)) {
    return false;
  }

  GELOGI("Const node %s meets removal conditions: single output, output has %d inputs",
         node->GetName().c_str(), output_node->GetAllInDataAnchorsSize());
  return true;
}

graphStatus RemoveIncomingControlEdges(const NodePtr &node) {
  if (node == nullptr) {
    return GRAPH_SUCCESS;
  }

  auto in_ctrl_nodes = node->GetInControlNodes();
  for (const auto &ctrl_node : in_ctrl_nodes) {
    auto ret = GraphUtils::RemoveEdge(ctrl_node->GetOutControlAnchor(), node->GetInControlAnchor());
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to remove control edge from %s to %s",
             ctrl_node->GetName().c_str(), node->GetName().c_str());
      return ret;
    }
    GELOGI("Removed control edge: %s -ctrl-> %s",
           ctrl_node->GetName().c_str(), node->GetName().c_str());
  }

  return GRAPH_SUCCESS;
}

}  // namespace

graphStatus RedundantControlEdgeRemovePass::Run(const ComputeGraphPtr &graph) const {
  if (graph == nullptr) {
    return GRAPH_SUCCESS;
  }

  bool changed = false;
  uint32_t removed_count = 0;

  for (const auto &node : graph->GetAllNodes()) {
    if (ShouldRemoveControlEdgeForConst(node)) {
      auto ret = RemoveIncomingControlEdges(node);
      if (ret != GRAPH_SUCCESS) {
        GELOGW("Failed to remove control edges for node: %s", node->GetName().c_str());
        continue;
      }
      changed = true;
      removed_count++;
    }
  }

  if (changed) {
    GELOGI("Removed control edges for %u const nodes, reordering graph", removed_count);
    auto ret = graph->TopologicalSorting();
    if (ret != GRAPH_SUCCESS) {
      GELOGE(ret, "Failed to reorder graph after removing control edges");
      return ret;
    }
  } else {
    GELOGD("No const nodes met the conditions for control edge removal");
  }

  return GRAPH_SUCCESS;
}

}  // namespace ge

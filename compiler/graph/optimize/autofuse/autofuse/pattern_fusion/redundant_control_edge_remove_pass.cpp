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
#include <algorithm>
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

// 检查是否只有单个数据输出引用
bool IsSingleReferenced(const NodePtr &node) {
  return node->GetOutDataNodesSize() == 1U;
}

// 移除单个 Const 节点的冗余控制边
graphStatus RemoveRedundantControlEdges(const NodePtr &const_node) {
  // 获取 Const 的唯一输出节点（IsSingleReferenced 已保证非空）
  const auto &out_nodes = const_node->GetOutDataNodes();
  const NodePtr &output_node = out_nodes.at(0);
  GE_ASSERT_NOTNULL(output_node);
  // 预先获取输出节点的所有数据输入节点，用于快速查找
  std::vector<NodePtr> output_input_nodes;
  for (const auto &node: output_node->GetInDataNodes()) {
    output_input_nodes.push_back(node);
  }

  for (const auto &ctrl_src_node: const_node->GetInControlNodes()) {
    // 只删除形成"环"的冗余控制边
    // 条件: ctrl_src_node -ctrl-> const_node -data-> output_node
    //       且 ctrl_src_node -data-> output_node
    auto it = std::find(output_input_nodes.begin(), output_input_nodes.end(), ctrl_src_node);
    if (it != output_input_nodes.end()) {
      auto ret = GraphUtils::RemoveEdge(ctrl_src_node->GetOutControlAnchor(),
                                        const_node->GetInControlAnchor());
      if (ret != GRAPH_SUCCESS) {
        GELOGW("Failed to remove control edge from %s to %s",
               ctrl_src_node->GetNamePtr(), const_node->GetNamePtr());
        return ret;
      }
      GELOGI("Removed redundant control edge: %s -ctrl-> %s (data edge exists: %s -data-> %s)",
             ctrl_src_node->GetNamePtr(), const_node->GetNamePtr(),
             ctrl_src_node->GetNamePtr(), output_node->GetNamePtr());
    }
  }

  return GRAPH_SUCCESS;
}
} // namespace

graphStatus RedundantControlEdgeRemovePass::Run(const ComputeGraphPtr &graph, bool &changed) const {
  GE_ASSERT_NOTNULL(graph);

  uint32_t processed_count = 0U;
  for (const auto &node: graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    // 只处理单引用且有入控制边的 Const 节点
    if (!IsConstNode(node) || !HasIncomingControlEdges(node) || !IsSingleReferenced(node)) {
      continue;
    }

    auto ret = RemoveRedundantControlEdges(node);
    if (ret != GRAPH_SUCCESS) {
      GELOGD("Failed to remove control edges for node: %s", node->GetNamePtr());
      continue;
    }
    processed_count++;
  }

  if (processed_count > 0U) {
    GELOGI("Removed redundant control edges for %u const nodes", processed_count);
    changed = true;
  }

  return GRAPH_SUCCESS;
}
} // namespace ge

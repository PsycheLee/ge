/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "asc_ir_lowerer.h"
#include "lowerings.h"
#include "compiler/graph/optimize/autofuse/utils/auto_fuse_config.h"
#include "compiler/graph/passes/standard_optimize/prune_pass.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/node_utils.h"

#include <inc/kernel.h>

namespace ge {
namespace {
bool IsNodeShouldPrune(const NodePtr &node) {
  if (!node->GetOutNodes().empty()) {
    return false;
  }
  if (OpTypeUtils::IsDataNode(node->GetType())) {
    GELOGI("Skip prune unused data %s", node->GetName().c_str());
    return false;
  }
  bool must_keep = false;
  if (AttrUtils::GetBool(node->GetOpDesc(), ATTR_NAME_SKIP_PRUNE_OPTIMIZE, must_keep) && must_keep) {
    GELOGI("Skip prune force keep node %s", node->GetName().c_str());
    return false;
  }
  return true;
}

graphStatus PruneUnusedNodesAfterLifting(const ge::ComputeGraphPtr &graph) {
  GE_ASSERT_NOTNULL(graph);
  std::set<NodePtr> seen_nodes;
  std::deque<NodePtr> nodes_to_remove;
  for (const NodePtr &node : graph->GetAllNodes()) {
    if (node->GetType() != "AscBackend") {
      continue;
    }
    if (node->GetOutNodes().empty()) {
      if (seen_nodes.insert(node).second) {
        nodes_to_remove.push_back(node);
      }
    } else {
      auto fuse_attrs = node->GetOpDesc()->GetOrCreateAttrsGroup<AutoFuseAttrs>();
      GE_ASSERT_NOTNULL(fuse_attrs, "Failed to get fuse attrs on asc backend node %s", node->GetName().c_str());
      GE_ASSERT_EQ(fuse_attrs->GetOriginOutputBuffers().size(), node->GetAllOutDataAnchors().size());
      for (auto &buffer : fuse_attrs->GetOriginOutputBuffers()) {
        if (buffer->GetOwnerNode()->GetOutNodes().empty() && seen_nodes.insert(buffer->GetOwnerNode()).second) {
          nodes_to_remove.push_back(buffer->GetOwnerNode());
        }
      }
    }
  }

  std::set<NodePtr> removed;
  while (!nodes_to_remove.empty()) {
    NodePtr node = nodes_to_remove.front();
    nodes_to_remove.pop_front();
    if (!removed.insert(node).second) {
      continue;
    }
    std::vector<NodePtr> input_nodes;
    for (auto &in_node : node->GetInAllNodes()) {
      input_nodes.emplace_back(in_node);
    }
    GELOGD("Remove unused node %s after lifting", node->GetName().c_str());
    (void)NodeUtils::RemoveSubgraphsOnNode(node);
    (void)graph->RemoveNode(node);
    for (auto &in_node : input_nodes) {
      if (IsNodeShouldPrune(in_node)) {
        nodes_to_remove.push_back(in_node);
      }
    }
  }
  return GRAPH_SUCCESS;
}
}  // namespace

graphStatus AscIrLowerer::Lowering(const ComputeGraphPtr &graph) {
  LoweringConfig config;
  config.max_loop_ops = AutoFuseConfig::Config().GetMaxFusedLoopOps();
  config.max_loop_loads = AutoFuseConfig::Config().GetMaxFusedLoopLoads();
  GE_ASSERT_GRAPH_SUCCESS(LoweringManager::LoweringGraph(graph, config));
  GE_ASSERT_GRAPH_SUCCESS(LoweringManager::FusedLoopToAscBackendOp(graph));
  return GRAPH_SUCCESS;
}

graphStatus AscIrLowerer::Lifting(const ComputeGraphPtr &graph) {
  GE_ASSERT_GRAPH_SUCCESS(LoweringManager::LiftingOneNodeAscBackendOp(graph));
  GE_ASSERT_SUCCESS(PruneUnusedNodesAfterLifting(graph), "Failed to prune unused nodes in graph %s",
                    graph->GetName().c_str());
  return GRAPH_SUCCESS;
}
}  // namespace ge
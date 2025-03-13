/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <inc/kernel.h>
#include "lowerings.h"
#include "graph/optimize/autofuse/utils/auto_fuse_config.h"
#include "graph/passes/standard_optimize/prune_pass.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/node_utils.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"
#include "asc_ir_lowerer.h"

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
  return true;
}

void GetOriginNamesAndTypes(OpDescPtr &op_desc, std::vector<std::string> &original_names,
                            std::vector<std::string> &original_types) {
  std::vector<std::string> origin_op_names;
  std::vector<std::string> origin_op_types;
  bool is_has_attr = ge::AttrUtils::GetListStr(op_desc, ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, origin_op_names);
  ge::AttrUtils::GetListStr(op_desc, ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_op_types);
  if (!is_has_attr) {
    original_names.push_back(op_desc->GetName());
    original_types.push_back(op_desc->GetType());
  } else {
    if (!origin_op_names.empty()) {
      for (auto &node_name : origin_op_names) {
        if (!node_name.empty()) {
          original_names.push_back(node_name);
        }
      }
    }
    if (!origin_op_types.empty()) {
      for (auto &node_type : origin_op_types) {
        if (!node_type.empty()) {
          original_types.push_back(node_type);
        }
      }
    }
  }
  return;
}

graphStatus SetDataDumpAttrForAscBackend(NodePtr &node) {
  auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
  std::vector<const ge::Node *> original_nodes;
  std::set<const ge::Node *> original_nodes_set;
  for (const ge::Node *ge_node : fuse_attrs->GetOriginNodes()) {
    original_nodes_set.insert(ge_node);
  }
  for (auto ge_node : original_nodes_set) {
    original_nodes.emplace_back(ge_node);
  }
  std::vector<std::string> original_names;
  std::vector<std::string> original_types;
  for (auto &ge_node : original_nodes) {
    ge::OpDescPtr op_desc = ge_node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    (void) GetOriginNamesAndTypes(op_desc, original_names, original_types);
  }
  GE_ASSERT_TRUE(ge::AttrUtils::SetListStr(node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, original_names),
                 "Fail to set ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES fail.");
  GE_ASSERT_TRUE(ge::AttrUtils::SetListStr(node->GetOpDesc(), ge::ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, original_types),
                 "Fail to set ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES fail.");
  return GRAPH_SUCCESS;
}
}  // namespace

graphStatus AscIrLowerer::Lowering(const ComputeGraphPtr &graph) {
  auto nodes = graph->GetAllNodes();
  if (std::any_of(nodes.begin(), nodes.end(), [](const NodePtr &node) { return node->GetType() == "AscBackend"; })) {
    GELOGI("Skip lowering for graph %s as it has been lowered", graph->GetName().c_str());
    do_lowered_ = false;
    return GRAPH_SUCCESS;
  }
  LoweringConfig config;
  config.max_loop_ops = AutoFuseConfig::LoweringConfig().max_fused_loop_ops;
  config.max_loop_loads = AutoFuseConfig::LoweringConfig().max_fused_loop_loads;
  GE_ASSERT_GRAPH_SUCCESS(LoweringManager::LoweringGraph(graph, config));
  GE_ASSERT_GRAPH_SUCCESS(LoweringManager::FusedLoopToAscBackendOp(graph));
  GE_ASSERT_GRAPH_SUCCESS(RemoveUnusedEdges(graph));
  do_lowered_ = true;
  return GRAPH_SUCCESS;
}

graphStatus AscIrLowerer::Lifting(const ComputeGraphPtr &graph) const {
  if (!do_lowered_) {
    GELOGI("Skip lifting for graph %s as it is not lowered this time", graph->GetName().c_str());
    return GRAPH_SUCCESS;
  }
  for (const auto &edge : removed_edges_) {
    if (edge.first->GetOwnerNode() == nullptr || edge.second->GetOwnerNode() == nullptr) {
      continue;
    }
    GELOGD("Recover edge %s->%s after backend fuse for lifting", loop::BufferName(edge.first).c_str(),
           loop::BufferName(edge.second).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(edge.first, edge.second));
  }
  GE_ASSERT_GRAPH_SUCCESS(LoweringManager::LiftingOneNodeAscBackendOp(graph));
  GE_ASSERT_GRAPH_SUCCESS(DfxForAscBackendOp(graph));
  GE_ASSERT_SUCCESS(PruneUnusedNodesAfterLifting(graph), "Failed to prune unused nodes in graph %s",
                    graph->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus AscIrLowerer::RemoveUnusedEdges(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetAllNodes()) {
    if (node->GetType() != "AscBackend") {
      continue;
    }
    auto fuse_attr = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
    GE_ASSERT_NOTNULL(fuse_attr);
    const auto &buffers = fuse_attr->GetOriginOutputBuffers();
    std::for_each(buffers.begin(), buffers.end(),
                  [this](OutDataAnchor *buffer) { replaced_nodes_.insert(buffer->GetOwnerNode()); });
    std::vector<Node *> out_nodes = node->GetOutDataNodesPtr();
    std::set<const Node *> fused_nodes;
    std::set<const Node *> raw_nodes;
    for (auto &out_node : out_nodes) {
      GE_ASSERT_NOTNULL(out_node);
      if (out_node->GetType() == "AscBackend") {
        auto attr = out_node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
        GE_ASSERT_NOTNULL(attr, "Failed to get fuse attrs on node %s", out_node->GetName().c_str());
        for (auto &origin_node : attr->GetOriginNodes()) {
          fused_nodes.insert(origin_node);
        }
      } else {
        raw_nodes.insert(out_node);
      }
    }
    for (auto &out_anchor : node->GetAllOutDataAnchors()) {
      for (auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
        auto peer_node = in_anchor->GetOwnerNode();
        if (raw_nodes.count(peer_node.get()) > 0U && fused_nodes.count(peer_node.get()) > 0U) {
          removed_edges_.emplace(out_anchor, in_anchor);
        }
      }
    }
  }
  for (const auto &edge : removed_edges_) {
    GELOGI("Remove edge %s->%s before backend fuse", loop::BufferName(edge.first).c_str(),
           loop::BufferName(edge.second).c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(edge.first, edge.second));
  }
  return GRAPH_SUCCESS;
}

graphStatus AscIrLowerer::PruneUnusedNodesAfterLifting(const ge::ComputeGraphPtr &graph) const {
  GE_ASSERT_NOTNULL(graph);
  std::set<NodePtr> seen_nodes;
  std::deque<NodePtr> nodes_to_remove;
  for (const NodePtr &node : replaced_nodes_) {
    if (node->GetOutNodes().empty()) {
      nodes_to_remove.push_back(node);
    }
  }
  for (const NodePtr &node : graph->GetAllNodes()) {
    if (node->GetType() == "AscBackend" && node->GetOutNodes().empty()) {
      nodes_to_remove.push_back(node);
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

graphStatus AscIrLowerer::DfxForAscBackendOp(const ComputeGraphPtr &graph) const {
  GE_ASSERT_NOTNULL(graph);
  for (auto &node : graph->GetAllNodes()) {
    if ((node->GetType() != "AscBackend") && (node->GetType() != "FusedAscBackend")) {
      continue;
    }
    auto fuse_attrs = node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
    if (fuse_attrs == nullptr) {
      continue;
    }
    // Reconstruct the original computation graph structure
    ComputeGraphPtr origin_compute_graph = LoweringManager::GetFusedOriginComputeGraph(*fuse_attrs);
    GE_ASSERT_NOTNULL(origin_compute_graph, "Failed to reconstruct original compute graph for ascBackend node");
    // set data dump attr for ascbackend node
    GE_ASSERT_SUCCESS(SetDataDumpAttrForAscBackend(node));
  }
  return GRAPH_SUCCESS;
}
}  // namespace ge
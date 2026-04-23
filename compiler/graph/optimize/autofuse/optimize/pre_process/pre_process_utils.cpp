/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pre_process/pre_process_utils.h"

#include <atomic>

#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"

namespace optimize {
namespace pre_process {

static std::atomic<int64_t> g_unique_number{0};

int64_t GenUniqueNumber() { return g_unique_number.fetch_add(1); }

void ResetUniqueNumber() { g_unique_number.store(0); }

ge::Status GetPeerOutNode(const ge::NodePtr &node, ge::NodePtr &peer_out_node, int32_t idx) {
  const auto in_anchor = node->GetInDataAnchor(idx);
  GE_ASSERT_NOTNULL(in_anchor);
  const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_anchor);
  peer_out_node = peer_out_anchor->GetOwnerNode();
  GE_ASSERT_NOTNULL(peer_out_node);
  return ge::SUCCESS;
}

ge::Status GetPeerOutNodes(const ge::NodePtr &node, std::vector<ge::NodePtr> &peer_out_nodes) {
  auto size = static_cast<int32_t>(node->GetAllInDataAnchorsSize());
  for (auto i = 0; i < size; i++) {
    const auto in_anchor = node->GetInDataAnchor(i);
    GE_ASSERT_NOTNULL(in_anchor);
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }
    auto peer_out_node = peer_out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(peer_out_node);
    peer_out_nodes.push_back(peer_out_node);
  }
  return ge::SUCCESS;
}

ge::Status GetPeerInNodes(const ge::NodePtr &node, std::vector<ge::NodePtr> &peer_in_nodes, int32_t out_data_idx) {
  const auto out_anchor = node->GetOutDataAnchor(out_data_idx);
  GE_ASSERT_NOTNULL(out_anchor);
  for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
    GE_ASSERT_NOTNULL(peer_in_anchor);
    const auto peer_in_node = peer_in_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(peer_in_node);
    peer_in_nodes.push_back(peer_in_node);
  }
  return ge::SUCCESS;
}

ge::Status GetOutputTensorDesc(const ge::NodePtr &node, ge::GeTensorDescPtr &output_tensor_desc) {
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  output_tensor_desc = op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_tensor_desc);
  return ge::SUCCESS;
}

ge::Status DelNode(ge::AscGraph &asc_graph, const ge::NodePtr &node) {
  const auto in_data_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(in_data_anchor);
  const auto out_data_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_data_anchor);
  const auto src_anchor = in_data_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_anchor);
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(src_anchor, in_data_anchor));
  for (const auto &dst_anchor : out_data_anchor->GetPeerInDataAnchors()) {
    GE_ASSERT_NOTNULL(dst_anchor);
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(out_data_anchor, dst_anchor));
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(src_anchor, dst_anchor));
  }
  GELOGD("Remove node: %s(%s) from asc_graph:%s.", node->GetName().c_str(), node->GetType().c_str(),
         asc_graph.GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveJustNode(ge::AscGraphUtils::GetComputeGraph(asc_graph), node));
  ge::NodeUtils::UnlinkAll(*node);
  return ge::SUCCESS;
}

ge::Status UpdateTopoId(ge::AscGraph &asc_graph, const ge::NodePtr &node, int64_t topo_id_increment) {
  const auto &op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  auto topo_id = op_desc->GetId();
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(asc_graph);
  GE_ASSERT_NOTNULL(compute_graph);
  for (const auto &n : compute_graph->GetAllNodes()) {
    const auto &n_desc = n->GetOpDesc();
    GE_ASSERT_NOTNULL(n_desc);
    if (n_desc->GetId() > topo_id) {
      n_desc->SetId(n_desc->GetId() + topo_id_increment);
    }
  }
  return ge::SUCCESS;
}

ge::Status FromDtypeToOtherDtype(const ge::NodePtr &node, ge::DataType s_dtype, ge::DataType d_dtype) {
  const auto node_opdesc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(node_opdesc);
  const auto node_output_desc_size = node_opdesc->GetAllOutputsDescSize();
  for (auto i = 0U; i < node_output_desc_size; i++) {
    const auto output_tensor_desc = node_opdesc->MutableOutputDesc(i);
    GE_ASSERT_NOTNULL(output_tensor_desc);
    if (output_tensor_desc->GetDataType() == s_dtype) {
      output_tensor_desc->SetDataType(d_dtype);
    }
  }
  return ge::SUCCESS;
}

void TopologicalSorting(const ge::ComputeGraphPtr &graph) {
  graph->TopologicalSorting(
    [](const ge::NodePtr &a, const ge::NodePtr &b) { return a->GetOpDesc()->GetId() < b->GetOpDesc()->GetId(); });
}

}  // namespace pre_process
}  // namespace optimize

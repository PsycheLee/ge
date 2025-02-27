/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ascbcnode_unfolder.h"

#include <cstdint>
#include "ascend_ir.h"
#include "ascgen_log.h"
#include "attr_utils.h"
//#include "attribute_group/attr_group_autofuse.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "ge_op_types.h"
#include "gnode.h"
#include "graph_utils.h"
#include "map"
#include "node_utils.h"
namespace {
const std::set<std::string> kMergeInputSkipTypesAscNode{ge::STREAMACTIVE, ge::STREAMSWITCH, ge::CONSTANT,
                                                        ge::CONSTANTOP};
}

std::int32_t ge::AscbcNodeUnfolder::TransferInControlEdges(const std::set<ge::NodePtr> &src_nodes,
                                                           const ge::NodePtr &target_node) {
  for (auto &src_node : src_nodes) {
    const auto &in_nodes = src_node->GetInAllNodes();
    const std::set<ge::NodePtr> in_node_set(in_nodes.begin(), in_nodes.end());
    for (auto &ctrl_node : target_node->GetInControlNodes()) {
      ASCCOMMON_CHECK_NOTNULL(ctrl_node);
      if (in_node_set.count(ctrl_node) || kMergeInputSkipTypesAscNode.count(src_node->GetType())) {
        continue;
      }
      ASCCOMMONLOG("[%s] Restore control edge to [%s]", ctrl_node->GetName().c_str(), src_node->GetName().c_str());
      // 添加连边
      ge::GraphUtils::AddEdge(ctrl_node->GetOutControlAnchor(), src_node->GetInControlAnchor());
    }
  }
  return ASCCOMMON_SUC;
}

std::int32_t ge::AscbcNodeUnfolder::MergeInputNodes(const ge::ComputeGraphPtr &graph, const ge::NodePtr &target_node) {
  ASCCOMMON_CHECK_NOTNULL(target_node);
  std::set<ge::NodePtr> src_nodes;
  size_t data_idx{0UL};
  for (const auto &node : graph->GetDirectNode()) {
    ASCCOMMON_CHECK_NOTNULL(node);
    if (node->GetType() != ge::DATA) {
      if (node->GetInAllNodes().empty()) {
        (void)src_nodes.emplace(node);
      }
      continue;
    }
    const auto parent_node_in_anchor = target_node->GetInDataAnchor(static_cast<int32_t>(data_idx++));
    ASCCOMMON_CHECK_NOTNULL(parent_node_in_anchor);
    const auto src_out_anchor = parent_node_in_anchor->GetPeerOutAnchor();
    if ((src_out_anchor == nullptr) || (src_out_anchor->GetOwnerNodeBarePtr() == nullptr)) {
      continue;
    }
    parent_node_in_anchor->UnlinkAll();
    // link src to outputs of DataNode
    for (const auto &out_data_anchor : node->GetAllOutDataAnchors()) {
      for (const auto &peer_in_anchor : out_data_anchor->GetPeerInDataAnchors()) {
        auto dst_node = peer_in_anchor->GetOwnerNode();
        ASCCOMMON_CHECK_NOTNULL(dst_node);
        const auto &in_nodes = dst_node->GetInDataNodes();
        if (std::all_of(in_nodes.begin(), in_nodes.end(),
                        [](const ge::NodePtr &n) { return n->GetType() == ge::DATA; })) {
          (void)src_nodes.emplace(dst_node);
        }
        ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::ReplaceEdgeSrc(out_data_anchor, peer_in_anchor, src_out_anchor),
                                 "[Replace][DataEdge] failed");
      }
    }
    // when unfold partitonCall, if data have control edges, which will be left in final graph
    // which cause topo sort failed.
    auto out_control_anchor = node->GetOutControlAnchor();
    ASCCOMMON_CHECK_NOTNULL(out_control_anchor);
    out_control_anchor->UnlinkAll();
  }

  // transfer in control edges to all root nodes
  ASCCOMMON_CHK_STATUS_RET(TransferInControlEdges(src_nodes, target_node), "TransferInControlEdges failed.");

  target_node->GetInControlAnchor()->UnlinkAll();
  return ASCCOMMON_SUC;
}

std::int32_t ge::AscbcNodeUnfolder::MergeNetOutputNode(const ge::ComputeGraphPtr &graph,
                                                       const ge::NodePtr &target_node) {
  ASCCOMMON_CHECK_NOTNULL(target_node);

  const ge::NodePtr &net_output = graph->FindFirstNodeMatchType("Store");
  if (net_output == nullptr) {
    ASCCOMMONLOG("Graph has no NetOutput node, no need to merge");
    return ASCCOMMON_SUC;
  }
  auto all_in_nodes = net_output->GetInAllNodes();
  auto all_out_nodes = target_node->GetOutAllNodes();
  net_output->GetInControlAnchor()->UnlinkAll();
  target_node->GetOutControlAnchor()->UnlinkAll();

  if (net_output->GetAllInDataAnchors().size() != 1) {
    return ASCCOMMON_SUC;
  }

  const auto &in_data_anchor = net_output->GetInDataAnchor(static_cast<int32_t>(0));

  ASCCOMMON_CHECK_NOTNULL(in_data_anchor);
  const auto index = in_data_anchor->GetIdx();
  uint32_t parent_index = index;

  const auto src_out_anchor = in_data_anchor->GetPeerOutAnchor();
  ASCCOMMON_CHECK_NOTNULL(src_out_anchor);
  ASCCOMMON_CHECK_NOTNULL(src_out_anchor->GetOwnerNodeBarePtr());
  ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_out_anchor, in_data_anchor),
                           "[Remove][DataEdge] %s:%d->%s:%d failed", src_out_anchor->GetOwnerNode()->GetName().c_str(),
                           src_out_anchor->GetIdx(), net_output->GetName().c_str(), in_data_anchor->GetIdx());

  const ge::OutDataAnchorPtr &parent_out_anchor = target_node->GetOutDataAnchor(static_cast<int32_t>(parent_index));
  ASCCOMMON_CHECK_NOTNULL(parent_out_anchor);
  for (ge::InDataAnchorPtr &dst_in_anchor : parent_out_anchor->GetPeerInDataAnchors()) {
    ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::ReplaceEdgeSrc(parent_out_anchor, dst_in_anchor, src_out_anchor),
                             "[Replace][DataEdge] failed");
  }

  // transfer out control edges
  const ge::OrderedNodeSet in_node_set(all_in_nodes.begin(), all_in_nodes.end());
  const ge::OrderedNodeSet out_node_set(all_out_nodes.begin(), all_out_nodes.end());
  for (auto &src_node : in_node_set) {
    ASCCOMMONLOG("[%s] process in node.", src_node->GetName().c_str());
    auto out_nodes = src_node->GetOutAllNodes();
    const std::set<ge::NodePtr> node_set(out_nodes.begin(), out_nodes.end());
    for (auto &dst_node : out_node_set) {
      if (node_set.count(dst_node) == 0UL) {
        ASCCOMMONLOG("[%s] Restore control edge to [%s]", src_node->GetName().c_str(), dst_node->GetName().c_str());
        (void)src_node->GetOutControlAnchor()->LinkTo(dst_node->GetInControlAnchor());
      }
    }
  }

  return ASCCOMMON_SUC;
}

std::int32_t ge::AscbcNodeUnfolder::UnfoldAscbcNode(const ge::AscNodePtr &ascbc_node, ge::AscGraph &target_graph) {
//  ASCCOMMON_CHECK_NOTNULL(ascbc_node);
//  const ge::ComputeGraphPtr target_computer_graph = ge::AscGraphUtils::GetComputeGraph(target_graph);
//  auto op_desc = ascbc_node->GetOpDescBarePtr();
//  ASCCOMMON_ASSERT_NOTNULL(op_desc);
//  auto attr = op_desc->GetAttrsGroup<ge::AutoFuseAttrs>();
//  ASCCOMMON_ASSERT_NOTNULL(attr);
//  auto graph = attr->fused_graph;
//  ASCCOMMON_ASSERT_NOTNULL(graph);
//  const auto target_node = ascbc_node;
//
//  ASCCOMMON_CHK_STATUS_RET(MergeInputNodes(graph, target_node),
//                           "[Invoke][MergeInputNodes] Merge data nodes for graph %s failed", graph->GetName().c_str());
//  ASCCOMMON_CHK_STATUS_RET(MergeNetOutputNode(graph, target_node),
//                           "[Invoke][MergeNetOutputNode] Merge net output nodes for graph %s failed",
//                           graph->GetName().c_str());
//  ASCCOMMONLOG("[%s] Merging graph inputs and outputs successfully", graph->GetName().c_str());
//
//  for (auto &node : graph->GetDirectNode()) {
//    ASCCOMMON_CHECK_NOTNULL(node);
//    if ((node->GetType() == ge::DATA) || (node->GetType() == "Store")) {
//      continue;
//    }
//
//    (void)target_computer_graph->AddNode(node);
//    ASCCOMMONLOG("[%s::%s] added to target graph: [%s].", graph->GetName().c_str(), node->GetName().c_str(),
//                 target_computer_graph->GetName().c_str());
//    (void)node->SetOwnerComputeGraph(target_computer_graph);  // ?? 入参类型不对
//  }
//
//  ASCCOMMONLOG("[%s] Done merging graph. remove it from root graph", graph->GetName().c_str());
//
//  attr->fused_graph = nullptr;
//  if (ge::GraphUtils::RemoveNodeWithoutRelink(target_computer_graph, target_node) != ASCCOMMON_SUC) {
//    ASCCOMMONLOG("Remove node %s failed, graph:%s.", target_node->GetName().c_str(), target_graph.GetName().c_str());
//  }

  return ASCCOMMON_SUC;
}

std::int32_t ge::AscbcNodeUnfolder::UnfoldAscbcNodes(ge::AscGraph &graph) {
  for (const auto &nodeptr : graph.GetAllNodes()) {
    if (nodeptr->GetType() == "AscBc") {
      UnfoldAscbcNode(nodeptr, graph);
    }
  }
  auto cg = ge::AscGraphUtils::GetComputeGraph(graph);
  ASCCOMMON_ASSERT_NOTNULL(cg);
  cg->TopologicalSorting();
  //graph = ge::AscGraph::ConvertComputeGraphToAscGraph(cg);
  return ASCCOMMON_SUC;
}
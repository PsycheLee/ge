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

#include "fused_graph_unfolder.h"

#include <cstdint>
#include <map>
#include "ascend_ir/ascend_ir_core/ascend_ir.h"
#include "ascend_ir/ascend_ir_core/ascend_ir_def.h"
#include "ascgen_log.h"
#include "ascend_ir/utils/asc_graph_utils.h"
#include "graph/debug/ge_op_types.h"
#include "external/graph/gnode.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"

namespace {
const std::set<std::string> kMergeInputSkipTypesAscNode{ge::CONSTANT, ge::CONSTANTOP};
}

namespace optimize {
std::int32_t FusedGraphUnfolder::TransferInControlEdges(const std::set<ge::NodePtr> &src_nodes,
                                                        ge::Node *const &asc_backend) {
  for (auto &src_node : src_nodes) {
    const auto &in_nodes = src_node->GetInAllNodes();
    const std::set<ge::NodePtr> in_node_set(in_nodes.begin(), in_nodes.end());
    for (auto &ctrl_node : asc_backend->GetInControlNodes()) {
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

std::int32_t FusedGraphUnfolder::MergeInputNodes(const ge::ComputeGraphPtr &graph, ge::Node *const &asc_backend) {
  ASCCOMMON_CHECK_NOTNULL(asc_backend);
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
    const auto parent_node_in_anchor = asc_backend->GetInDataAnchor(static_cast<int32_t>(data_idx++));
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
    // when unfold AscBackend, if data have control edges, which will be left in final graph
    // which cause topo sort failed.
    auto out_control_anchor = node->GetOutControlAnchor();
    ASCCOMMON_CHECK_NOTNULL(out_control_anchor);
    out_control_anchor->UnlinkAll();
    // remove isolated data node
    ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveNodeWithoutRelink(graph, node),
                             "Failed to remove data node [%s].", node->GetNamePtr());
  }

  // transfer in control edges to all root nodes
  ASCCOMMON_CHK_STATUS_RET(TransferInControlEdges(src_nodes, asc_backend), "TransferInControlEdges failed.");

  asc_backend->GetInControlAnchor()->UnlinkAll();
  return ASCCOMMON_SUC;
}

std::int32_t FusedGraphUnfolder::MergeOutputNodes(const ge::ComputeGraphPtr &graph, ge::Node *const &asc_backend) {
  ASCCOMMON_CHECK_NOTNULL(asc_backend);
  ge::OrderedNodeSet in_node_set;
  uint32_t parent_node_idx = 0U;
  for (auto &output_node : graph->GetAllNodes()) {
    if (!ge::ops::IsOps<ge::ascir_op::Output>(output_node)) {
      continue;
    }

    // Skip relinking when an ascbc node does not have a peer_in_data_anchor, which means that the data will be the
    // output in the ascgraph.
    const ge::OutDataAnchorPtr &parent_out_anchor =
        asc_backend->GetOutDataAnchor(static_cast<int32_t>(parent_node_idx++));
    ASCCOMMON_CHECK_NOTNULL(parent_out_anchor);
    auto peer_in_anchor_in_parent = parent_out_anchor->GetPeerInDataAnchors();
    if (peer_in_anchor_in_parent.empty()) {
      continue;
    }

    ASCCOMMON_ASSERT_TRUE(output_node->GetAllInDataAnchors().size() == 1UL);
    auto all_in_nodes = output_node->GetInAllNodes();
    in_node_set.insert(all_in_nodes.begin(), all_in_nodes.end());
    output_node->GetInControlAnchor()->UnlinkAll();
    asc_backend->GetOutControlAnchor()->UnlinkAll();

    const auto &in_data_anchor = output_node->GetInDataAnchor(static_cast<int32_t>(0));
    ASCCOMMON_CHECK_NOTNULL(in_data_anchor);
    const auto index = in_data_anchor->GetIdx();

    const auto src_out_anchor = in_data_anchor->GetPeerOutAnchor();
    ASCCOMMON_CHECK_NOTNULL(src_out_anchor);
    ASCCOMMON_CHECK_NOTNULL(src_out_anchor->GetOwnerNodeBarePtr());
    ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_out_anchor, in_data_anchor),
                             "[Remove][DataEdge] %s:%d->%s:%d failed",
                             src_out_anchor->GetOwnerNode()->GetName().c_str(), src_out_anchor->GetIdx(),
                             output_node->GetName().c_str(), in_data_anchor->GetIdx());
    for (ge::InDataAnchorPtr &dst_in_anchor : peer_in_anchor_in_parent) {
      ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::ReplaceEdgeSrc(parent_out_anchor, dst_in_anchor, src_out_anchor),
                               "[Replace][DataEdge] failed");
    }

    ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveNodeWithoutRelink(graph, output_node));
  }
  // transfer out control edges
  auto all_out_nodes = asc_backend->GetOutAllNodes();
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

std::int32_t FusedGraphUnfolder::UnfoldAscbcNode(ge::Node *const &ascbc_node, const ge::AscGraph &asc_graph,
                                                 const ge::ComputeGraphPtr &target_computer_graph) {
  auto graph = ge::AscGraphUtils::GetComputeGraph(asc_graph);
  ASCCOMMON_ASSERT_NOTNULL(graph);
  ASCCOMMON_CHK_STATUS_RET(MergeInputNodes(graph, ascbc_node),
                           "[Invoke][MergeInputNodes] Merge data nodes for graph %s failed", graph->GetName().c_str());
  ASCCOMMON_CHK_STATUS_RET(MergeOutputNodes(graph, ascbc_node),
                           "[Invoke][MergeNetOutputNode] Merge net output nodes for graph %s failed",
                           graph->GetName().c_str());
  LOG_PRINT("[%s] Merging graph inputs and outputs successfully", graph->GetName().c_str());
  for (auto &node : graph->GetDirectNode()) {
    ASCCOMMON_CHECK_NOTNULL(node);
    (void)target_computer_graph->AddNode(node);
    LOG_PRINT("[%s::%s] added to target graph: [%s].", graph->GetName().c_str(), node->GetName().c_str(),
              target_computer_graph->GetName().c_str());
    (void)node->SetOwnerComputeGraph(target_computer_graph);
  }

  LOG_PRINT("[%s] Done merging graph. remove it from root graph", graph->GetName().c_str());
  if (ge::GraphUtils::RemoveNodeWithoutRelink(target_computer_graph, ascbc_node->shared_from_this()) != ASCCOMMON_SUC) {
    WARNING_PRINT("Remove node %s failed, graph:%s.", ascbc_node->GetName().c_str(),
                  target_computer_graph->GetName().c_str());
  }

  return ASCCOMMON_SUC;
}

std::int32_t FusedGraphUnfolder::UnfoldFusedGraph(const ge::ComputeGraphPtr &fused_graph,
                                                  std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                                  ge::AscGraph &unfolded_asc_graph) {
  // step1 verify and choose loop
  std::vector<ge::AxisPtr> new_loop_axes;
  ASCCOMMON_CHK_STATUS_RET(CheckAndSelectLoop(asc_backend_to_asc_graph, new_loop_axes));

  // step 2 remove the composition auxiliary nodes.
  for (const auto &node : fused_graph->GetDirectNode()) {
    ASCCOMMON_CHECK_NOTNULL(node);
    if (node->GetType() == ge::DATA || node->GetType() == ge::NETOUTPUT) {
      ge::NodeUtils::UnlinkAll(*node);
      ge::GraphUtils::RemoveNodeWithoutRelink(fused_graph, node);
    }
  }

  // step3 do graph unfold
  for (const auto &node : fused_graph->GetDirectNodePtr()) {
    ASCCOMMON_CHECK_NOTNULL(node);
    if (node->GetType() == kAscGraphNodeType) {
      auto iter = asc_backend_to_asc_graph.find(node);
      ASCCOMMON_ASSERT_TRUE(iter != asc_backend_to_asc_graph.end());
      ASCCOMMON_CHK_STATUS_RET(UnfoldAscbcNode(node, iter->second, fused_graph));
    }
  }
  ASCCOMMON_CHK_STATUS_RET(fused_graph->TopologicalSorting());
  // ge::GraphUtils::DumpGEGraph(fused_graph, "AFTER_UNFOLD", true);
  // ge::GraphUtils::DumpGEGraphToOnnx(*fused_graph, "AFTER_UNFOLD", true);
  // step 4 set loop and convert to ascgraph
  auto graph_attr = fused_graph->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  ASCCOMMON_CHECK_NOTNULL(graph_attr);
  graph_attr->axis = new_loop_axes;
  unfolded_asc_graph = ge::AscGraphUtils::ConvertComputeGraphToAscGraph(fused_graph);
  return ASCCOMMON_SUC;
}

// Currently, only concat is taken into consideration. Refactoring will be needed later.
int32_t FusedGraphUnfolder::CheckAndSelectLoop(const std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                               std::vector<ge::AxisPtr> &new_loop_axes) {
  ASCCOMMON_ASSERT_TRUE(!asc_backend_to_asc_graph.empty(),
                        "The map is empty after deserialization, which means the fused graph is valid.");

  new_loop_axes = asc_backend_to_asc_graph.begin()->second.GetAllAxis();
  size_t skip_idx = std::numeric_limits<size_t>::max();
  for (const auto &iter : asc_backend_to_asc_graph) {
    for (const auto node : iter.second.GetAllNodes()) {
      if (!ge::ops::IsOps<ge::ascir_op::Concat>(node)) {
        continue;
      }
      const std::vector<ge::Expression> &input_repeats = node->inputs[0].attr.repeats;
      const std::vector<ge::Expression> &output_repeats = node->outputs[0].attr.repeats;
      for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
        if (input_repeats[i] != output_repeats[i]) {
          skip_idx = i;
          break;
        }
      }
      new_loop_axes = iter.second.GetAllAxis();
      break;
    }
  }

  for (const auto &iter : asc_backend_to_asc_graph) {
    auto axes = iter.second.GetAllAxis();
    if (axes.size() != new_loop_axes.size()) {
      ERROR_PRINT(
          "The number of axes in two graphs [%zu] and [%zu] in the fused_graph does not match, so they cannot be "
          "fused.",
          axes.size(), new_loop_axes.size());
      return ASCCOMMON_ERR;
    }
    // check axis size
    for (size_t i = 0U; i < axes.size(); ++i) {
      if (i == skip_idx) {
        continue;
      }
      ASCCOMMON_ASSERT_TRUE((axes[i]->size == new_loop_axes[i]->size),
                            "There are axes of unequal sizes in two subgraphs, so they cannot be fused.");
    }
  }

  return ASCCOMMON_SUC;
}
}  // namespace optimize

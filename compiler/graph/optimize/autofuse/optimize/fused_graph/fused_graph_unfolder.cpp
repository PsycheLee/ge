/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fused_graph_unfolder.h"

#include <cstdint>
#include <map>
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir_def.h"
#include "ascendc_ir/utils/asc_graph_utils.h"
#include "graph/debug/ge_op_types.h"
#include "external/graph/gnode.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "graph_dump_utils.h"
#include "schedule_utils.h"
#include "ascir_utils.h"
#include "ascgraph_info_complete.h"

namespace optimize {
Status FusedGraphUnfolder::RemoveUnusedNode(const ge::ComputeGraphPtr &graph, const ge::NodePtr &node,
                                            const bool force) {
  GE_CHECK_NOTNULL(graph);
  GE_CHECK_NOTNULL(node);
  if (force && !node->GetAllOutDataAnchors().empty()) {
    auto out_anchor = node->GetOutDataAnchor(0);
    GE_CHECK_NOTNULL(out_anchor);
    out_anchor->UnlinkAll();
  }
  if (node->GetOutNodes().empty()) {
    GELOGI("%s node [%s] is unused, remove it.", node->GetTypePtr(), node->GetNamePtr());
    ge::NodeUtils::UnlinkAll(*node);
    ge::GraphUtils::RemoveNodeWithoutRelink(graph, node);
    return ge::SUCCESS;
  }
  GELOGD("%s node [%s] has %zu output, keep it.", node->GetTypePtr(), node->GetNamePtr(), node->GetOutNodes().size());
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::TransferInControlEdges(const std::set<ge::NodePtr> &src_nodes,
                                                  ge::Node *const &asc_backend) {
  for (auto &src_node : src_nodes) {
    const auto &in_nodes = src_node->GetInAllNodes();
    const std::set<ge::NodePtr> in_node_set(in_nodes.begin(), in_nodes.end());
    for (auto &ctrl_node : asc_backend->GetInControlNodes()) {
      GE_CHECK_NOTNULL(ctrl_node);
      if (in_node_set.count(ctrl_node) > 0UL) {
        continue;
      }
      GELOGI("[%s] Restore control edge to [%s]", ctrl_node->GetName().c_str(), src_node->GetName().c_str());
      // 添加连边
      ge::GraphUtils::AddEdge(ctrl_node->GetOutControlAnchor(), src_node->GetInControlAnchor());
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::MergeInputNodes(const ge::ComputeGraphPtr &graph, ge::Node *const &asc_backend) {
  GE_CHECK_NOTNULL(asc_backend);
  std::set<ge::NodePtr> src_nodes;
  for (const auto &node : graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() != ge::DATA) {
      if (node->GetInAllNodes().empty()) {
        (void)src_nodes.emplace(node);
      }
      continue;
    }
    int64_t index = -1;
    (void)ScheduleUtils::GetNodeIrAttrIndex(node, index);
    GE_ASSERT_TRUE(index >= 0, "Ir attr index is invalid, node:[%s].", node->GetNamePtr());
    const auto parent_node_in_anchor = asc_backend->GetInDataAnchor(static_cast<int32_t>(index));
    GE_CHECK_NOTNULL(parent_node_in_anchor, "Parent output anchor is nullptr, data:[%s], index:[%d].",
                     node->GetNamePtr(), static_cast<int32_t>(index));
    const auto src_out_anchor = parent_node_in_anchor->GetPeerOutAnchor();
    if ((src_out_anchor == nullptr) || (src_out_anchor->GetOwnerNodeBarePtr() == nullptr)) {
      continue;
    }
    parent_node_in_anchor->UnlinkAll();
    // link src to outputs of DataNode
    for (const auto &out_data_anchor : node->GetAllOutDataAnchors()) {
      for (const auto &peer_in_anchor : out_data_anchor->GetPeerInDataAnchors()) {
        auto dst_node = peer_in_anchor->GetOwnerNode();
        GE_CHECK_NOTNULL(dst_node);
        const auto &in_nodes = dst_node->GetInDataNodes();
        if (std::all_of(in_nodes.begin(), in_nodes.end(),
                        [](const ge::NodePtr &n) { return n->GetType() == ge::DATA; })) {
          (void)src_nodes.emplace(dst_node);
        }
        GE_CHK_STATUS_RET(ge::GraphUtils::ReplaceEdgeSrc(out_data_anchor, peer_in_anchor, src_out_anchor),
                          "[Replace][DataEdge] failed");
      }
    }
    // when unfold AscBackend, if data have control edges, which will be left in final graph
    // which cause topo sort failed.
    auto out_control_anchor = node->GetOutControlAnchor();
    GE_CHECK_NOTNULL(out_control_anchor);
    out_control_anchor->UnlinkAll();
    // remove isolated data node
    GE_CHK_STATUS_RET(ge::GraphUtils::RemoveNodeWithoutRelink(graph, node), "Failed to remove data node [%s].",
                      node->GetNamePtr());
  }

  // transfer in control edges to all root nodes
  GE_CHK_STATUS_RET(TransferInControlEdges(src_nodes, asc_backend), "TransferInControlEdges failed.");

  asc_backend->GetInControlAnchor()->UnlinkAll();
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::IsSameLoadNode(const ge::NodePtr &lhs, const ge::NodePtr &rhs, bool &is_same) {
  GE_ASSERT_NOTNULL(lhs);
  GE_ASSERT_NOTNULL(rhs);
  // 如果不都是load节点，则返回
  is_same = ge::ops::IsOps<ge::ascir_op::Load>(lhs) && ge::ops::IsOps<ge::ascir_op::Load>(rhs);
  // 如果两个load的offset不同，则返回
  ge::Expression cur_load_offset;
  (void)ScheduleUtils::GetNodeIrAttrOffset(rhs, cur_load_offset);
  ge::Expression old_load_offset;
  (void)ScheduleUtils::GetNodeIrAttrOffset(lhs, old_load_offset);
  is_same = is_same && old_load_offset == cur_load_offset;
  GELOGD("Old node(%s) offset is %s,", lhs->GetNamePtr(), old_load_offset.Serialize().get());
  GELOGD("New node(%s) offset is %s.", rhs->GetNamePtr(), cur_load_offset.Serialize().get());

  if (!is_same) {
    GELOGD("Node(%s) and Node(%s) have different offset.", lhs->GetNamePtr(), rhs->GetNamePtr());
    return ge::SUCCESS;
  }

  auto old_load_asc = std::dynamic_pointer_cast<ge::AscNode>(lhs);
  GE_CHECK_NOTNULL(old_load_asc);
  std::vector<ge::Expression> old_load_repeats = old_load_asc->outputs[0].attr.repeats;
  auto cur_load_asc = std::dynamic_pointer_cast<ge::AscNode>(rhs);
  GE_CHECK_NOTNULL(cur_load_asc);
  std::vector<ge::Expression> cur_load_repeats = cur_load_asc->outputs[0].attr.repeats;
  is_same = old_load_repeats.size() == cur_load_repeats.size();
  for (size_t i = 0UL; i < cur_load_repeats.size(); i++) {
    is_same = is_same && old_load_repeats[i] == cur_load_repeats[i];
  }
  // 如果两个load的strides不同，则返回
  std::vector<ge::Expression> old_load_strides = std::dynamic_pointer_cast<ge::AscNode>(lhs)->outputs[0].attr.strides;
  std::vector<ge::Expression> cur_load_strides = std::dynamic_pointer_cast<ge::AscNode>(rhs)->outputs[0].attr.strides;
  is_same = is_same && old_load_strides.size() == cur_load_strides.size();
  for (size_t i = 0UL; i < old_load_strides.size(); i++) {
    is_same = is_same && old_load_strides[i] == cur_load_strides[i];
  }
  if (!is_same) {
    GELOGD("Node(%s) and Node(%s) have different repeats or strides.", lhs->GetNamePtr(), rhs->GetNamePtr());
    return ge::SUCCESS;
  }

  GELOGI("Node(%s) and Node(%s) are same load node.", lhs->GetNamePtr(), rhs->GetNamePtr());
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::DoSameLoadCse(const ge::ComputeGraphPtr &fused_graph) {
  for (const auto &node : fused_graph->GetDirectNodePtr()) {
    GE_CHECK_NOTNULL(node);
    if ((node->GetType() != ge::DATA) || (node->GetOutDataNodesSize() <= 1UL)) {
      continue;
    }
    auto output_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(output_anchor);
    auto peer_in_anchors = output_anchor->GetPeerInDataAnchorsPtr();
    auto pre_load_anchor = peer_in_anchors[0UL];
    GE_ASSERT_NOTNULL(pre_load_anchor);
    auto pre_load_node = pre_load_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(pre_load_node);
    for (size_t i = 1UL; i < peer_in_anchors.size(); ++i) {
      auto rear_load_anchor = peer_in_anchors[i];
      GE_ASSERT_NOTNULL(rear_load_anchor);
      auto rear_load_node = rear_load_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(rear_load_node);
      bool is_load_same = false;
      GE_CHK_STATUS_RET(IsSameLoadNode(pre_load_node, rear_load_node, is_load_same));
      if (is_load_same) {
        // relink load's output
        auto rear_load_out_anchor = rear_load_node->GetOutDataAnchor(0);
        GE_ASSERT_NOTNULL(rear_load_out_anchor);
        auto pre_load_out_anchor = pre_load_node->GetOutDataAnchor(0);
        for (const auto &cur_load_next_in_anchor : rear_load_out_anchor->GetPeerInDataAnchors()) {
          GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(rear_load_out_anchor, cur_load_next_in_anchor));
          GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(pre_load_out_anchor, cur_load_next_in_anchor));
        }
        // Remove cur load
        ge::NodeUtils::UnlinkAll(*rear_load_node);
        GE_CHK_STATUS_RET(ge::GraphUtils::RemoveNodeWithoutRelink(fused_graph, rear_load_node),
                          "Failed to remove load node [%s].", rear_load_node->GetNamePtr());
      }
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::RemoveRedundantLoads(const ge::ComputeGraphPtr &graph) {
  for (auto &load_node : graph->GetAllNodes()) {
    // step1: find Load node
    GE_ASSERT_NOTNULL(load_node);
    if (!ge::ops::IsOps<ge::ascir_op::Load>(load_node)) {
      continue;
    }
    GE_ASSERT_TRUE(load_node->GetInDataNodesSize() == 1UL);  // Load node has only one input.

    // step2: find Output node
    auto output_node = load_node->GetInDataNodes().at(0);
    GE_ASSERT_NOTNULL(output_node);
    if (!ge::ops::IsOps<ge::ascir_op::Output>(output_node)) {
      continue;
    }
    GE_ASSERT_TRUE(output_node->GetInDataNodesSize() == 1UL);  // Output node has only one input.

    // step3: find Store node
    auto store_node = output_node->GetInDataNodes().at(0);
    GE_ASSERT_NOTNULL(store_node);
    if (!ge::ops::IsOps<ge::ascir_op::Store>(store_node)) {
      GELOGW("The input of Output node[%s] is %s, not Store node, ", output_node->GetNamePtr(),
             store_node->GetNamePtr());
      continue;
    }
    GE_ASSERT_TRUE(store_node->GetInDataNodesSize() == 1UL);  // Store node has only one input.

    // step4: Pattern like Store+Output+Load can be optimized.
    GELOGD("Find Store+Output+Load patten: [%s]+[%s]+[%s]", store_node->GetNamePtr(), output_node->GetNamePtr(),
           load_node->GetNamePtr());
    // find the input node of Store
    auto store_in_anchor = store_node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(store_in_anchor);
    auto pre_node_out_anchor = store_in_anchor->GetPeerOutAnchor();  // the input of Store node
    GE_ASSERT_NOTNULL(pre_node_out_anchor);
    auto pre_node = pre_node_out_anchor->GetOwnerNodeBarePtr();
    GE_ASSERT_NOTNULL(pre_node);
    for (const auto &load_out_anchor : load_node->GetAllOutDataAnchors()) {
      GE_ASSERT_NOTNULL(load_out_anchor);
      // disconnect Load from its output nodes; And relink input of Store to the output of Load
      for (const auto &peer_in_anchor : load_out_anchor->GetPeerInDataAnchors()) {
        GE_ASSERT_NOTNULL(peer_in_anchor);
        auto load_output_node = peer_in_anchor->GetOwnerNodeBarePtr();
        GE_ASSERT_NOTNULL(load_output_node);
        GELOGD("Disconnect %s[%d] and %s[%d], Relink to %s[%d]", load_node->GetNamePtr(), load_out_anchor->GetIdx(),
               load_output_node->GetNamePtr(), peer_in_anchor->GetIdx(), pre_node->GetNamePtr(),
               pre_node_out_anchor->GetIdx());
        GE_ASSERT_SUCCESS(ge::GraphUtils::ReplaceEdgeSrc(load_out_anchor, peer_in_anchor, pre_node_out_anchor));
      }
    }

    // step5: Remove redundant Load, Output and Store
    RemoveUnusedNode(graph, load_node);
    RemoveUnusedNode(graph, output_node);
    RemoveUnusedNode(graph, store_node);
  }
  // step6: Remove NetOutput. Can not merge two for loop because this depends on the results of previous loop.
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetType() == ge::NETOUTPUT) {
      RemoveUnusedNode(graph, node);
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::MergeOutputNodes(const ge::ComputeGraphPtr &graph, ge::Node *const &asc_backend) {
  GE_CHECK_NOTNULL(asc_backend);
  for (auto &output_node : graph->GetAllNodes()) {
    if (!ge::ops::IsOps<ge::ascir_op::Output>(output_node)) {
      continue;
    }
    int64_t index = -1;
    (void)ScheduleUtils::GetNodeIrAttrIndex(output_node, index);
    GE_ASSERT_TRUE((index >= 0), "Get invalid attr index [%ld], node = %s[%s]", index, output_node->GetNamePtr(),
                   output_node->GetTypePtr());

    // Skip relinking when an ascbc node does not have a peer_in_data_anchor, which means that the data will be the
    // output in the ascgraph.
    const ge::OutDataAnchorPtr &parent_out_anchor = asc_backend->GetOutDataAnchor(static_cast<int32_t>(index));
    GE_CHECK_NOTNULL(parent_out_anchor, "Parent output anchor is null, output_node:[%s], index:[%d].",
                     output_node->GetNamePtr(), static_cast<int32_t>(index));
    auto peer_in_anchor_in_parent = parent_out_anchor->GetPeerInDataAnchors();

    auto output_anchor = output_node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(output_anchor);
    for (ge::InDataAnchorPtr &dst_in_anchor : peer_in_anchor_in_parent) {
      GE_CHK_STATUS_RET(ge::GraphUtils::ReplaceEdgeSrc(parent_out_anchor, dst_in_anchor, output_anchor),
                        "[Replace][DataEdge] failed");
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::UnfoldAscbcNode(ge::Node *const &ascbc_node, const ge::AscGraph &asc_graph,
                                           const ge::ComputeGraphPtr &target_computer_graph) {
  auto graph = ge::AscGraphUtils::GetComputeGraph(asc_graph);
  GE_ASSERT_NOTNULL(graph);
  GE_CHK_STATUS_RET(MergeInputNodes(graph, ascbc_node),
                    "[Invoke][MergeInputNodes] Merge data nodes for graph %s failed", graph->GetName().c_str());
  GE_CHK_STATUS_RET(MergeOutputNodes(graph, ascbc_node),
                    "[Invoke][MergeNetOutputNode] Merge net output nodes for graph %s failed",
                    graph->GetName().c_str());
  GELOGI("[%s] Merging graph inputs and outputs successfully", graph->GetName().c_str());
  for (auto &node : graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    (void)target_computer_graph->AddNode(node);
    GELOGI("[%s::%s] added to target graph: [%s].", graph->GetName().c_str(), node->GetName().c_str(),
           target_computer_graph->GetName().c_str());
    (void)node->SetOwnerComputeGraph(target_computer_graph);
  }

  GELOGI("[%s] Done merging graph. remove it from root graph", graph->GetName().c_str());
  GE_LOGW_IF(
      ge::GraphUtils::RemoveNodeWithoutRelink(target_computer_graph, ascbc_node->shared_from_this()) != ge::SUCCESS,
      "Remove node %s failed, graph:%s.", ascbc_node->GetName().c_str(), target_computer_graph->GetName().c_str())
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::ReAssembleOutputIndex(const ge::ComputeGraphPtr &fused_graph) {
  for (const auto &node : fused_graph->GetAllNodes()) {
    if (node->GetType() == ge::NETOUTPUT) {
      int64_t index = 0;
      for (auto &in_data_anchor : node->GetAllInDataAnchorsPtr()) {
        GE_ASSERT_NOTNULL(in_data_anchor);
        auto peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
        if (peer_out_anchor != nullptr) {
          auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(peer_out_anchor->GetOwnerNode());
          GE_ASSERT_NOTNULL(asc_node, "In anchor [%ld]'s peer out anchor[%d] does have owner node.", index,
                            peer_out_anchor->GetIdx());
          GE_ASSERT_TRUE(ge::ops::IsOps<ge::ascir_op::Output>(asc_node),
                         "Only output nodes can be directly connected to the netoutput.");
          GE_ASSERT_NOTNULL(asc_node->attr.ir_attr);
          auto ir_attr = asc_node->attr.ir_attr->DownCastTo<ge::AscDataIrAttrDef>();
          GE_ASSERT_NOTNULL(ir_attr);
          GE_ASSERT_SUCCESS(ir_attr->SetIndex(index));
          GELOGD("Output node [%s] has been set ir attr index [%ld].", node->GetNamePtr(), index);
          ++index;
        }
      }
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::ReAssembleDataIrAttr(const ge::ComputeGraphPtr &fused_graph,
                                                const std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph) {
  for (const auto &node : fused_graph->GetAllNodes()) {
    if (node->GetType() != ge::DATA) {
      continue;
    }
    auto output_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(output_anchor);
    auto peer_in_anchor = output_anchor->GetPeerInDataAnchorsPtr();
    GE_ASSERT_TRUE(!peer_in_anchor.empty());
    auto peer_first_data_anchor = peer_in_anchor[0UL];
    auto iter = asc_backend_to_asc_graph.find(peer_first_data_anchor->GetOwnerNodeBarePtr());
    GE_ASSERT_TRUE(iter != asc_backend_to_asc_graph.end(), "Cannot find ascgraph for data [%s].", node->GetNamePtr());
    auto data_index = peer_first_data_anchor->GetIdx();
    // 存在geir和ascir构图两种可能性
    auto node_attr = node->GetOpDesc()->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
    GE_ASSERT_NOTNULL(node_attr);
    auto tensor_attr = ge::AscTensorAttr::GetTensorAttrPtr(*output_anchor);
    GE_ASSERT_NOTNULL(tensor_attr);
    int64_t ir_index = -1;
    (void)ge::AttrUtils::GetInt(node->GetOpDescBarePtr(), "_parent_node_index", ir_index);
    if (node_attr->ir_attr != nullptr) {
      (void)node_attr->ir_attr->GetAttrValue("index", ir_index);
    }
    GE_ASSERT_TRUE(ir_index >= 0, "Cannot find ir attr index from data node [%s].", node->GetNamePtr());

    for (const auto &sub_data : iter->second.GetAllNodes()) {
      if (!ge::ops::IsOps<ge::ascir_op::Data>(sub_data)) {
        continue;
      }
      int64_t sub_index = -1;
      (void)ScheduleUtils::GetNodeIrAttrIndex(sub_data, sub_index);
      GE_ASSERT_TRUE(sub_index >= 0, "Cannot find ir attr index for node [%s].", sub_data->GetNamePtr());
      if (sub_index == data_index) {
        *node_attr = sub_data->attr;
        *tensor_attr = sub_data->outputs[0].attr;
        GELOGD("Data node [%s] use attr from [%s].", node->GetNamePtr(), sub_data->GetNamePtr());
      }
    }
    GE_ASSERT_NOTNULL(node_attr->ir_attr);
    GELOGD("Data node [%s] has been set ir attr index [%ld].", node->GetNamePtr(), ir_index);
    auto ir_attr = node_attr->ir_attr->DownCastTo<ge::AscDataIrAttrDef>();
    GE_ASSERT_NOTNULL(ir_attr);
    GE_ASSERT_SUCCESS(ir_attr->SetIndex(ir_index));
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::UnfoldFusedGraph(const ge::ComputeGraphPtr &fused_graph,
                                            std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                            ge::AscGraph &unfolded_asc_graph) {
  // step1 verify and choose loop
  std::vector<ge::AxisPtr> new_loop_axes;
  GE_CHK_STATUS_RET(SelectCommonLoopAxis(asc_backend_to_asc_graph, new_loop_axes),
                    "The loop axis verification failed. Please confirm whether the fused graph [%s] is legitimate.",
                    fused_graph->GetName().c_str());
  // set loop and convert to ascgraph
  auto graph_attr = fused_graph->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  GE_CHECK_NOTNULL(graph_attr);
  graph_attr->axis = new_loop_axes;

  // reset data ir attr
  GE_ASSERT_SUCCESS(ReAssembleDataIrAttr(fused_graph, asc_backend_to_asc_graph),
                    "ReAssembleDataIrAttr failed, graph:[%s].", fused_graph->GetName().c_str());
  // step2 do graph unfold
  for (const auto &node : fused_graph->GetDirectNodePtr()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() == kAscGraphNodeType) {
      auto iter = asc_backend_to_asc_graph.find(node);
      GE_ASSERT_TRUE(iter != asc_backend_to_asc_graph.end());
      ascir::utils::DumpGraph(iter->second, "BeforeUnfoldAscBackend_" + iter->second.GetName());
      GE_CHK_STATUS_RET(UnfoldAscbcNode(node, iter->second, fused_graph),
                        "Unfold ascgraph node [%s] to fused graph [%s] failed.", node->GetNamePtr(),
                        fused_graph->GetName().c_str());
      ascir::utils::DumpGraph(iter->second, "AfterUnfoldAscBackend_" + iter->second.GetName());
    }
  }
  ascir::utils::DumpComputeGraph(fused_graph, "FusedGraphAfterUnfold");

  // step3 Do load cse
  GE_CHK_STATUS_RET(DoSameLoadCse(fused_graph),
                    "[Invoke][RemoveSameIndexData] Remove same index node for graph %s failed",
                    fused_graph->GetName().c_str());
  ascir::utils::DumpComputeGraph(fused_graph, "AfterDoSameLoadCse");
  // step4 reassemble io index by fused graph io nodes.
  GE_ASSERT_SUCCESS(ReAssembleOutputIndex(fused_graph), "ReAssembleOutputIndex failed, graph:[%s].",
                    fused_graph->GetName().c_str());

  // step5 Remove redundant Load, Output and Store nodes
  GE_CHK_STATUS_RET(RemoveRedundantLoads(fused_graph),
                    "[Invoke][RemoveRedundantLoads] Remove redundant Loads for graph %s failed",
                    fused_graph->GetName().c_str());
  ascir::utils::DumpComputeGraph(fused_graph, "AfterRemoveRedundantLoads");

  GE_CHK_STATUS_RET(fused_graph->TopologicalSorting(), "Failed to do topological sorting for graph:[%s].",
                    fused_graph->GetName().c_str());

  GE_ASSERT_GRAPH_SUCCESS(ge::AscGraphUtils::ConvertComputeGraphToAscGraph(fused_graph, unfolded_asc_graph));
  // concat场景需要把stride=0的轴的改为连续
  GE_ASSERT_SUCCESS(AscGraphInfoComplete::CompleteApiInfo(unfolded_asc_graph),
                    "Failed to complete api info for graph:[%s].", unfolded_asc_graph.GetName().c_str());
  GE_ASSERT_SUCCESS(AscGraphInfoComplete::ChangeZeroStrideAxisContinuous(unfolded_asc_graph),
                    "Failed to change zero stride for graph:[%s].", unfolded_asc_graph.GetName().c_str());

  return ge::SUCCESS;
}

Status FusedGraphUnfolder::SelectCommonLoopAxis(std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                                std::vector<ge::AxisPtr> &new_loop_axes) {
  GE_ASSERT_TRUE(!asc_backend_to_asc_graph.empty(),
                 "The map is empty after deserialization, which means the fused graph is valid.");
  // concat 子图轴有点特别，有concat要以concat轴为基准，做循环合并
  ConcatDimAxisMap repeat_to_axis_id;
  size_t concat_dim = 0UL;
  bool has_concat = false;
  std::vector<ge::AxisId> loop_axis_ids;
  ge::AscGraph *concat_graph = nullptr;
  std::map<const ge::AscGraph *, ge::AxisId> seen_graph_to_changed_axis_id;
  std::set<ge::Node *> seen_nodes;
  for (auto &iter : asc_backend_to_asc_graph) {
    for (const auto &node : iter.second.GetAllNodes()) {
      if (!ge::ops::IsOps<ge::ascir_op::Concat>(node)) {
        continue;
      }
      has_concat = true;
      concat_graph = &iter.second;
      auto loop_axis = iter.second.GetAllAxis();
      loop_axis_ids.resize(loop_axis.size());
      for (size_t i = 0UL; i < loop_axis.size(); ++i) {
        loop_axis_ids[i] = loop_axis[i]->id;
      }
      GE_ASSERT_SUCCESS(ScheduleUtils::GetConcatDim(node, concat_dim));
      repeat_to_axis_id[node->outputs[0].attr.repeats[concat_dim]] = node->outputs[0].attr.axis[concat_dim];
      GE_ASSERT_SUCCESS(MarkAllOutputAxisId(iter.first, asc_backend_to_asc_graph,
                                            node->outputs[0].attr.axis[concat_dim], seen_graph_to_changed_axis_id,
                                            seen_nodes));
      for (size_t i = 0UL; i < node->GetAllInDataAnchorsSize(); ++i) {
        auto load_node = std::dynamic_pointer_cast<ge::AscNode>(node->GetInDataNodes().at(i));
        GE_CHECK_NOTNULL(load_node);
        auto cur_repeat = load_node->outputs[0].attr.repeats[concat_dim];
        if (repeat_to_axis_id.find(cur_repeat) == repeat_to_axis_id.end()) {
          auto new_axis = iter.second.CreateAxis(loop_axis[concat_dim]->name + "_" + std::to_string(i), cur_repeat);
          repeat_to_axis_id[cur_repeat] = new_axis.id;
          GELOGD("Create axis [%s, %ld] for input repeat=[%s].", new_axis.name.c_str(), new_axis.id,
                 ge::SymbolicUtils::ToString(cur_repeat).c_str());
        }
        load_node->attr.sched.axis[concat_dim] = repeat_to_axis_id[cur_repeat];
        load_node->outputs[0].attr.axis[concat_dim] = repeat_to_axis_id[cur_repeat];
        auto in_anchor = iter.first->GetInDataAnchor(i);
        if ((in_anchor != nullptr) && (in_anchor->GetPeerOutAnchor() != nullptr)) {
          GE_ASSERT_NOTNULL(in_anchor->GetPeerOutAnchor()->GetOwnerNodeBarePtr());
          GE_ASSERT_SUCCESS(MarkAllInputAxisId(in_anchor->GetPeerOutAnchor()->GetOwnerNodeBarePtr(),
                                               asc_backend_to_asc_graph, repeat_to_axis_id[cur_repeat],
                                               seen_graph_to_changed_axis_id, seen_nodes));
        }
      }
      new_loop_axes = iter.second.GetAllAxis();
      break;
    }
  }
  GE_ASSERT_TRUE(concat_dim < new_loop_axes.size(), "Concat dim [%zu] is greater than loop size:[%zu].", concat_dim,
                 new_loop_axes.size());
  GE_ASSERT_TRUE(has_concat, "Only subgraphs with concat currently support fused graphs.");

  // merge and check
  for (const auto &iter : asc_backend_to_asc_graph) {
    if (&iter.second != concat_graph) {
      GE_ASSERT_SUCCESS(ApplyMergedLoopAxis(iter.second, new_loop_axes, loop_axis_ids, repeat_to_axis_id,
                                            seen_graph_to_changed_axis_id, concat_dim));
    }
  }

  return ge::SUCCESS;
}

Status FusedGraphUnfolder::MarkAllOutputAxisId(ge::Node *concat_ascbc_node,
                                             std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                             const ge::AxisId &axis_id,
                                             std::map<const ge::AscGraph *, ge::AxisId> &seen_graph_to_changed_axis_id,
                                             std::set<ge::Node *> &seen_node) {
  std::queue<ge::Node *> que;
  que.emplace(concat_ascbc_node);
  while (!que.empty()) {
    auto top = que.front();
    auto iter = asc_backend_to_asc_graph.find(top);
    GE_ASSERT_TRUE(iter != asc_backend_to_asc_graph.end(), "Cannot find ascgraph for node [%s].", top->GetNamePtr());
    seen_graph_to_changed_axis_id[&iter->second] = axis_id;
    GELOGD("Mark graph [%s] with id [%ld].", iter->second.GetName().c_str(), axis_id);
    seen_node.emplace(top);
    que.pop();
    for (auto &output_node : top->GetOutDataNodes()) {
      if (output_node->GetType() == kAscGraphNodeType && seen_node.count(output_node.get()) == 0UL) {
        que.emplace(output_node.get());
      }
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::MarkAllInputAxisId(ge::Node *concat_input_node,
                                              std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                              const ge::AxisId &axis_id,
                                              std::map<const ge::AscGraph *, ge::AxisId> &seen_graph_to_changed_axis_id,
                                              std::set<ge::Node *> &seen_node) {
  std::queue<ge::Node *> que;
  que.emplace(concat_input_node);
  while (!que.empty()) {
    auto top = que.front();
    if (top->GetType() == kAscGraphNodeType && seen_node.count(top) == 0U) {
      auto iter = asc_backend_to_asc_graph.find(top);
      GE_ASSERT_TRUE(iter != asc_backend_to_asc_graph.end(), "Cannot find ascgraph for node [%s].", top->GetNamePtr());
      seen_graph_to_changed_axis_id[&iter->second] = axis_id;
      GELOGD("Mark graph [%s] with id [%ld].", iter->second.GetName().c_str(), axis_id);
    }
    seen_node.emplace(top);
    que.pop();
    for (auto &in_node : top->GetInDataNodes()) {
      if (in_node->GetType() == kAscGraphNodeType && seen_node.count(in_node.get()) == 0UL) {
        que.emplace(in_node.get());
      }
    }
    for (auto &output_node : top->GetOutDataNodes()) {
      if (output_node->GetType() == kAscGraphNodeType && seen_node.count(output_node.get()) == 0UL) {
        que.emplace(output_node.get());
      }
    }
  }
  return ge::SUCCESS;
}

Status FusedGraphUnfolder::ApplyMergedLoopAxis(
    const ge::AscGraph &graph, const std::vector<ge::AxisPtr> &new_loop_axes,
    const std::vector<ge::AxisId> &loop_axis_ids, const ConcatDimAxisMap &repeat_to_axis_id,
    const std::map<const ge::AscGraph *, ge::AxisId> &seen_graph_to_changed_axis_id, const size_t concat_dim) {
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  const auto graph_attr = compute_graph->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  bool need_expand = false;
  std::vector<int64_t> graph_loop_axis_ids = loop_axis_ids;
  auto old_axis = graph_attr->axis;
  if (old_axis.size() == loop_axis_ids.size()) {
    const auto iter = repeat_to_axis_id.find(old_axis[concat_dim]->size);
    GE_ASSERT_TRUE(iter != repeat_to_axis_id.end(), "Graph [%s] has invalid size:[%s].", graph.GetName().c_str(),
                   ge::SymbolicUtils::ToString(old_axis[concat_dim]->size).c_str());
    graph_loop_axis_ids[concat_dim] = iter->second;
  } else {
    // 补轴场景只支持补concat_dim轴
    need_expand = true;
    GE_ASSERT_TRUE(old_axis.size() + 1UL == loop_axis_ids.size(), "Only expand concat_dim axis is supported.");
    const auto it = seen_graph_to_changed_axis_id.find(&graph);
    GE_ASSERT_TRUE(it != seen_graph_to_changed_axis_id.end(), "Graph [%s] has not been set with new axis id.",
                   graph.GetName().c_str());
    graph_loop_axis_ids[concat_dim] = it->second;
  }
  graph_attr->axis = new_loop_axes;

  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }

    node->attr.sched.axis = graph_loop_axis_ids;
    for (auto &output : node->outputs()) {
      GE_ASSERT_NOTNULL(output);
      output->attr.axis = graph_loop_axis_ids;
      if (!need_expand) {
        continue;
      }
      if (concat_dim == output->attr.repeats.size()) {
        output->attr.repeats.push_back(ge::sym::kSymbolOne);
        output->attr.strides.push_back(ge::sym::kSymbolOne);
      } else {
        GE_ASSERT_TRUE(concat_dim < output->attr.repeats.size(), "concat dim:[%zu] is invalid, node name:[%s]",
                       concat_dim, node->GetNamePtr());
        GE_ASSERT_TRUE(concat_dim < output->attr.strides.size());
        auto stride = output->attr.repeats[concat_dim] * output->attr.strides[concat_dim];
        output->attr.repeats.insert(output->attr.repeats.begin() + static_cast<int64_t>(concat_dim),
                                    ge::sym::kSymbolOne);
        output->attr.strides.insert(output->attr.strides.begin() + static_cast<int64_t>(concat_dim), stride);
      }
    }
  }
  return ge::SUCCESS;
}
}  // namespace optimize

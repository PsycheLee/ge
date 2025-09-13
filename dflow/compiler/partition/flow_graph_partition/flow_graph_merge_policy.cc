/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/flow_graph_partition/flow_graph_merge_policy.h"
#include "dflow/compiler/partition/base/graph_partitioner_cluster_dict.h"
#include "common/plugin/ge_make_unique_util.h"
#include "common/util/mem_utils.h"
#include "graph/utils/anchor_utils.h"
#include "graph/utils/graph_utils.h"
#include "framework/common/types.h"

namespace ge {
DataFlowAlignAttr &DataFlowAlignAttr::SetInterval(const int32_t interval) {
  interval_ = interval;
  return *this;
}

DataFlowAlignAttr &DataFlowAlignAttr::SetOffset(const std::vector<int32_t> &offsets) {
  offsets_ = offsets;
  return *this;
}

bool DataFlowAlignAttr::operator==(const DataFlowAlignAttr &other) const {
  return (other.interval_ == interval_) && (other.offsets_ == offsets_);
}

graphStatus FlowGraphMergePolicy::RecordFlowLinks(const std::shared_ptr<NodesCluster> &cluster,
                                                  const GraphPartitionerClusterDict &cluster_dict) {
  // Record src flow link src cluster to dst cluster
  const auto &current_node = cluster->Nodes().front();
  for (auto &in_anchor : current_node->GetAllInDataAnchors()) {
    const auto in_idx = AnchorUtils::GetIdx(in_anchor);
    auto in_tensor = in_anchor->GetOwnerNode()->GetOpDesc()->GetInputDesc(in_idx);
    NamedAttrs in_edge_flow_attr;
    bool has_in_edge_flow_attr = false;
    GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttr(in_tensor, in_edge_flow_attr, has_in_edge_flow_attr,
                                                        default_queue_depth_,
                                                        default_queue_policy_),
                            "[Get][FlowAttr] of in tensor failed, node:%s", current_node->GetName().c_str());
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }
    const auto &parent = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(parent);
    const auto &src_cluster = cluster_dict.GetNodeCluster(parent);
    // add linked_cluster_flow_attr_
    const auto out_idx = AnchorUtils::GetIdx(peer_out_anchor);
    auto out_tensor = peer_out_anchor->GetOwnerNode()->GetOpDesc()->MutableOutputDesc(out_idx);
    NamedAttrs out_edge_flow_attr;
    bool has_out_edge_flow_attr = false;
    GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttr(out_tensor, out_edge_flow_attr, has_out_edge_flow_attr,
                                                        default_queue_depth_,
                                                        default_queue_policy_),
                            "[Get][FlowAttr] of out tensor failed, node:%s", current_node->GetName().c_str());
    // if edge has no attr, no need record, if one edge has attr, the other edge should be set
    if (!has_in_edge_flow_attr && !has_out_edge_flow_attr) {
      continue;
    }
    LinkedAttrInfo linked_attr = {out_idx, in_idx, out_edge_flow_attr, in_edge_flow_attr};
    const auto &dst_cluster_flow = linked_cluster_flow_attr_.find(src_cluster.get());
    if (dst_cluster_flow != linked_cluster_flow_attr_.cend()) {
      dst_cluster_flow->second.emplace(cluster.get(), linked_attr);
    } else {
      std::unordered_map<const NodesCluster*, LinkedAttrInfo> dst_attr;
      dst_attr.emplace(cluster.get(), linked_attr);
      linked_cluster_flow_attr_[src_cluster.get()] = dst_attr;
    }
    GELOGD("Record flow edge from : parent: %s:%d -> cur: %s:%d", parent->GetName().c_str(), out_idx,
           current_node->GetName().c_str(), in_idx);
  }
  return GRAPH_SUCCESS;
}

void FlowGraphMergePolicy::InitAlignAttrs(const GraphPartitionerClusterDict &cluster_dict) {
  for (const auto &cluster : cluster_dict.GetAllClusters()) {
    const auto node = cluster->Nodes().front();
    DataFlowAlignAttr aligned_attr;
    int32_t interval = kDefaultAlignedInterval;
    (void)AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INPUTS_ALIGN_INTERVAL, interval);
    if (interval == kDefaultAlignedInterval) {
      GELOGD("Node:%s do not need set _inputs_align_attr.", node->GetName().c_str());
      continue;
    }
    const size_t input_num = node->GetOpDesc()->GetInputsSize();
    std::vector<int32_t> offsets(input_num, kDefaultAlignedOffset);
    (void)AttrUtils::GetListInt(node->GetOpDesc(), ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets);
    (void)aligned_attr.SetInterval(interval).SetOffset(offsets);
    node_aligned_attr_.emplace(cluster, aligned_attr);
  }
}

graphStatus FlowGraphMergePolicy::OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) {
  GE_ASSERT_GRAPH_SUCCESS(MergeAdjacentPolicy::OnTurnBegin(cluster_dict),
                          "[Call][MergeAdjacentPolicy::OnTurnBegin] failed.");
  // on turn begin, only one node in cluster
  InitAlignAttrs(cluster_dict);
  for (const auto &cluster : cluster_dict.GetAllClusters()) {
    const auto node = cluster->Nodes().front();
    if ((node->GetType() == NETOUTPUT) ||
        (node->GetType() == DATA)) {
      continue; // skip merge netoutput and data node
    }
    GE_ASSERT_GRAPH_SUCCESS(RecordFlowLinks(cluster, cluster_dict),
                            "[Record][FlowLinks] falied, node:%s.", cluster->Nodes().front()->GetName().c_str());
  }
  return GRAPH_SUCCESS;
}

bool FlowGraphMergePolicy::TryMerge(const NodesCluster &src, const NodesCluster &dst) {
  if (src.Nodes().front()->GetType() == DATA || src.Nodes().front()->GetType() == AIPPDATA) {
    GELOGD("Do not need to merge node:%s, type:%s", src.Nodes().front()->GetName().c_str(),
           src.Nodes().front()->GetType().c_str());
    return false;
  }
  if (dst.Nodes().front()->GetType() == NETOUTPUT) {
    GELOGD("Do not need to merge node:%s, type:%s", dst.Nodes().front()->GetName().c_str(),
           dst.Nodes().front()->GetType().c_str());
    return false;
  }
  // Check cycle
  bool can_merge = MergeAdjacentPolicy::TryMerge(src, dst);
  if (!can_merge) {
    GELOGD("There is a cycle between %zu and %zu.", src.Id(), dst.Id());
    return false;
  }
  auto linked_edge = linked_cluster_flow_attr_.find(&src);
  if (linked_edge != linked_cluster_flow_attr_.cend()) {
    auto attr = linked_edge->second.find(&dst);
    if (attr != linked_edge->second.cend()) {
      GELOGD("Split clusters by flow edge, as src_id=%zu and dst_id=%zu has flow attr.", src.Id(), dst.Id());
      return false;
    }
    for (const auto &to_merged_cluster_attr : linked_edge->second) {
      linked_cluster_flow_attr_[&dst].insert(to_merged_cluster_attr);
    }
    linked_cluster_flow_attr_.erase(&src);
  }
  return true;
}

std::string FlowGraphMergePolicy::PolicyDebugString(const NodesCluster &cluster) {
  std::stringstream ss;
  auto linked_edge = linked_cluster_flow_attr_.find(&cluster);
  if (linked_edge == linked_cluster_flow_attr_.cend()) {
    ss << "Cluster[" << cluster.Id() << "] do not have flow edge with other clusters.";
    return ss.str();
  }
  ss << "Cluster[" << cluster.Id() << "] has flow edge with |";
  for (auto const &linked_cluster : linked_cluster_flow_attr_[&cluster]) {
    ss << "Cluster[" << linked_cluster.first->Id() << "],";
  }
  ss << "|";
  return ss.str();
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/parallel_pipeline_merge_policy.h"
#include "graph/partition/graph_partitioner_cluster_dict.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/partition/partition_utils.h"
#include "common/checker.h"
#include "framework/common/types.h"

namespace ge {
namespace {
constexpr int32_t kInvalidStageIndex = -1;
}
graphStatus ParallelPipelineMergePolicy::OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) {
  GE_ASSERT_GRAPH_SUCCESS(MergeAdjacentPolicy::OnTurnBegin(cluster_dict),
                          "[Call][MergeAdjacentPolicy::OnTurnBegin] failed.");
  std::unordered_set<std::string> unique_stage_names;
  std::unordered_map<std::string, int32_t> stage_to_index;
  for (const auto &cluster : cluster_dict.GetAllClusters()) {
    const auto node = cluster->Nodes().front();
    if ((PartitionUtils::IsOutNode(node)) ||
        (node->GetType() == DATA)) {
      continue; // skip merge out node and data node
    }
    // on turn begin, only one node in cluster
    std::vector<std::string> stages;
    const auto &front_node = cluster->Nodes().front();
    GE_ASSERT_SUCCESS(PartitionUtils::GetStageNames(front_node, stages),
                      "[Call][GetStageNames] failed, node[%s].", front_node->GetName().c_str());
    GE_ASSERT_TRUE(stages.size() == kUniqueStageNameNum, "[Get][Attr] stage_names size on node: %s must be 1.",
                   front_node->GetName().c_str());
    if (unique_stage_names.insert(stages[0]).second) {
      stage_name_array_.emplace_back(stages[0]);
      stage_to_index[stages[0]] = static_cast<int32_t>(unique_stage_names.size()) - 1;
    }
    cluster_to_index_.emplace(cluster.get(), stage_to_index[stages[0]]);
    GELOGD("Make stage name[%s] to cluster[%zu], first node[%s]", stages[0].c_str(), cluster->Id(),
           cluster->Nodes().front()->GetName().c_str());
  }
  return SUCCESS;
}

bool ParallelPipelineMergePolicy::TryMerge(const NodesCluster &src, const NodesCluster &dst) {
  // Check cycle
  bool can_merge = MergeAdjacentPolicy::TryMerge(src, dst);
  if (!can_merge) {
    GELOGD("There is a cycle between %zu and %zu.", src.Id(), dst.Id());
    return false;
  }
  // Check same stage
  if ((GetNodesClusterIndex(src) != kInvalidStageIndex) &&
      (GetNodesClusterIndex(dst) != kInvalidStageIndex)) {
      return (GetNodesClusterIndex(src) == GetNodesClusterIndex(dst));
  }
  return false;
}

std::string ParallelPipelineMergePolicy::PolicyDebugString(const NodesCluster &cluster) {
  const auto index = GetNodesClusterIndex(cluster);
  if ((index > 0) && (static_cast<size_t>(index) < stage_name_array_.size())) {
    return "STAGE_NAME[" + stage_name_array_[index] + "]";
  }
  return "";
}

int32_t ParallelPipelineMergePolicy::GetNodesClusterIndex(const NodesCluster &cluster) const {
  const std::unordered_map<const NodesCluster *, int32_t>::const_iterator &cluster_iter =
      cluster_to_index_.find(&cluster);
  if (cluster_iter != cluster_to_index_.end()) {
    return cluster_iter->second;
  }
  return kInvalidStageIndex;
}
} // namespace ge

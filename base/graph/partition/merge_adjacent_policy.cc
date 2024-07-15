/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/partition/merge_adjacent_policy.h"
#include <queue>
namespace ge {
graphStatus MergeAdjacentPolicy::OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) {
  for (const auto &cluster : cluster_dict.GetAllClusters()) {
    cluster_to_min_.emplace(cluster.get(), cluster->Id());
    cluster_to_max_.emplace(cluster.get(), cluster->Id());
  }
  return GRAPH_SUCCESS;
}
// CanMerge + OnMergeCluster = TryMerge
bool MergeAdjacentPolicy::TryMerge(const NodesCluster &src, const NodesCluster &dst) {
  std::queue<const NodesCluster *> forward_reached;
  forward_reached.push(&src);
  size_t dst_max = cluster_to_max_[&dst];
  // Try merge other cluster to this cluster, ONLY if will not leads to a ring
  while (!forward_reached.empty()) {
    auto current_cluster = forward_reached.front();
    forward_reached.pop();
    for (const auto &cluster : current_cluster->Outputs()) {
      if (cluster_to_max_[cluster] == dst_max && current_cluster != &src) {
        return false;
      } else if (cluster_to_min_[cluster] < dst_max) {
        forward_reached.push(cluster);
      }
    }
  }
  cluster_to_max_[&src] = src.Id() > dst.Id() ? src.Id() : dst.Id();
  cluster_to_min_[&src] = src.Id() < dst.Id() ? src.Id() : dst.Id();
  return true;
}
}
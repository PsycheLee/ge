/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/partition/graph_partitioner_cluster_dict.h"
namespace ge {
void GraphPartitionerClusterDict::AddCluster(const NodesClusterPtr &cluster) {
  clusters_.emplace_back(cluster);
}

void GraphPartitionerClusterDict::SetNodeClusterPair(const NodePtr &node, const NodesClusterPtr &cluster) {
  nodes_2_cluster_[node] = cluster;
}

NodesClusterPtr GraphPartitionerClusterDict::GetNodeCluster(const NodePtr &node) const {
  const auto &pair = nodes_2_cluster_.find(node);
  if (pair == nodes_2_cluster_.cend()) {
    return nullptr;
  }
  return pair->second;
}
} // namespace ge
/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_CLUSTER_DICT_H
#define D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_CLUSTER_DICT_H

#include "graph/node.h"
#include "graph/partition/nodes_cluster.h"

namespace ge {
// who manage partitioner clusters map
class GraphPartitionerClusterDict {
 public:
  explicit GraphPartitionerClusterDict(const std::string &partitioner_name) : partitioner_name_(partitioner_name) {};
  ~GraphPartitionerClusterDict() = default;
  void AddCluster(const NodesClusterPtr &cluster);
  void SetNodeClusterPair(const NodePtr &node, const NodesClusterPtr &cluster);
  NodesClusterPtr GetNodeCluster(const NodePtr &node) const;
  const std::vector<NodesClusterPtr> &GetAllClusters() const {
    return clusters_;
  }
  void SwapClusters(std::vector<NodesClusterPtr> &swap_clusters) {
    clusters_.swap(swap_clusters);
  }
  const std::string &GetPartitionerName() const {
    return partitioner_name_;
  }
 private:
  // defined for clusters merge
  std::vector<NodesClusterPtr> clusters_;
  std::unordered_map<NodePtr, NodesClusterPtr> nodes_2_cluster_;
  std::string partitioner_name_;
};
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_CLUSTER_DICT_H

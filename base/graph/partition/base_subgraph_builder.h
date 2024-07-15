/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_H
#define D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_H

#include "graph/compute_graph.h"
#include "graph/partition/base_merge_policy.h"
#include "graph/partition/base_subgraph_build_policy.h"

namespace ge {
// who build subgraph
class BaseSubgraphBuilder {
 public:
  BaseSubgraphBuilder() = default;
  virtual ~BaseSubgraphBuilder() = default;
  virtual Status BuildSubgraph() = 0;
  // Set all members
  BaseSubgraphBuilder *SetRootGraph(const ComputeGraphPtr &root_graph) {
    root_graph_ = root_graph;
    return this;
  };
  BaseSubgraphBuilder *SetClustersDict(const GraphPartitionerClusterDict *clusters_dict) {
    clusters_dict_ = clusters_dict;
    return this;
  }
  BaseSubgraphBuilder *SetSubgraphBuilderPolicy(const BaseSubgraphBuildPolicy *build_policy) {
    build_policy_ = build_policy;
    return this;
  }
  BaseSubgraphBuilder *SetNodesCluster(const NodesClusterPtr &cluster) {
    cluster_ = cluster;
    return this;
  }
  const NodesClusterPtr &GetCluster() const {
    return cluster_;
  }
  const ComputeGraphPtr &GetRootGraph() const {
    return root_graph_;
  }
  NodesClusterPtr GetNodeCluster(const NodePtr &node) const {
    if (clusters_dict_ != nullptr) {
      return clusters_dict_->GetNodeCluster(node);
    }
    return nullptr;
  }
  const std::string &GetPartitionerName() const {
    return clusters_dict_->GetPartitionerName();
  }
  bool NeedMergeInputs() const {
    if (build_policy_ != nullptr) {
      return build_policy_->NeedMergeInputs();
    }
    return false;
  }
  bool IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const {
    if (build_policy_ != nullptr) {
      return build_policy_->IsNeedBuildSubgraph(cluster);
    }
    return false;
  }
 private:
  NodesClusterPtr cluster_{nullptr};
  ComputeGraphPtr root_graph_{nullptr};
  // not own, own by GraphPartitioner
  const BaseSubgraphBuildPolicy *build_policy_{nullptr};
  // not own, need partitioner_->GetCluster(node), when build relationship of clusters
  const GraphPartitionerClusterDict *clusters_dict_{nullptr};
};
}  // namespace ge
#endif  // D_BASE_SUBGRAPH_BUILDER_H

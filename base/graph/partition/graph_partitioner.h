/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_H
#define D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_H

#include "graph/compute_graph.h"
#include "graph/partition/base_merge_policy.h"
#include "graph/partition/base_subgraph_builder.h"
#include "graph/partition/base_subgraph_build_policy.h"

namespace ge {
// who need to partition subgraphs
class GraphPartitioner {
 public:
  GraphPartitioner(const std::string &partitioner_name,
                   const ComputeGraphPtr &root_graph,
                   std::unique_ptr<BaseSubgraphBuildPolicy> &builder_policy,
                   std::vector<std::unique_ptr<BaseMergePolicy>> &merge_policies) :
      root_graph_(root_graph),
      cluster_dict_(partitioner_name) {
    build_policy_ = std::move(builder_policy);
    for (auto &policy : merge_policies) {
      merge_policies_.emplace_back(std::move(policy));
    }
  };
  // Partition including InitClusters, InvokeOnTurnBeginPolicy, MergeClusters, SortClusters, BuildSubgraphs, five parts
  graphStatus Partition();
 private:
  void DebugMergeLog() const;
  graphStatus InitClusters();
  graphStatus InvokeOnTurnBeginPolicy();
  graphStatus MergeClusters();
  graphStatus SortClustersForBuildSubgraph();
  graphStatus BuildSubgraphs();
  ComputeGraphPtr root_graph_;
  // builder for subgraph of root_graph, and modify root_graph
  std::unique_ptr<BaseSubgraphBuilder> subgraph_builder_;
  // support multi merge policies
  std::vector<std::unique_ptr<BaseMergePolicy>> merge_policies_;
  // support only one build policy for build subgraph
  std::unique_ptr<BaseSubgraphBuildPolicy> build_policy_;
  // dictionary for node->cluster
  GraphPartitionerClusterDict cluster_dict_;
  size_t turn_ = 0UL;
};
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_H

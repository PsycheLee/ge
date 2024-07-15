/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_BUILDER_H
#define D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_BUILDER_H

#include "graph/compute_graph.h"
#include "graph/partition/base_merge_policy.h"
#include "graph/partition/base_subgraph_build_policy.h"
#include "graph/partition/graph_partitioner.h"

namespace ge {
// producer of partitioner
class GraphPartitionerBuilder {
 public:
  explicit GraphPartitionerBuilder(const ComputeGraphPtr &root_graph) : root_graph_(root_graph) {};
  GraphPartitionerBuilder &AppendMergePolicy(std::unique_ptr<BaseMergePolicy> &merge_policy);
  GraphPartitionerBuilder &SetSubgraphBuilderPolicy(std::unique_ptr<BaseSubgraphBuildPolicy> &build_policy);
  // create partitioner
  std::unique_ptr<GraphPartitioner> Build(const std::string &partitioner_name);
 private:
  ComputeGraphPtr root_graph_;
  // temporary own, when call Build ownership transfer
  std::vector<std::unique_ptr<BaseMergePolicy>> merge_policies_;
  std::unique_ptr<BaseSubgraphBuildPolicy> build_policy_;
};
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_GRAPH_PARTITIONER_BUILDER_H

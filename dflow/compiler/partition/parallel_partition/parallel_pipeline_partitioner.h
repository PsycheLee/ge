/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_COMPILE_PNE_PARTITION_PARALLEL_PARTITION_PIPELINE_PARTITIONER_H_
#define GE_COMPILE_PNE_PARTITION_PARALLEL_PARTITION_PIPELINE_PARTITIONER_H_

#include "graph/partition/graph_partitioner.h"
#include "graph/partition/graph_partitioner_builder.h"
#include "dflow/compiler/partition/parallel_partition/parallel_pipeline_merge_policy.h"
#include "dflow/compiler/partition/parallel_partition/parallel_pipeline_build_policy.h"
#include "dflow/compiler/partition/parallel_partition/parallel_strategy_parser.h"
namespace ge {
class ParallelPipelinePartitioner {
 public:
  ParallelPipelinePartitioner(const ge::ComputeGraphPtr &graph,
                              const std::string &pipeline_strategy,
                              bool is_auto_mode) :
        root_graph_(graph),
        strategy_parser_(pipeline_strategy),
        partitioner_builder_(graph),
        is_auto_mode_(is_auto_mode) {}
  graphStatus Partition();
  int32_t GetPipeStagesNum() const;
 private:
  std::unique_ptr<GraphPartitioner> GeneratePartitioner();
  bool IsPartitionNeeded() const;
  graphStatus PreProcessGraph();
  graphStatus MergeAllSingleStageNodes();
  graphStatus PrepareForInputNodes() const;
  graphStatus PrepareForOutputNodes() const;
  graphStatus PrepareForUnMarkedNodes() const;
  graphStatus PostProcessGraph();

  // duplicate nodes and data edges
  graphStatus DuplicateNodesAndDataEdge();
  graphStatus DuplicateNodes(const std::vector<std::string> &stage_names,
                             const NodePtr &clone_from,
                             std::vector<NodePtr> &clone_nodes) const;
  static graphStatus RelinkNodeAfterClone(const NodePtr &prototype_node,
                                          const std::map<NodePtr, std::vector<NodePtr>> &node_2_clone_nodes);
  static graphStatus RelinkChildNode(const OutDataAnchorPtr &out_data_anchor, const InDataAnchorPtr &input,
                                     const std::vector<NodePtr> &out_clone_nodes);
  static graphStatus RelinkCloneNode(const int32_t out_data_idx, const int32_t in_anchor_idx,
                                     const vector<NodePtr> &out_clone_nodes, const vector<NodePtr> &clone_nodes);
  static bool CheckNodeSameStage(const NodePtr &node1, const NodePtr &node2);

  // post process
  graphStatus ComplementStageNameToSubgraph(const ComputeGraphPtr &graph) const;
  graphStatus SetLogicDevToSubgraph(const ComputeGraphPtr &graph) const;
  std::unordered_set<NodePtr> nodes_from_data_;
  const ge::ComputeGraphPtr root_graph_;
  ParallelPipelineStrategyParser strategy_parser_;
  GraphPartitionerBuilder partitioner_builder_;
  bool is_auto_mode_;
};
} // namespace ge
#endif  // GE_COMPILE_PNE_PARTITION_PARALLEL_PARTITION_PIPELINE_PARTITIONER_H_

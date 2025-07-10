/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_COMPILER_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_PARTITIONER_H
#define D_COMPILER_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_PARTITIONER_H

#include <utility>
#include "graph/partition/graph_partitioner.h"
#include "graph/partition/graph_partitioner_builder.h"
#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_merge_policy.h"
#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_build_policy.h"
#include "dflow/compiler/partition/parallel_partition/parallel_strategy_parser.h"

namespace ge {
// HeterogeneousPartitioner acts on the root graph and splits the graph into NPU and HOST_ CPU and UDF
class HeterogeneousPartitioner {
 public:
  explicit HeterogeneousPartitioner(const ge::ComputeGraphPtr &graph)
      : root_graph_(graph), partitioner_builder_(graph) {}
  graphStatus Partition();

 private:
  std::unique_ptr<GraphPartitioner> GeneratePartitioner();
  bool IsPartitionNeeded() const;
  std::string GetPneEngineName(const NodePtr &node) const;
  std::string GetPartitionCalledEngineName(const ComputeGraphPtr &subgraph) const;
  graphStatus CheckInitEngine() const;
  graphStatus SetGraphEngineId(ComputeGraphPtr &cur_subgraph, const string &engine_id) const;
  static void SetHostGraphVarPlacement(const ComputeGraphPtr &graph);

  static bool IsNeedMerge(const NodePtr &partitionedcall);
  static graphStatus MergeDuplicateDataNodes(const ComputeGraphPtr &merged_subgraph,
                                             const std::vector<std::string> &datas_to_merge);
  static graphStatus MergeSubgraphsDatas(
      const std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data,
      const ComputeGraphPtr &merged_subgraph, const OpDescPtr &merge_partitioned_call_op);
  static graphStatus PreProcessForMergeSubgraphs(
      const std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data,
      const std::vector<ComputeGraphPtr> &need_merge_subgraphs, ComputeGraphPtr &merged_subgraph,
      OpDescPtr &merge_partitioned_call_op, std::vector<NodePtr> &need_merge_netoutputs);
  static graphStatus GetDataAndNetoutputRelation(
      const std::vector<ComputeGraphPtr> &need_merge_subgraphs,
      const NodePtr &root_netoutput,
      std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data,
      std::map<int32_t, std::pair<std::string, int32_t>> &root_netoutput_in_2_sub_node);
  static graphStatus GetRootNetoutputs(const ge::ComputeGraphPtr &root_graph,
                                       std::vector<NodePtr> &root_netoutput_nodes);
  static graphStatus MakeMergedPartitionedCallOp(const vector<NodePtr> &need_merge_netoutputs,
                                                 const OpDescPtr &merge_partitioned_call_op);
  static graphStatus MakeMergedSubNetOutputOp(const vector<NodePtr> &need_merge_netoutputs,
                                              OpDescPtr &merged_sub_netoutput_op,
                                              std::map<std::pair<std::string, int32_t>, int32_t> &sub_node_in_2_pc_out);
  static graphStatus MergeSubNetOutputs(const vector<NodePtr> &need_merge_netoutputs,
                                        const ComputeGraphPtr &merged_subgraph,
                                        std::map<std::pair<std::string, int32_t>, int32_t> &sub_node_in_2_pc_out);
  static graphStatus UpdateMergedNetOutputRelation(const vector<NodePtr> &need_merge_netoutputs,
                                                   const NodePtr &merged_netoutput);
  static graphStatus UpdatePartitionedCallControlAnchors(const std::set<NodePtr> &need_merge_partitioned_calls,
                                                         NodePtr &root_merged_partitioned_call);
  static graphStatus RelinkRootNetOutputInDataAnchors(
      const NodePtr &root_netoutput,
      const std::map<int32_t, std::pair<std::string, int32_t>> &root_netoutput_in_2_sub_node,
      const std::map<std::pair<std::string, int32_t>, int32_t> &sub_node_2_pc_out,
      NodePtr &root_merged_partitioned_call);
  // 更新partitionedcall到netoutput的连接关系
  //  1. 删除原有partitionedcall到netoutput的连接关系
  //  2. 构建root_merged_partitioned_call到root_net_out_put的连接关系
  static graphStatus RelinkRootDataAnchors(
      const ComputeGraphPtr &merged_subgraph,
      const std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data);
  graphStatus GetNeedMergePartitionedCalls(const NodePtr &root_netoutput,
                                           std::set<NodePtr> &need_merge_partitioned_calls,
                                           std::vector<ComputeGraphPtr> &need_merge_subgraphs,
                                           bool &is_merged) const;
  graphStatus DoMergeNPUSubgraphs();
  void RemovePartitionedCallsAndSubgraphs(const std::set<NodePtr> &need_merge_partitioned_calls,
                                          const std::vector<ComputeGraphPtr> &need_merge_subgraphs);

  // pre process for heterogeneous graphs
  graphStatus PreProcessGraph();
  // post process for heterogeneous graphs
  const ge::ComputeGraphPtr root_graph_;
  graphStatus PostProcessGraph();
  GraphPartitionerBuilder partitioner_builder_;
  std::map<std::string, std::shared_ptr<ComputeGraph>> names_to_subgraph_;
};
}  // namespace ge
#endif  // D_COMPILER_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_PARTITIONER_H

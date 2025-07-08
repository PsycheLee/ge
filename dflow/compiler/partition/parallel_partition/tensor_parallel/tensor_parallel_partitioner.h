/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_PARTITIONER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_PARTITIONER_H_

#include "graph/compute_graph.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/partition_state.h"

namespace ge {
namespace tp {
class TensorParallelPartitioner {
 public:
  explicit TensorParallelPartitioner(ComputeGraphPtr root_graph);
  ~TensorParallelPartitioner() = default;
  Status BuildShardedGraph(ComputeGraphPtr &sharded_root_graph);
  static Status ToDeviceId(const ComputeGraphPtr &root_graph, const DeviceIndex &device_index, std::string &device_id);
  Status ToDeviceIdAndEngine(const DeviceIndex &device_index, std::string &device_id_and_engine) const;
  void AddSelectedDeviceIndices(const std::vector<DeviceIndex> &device_indices);
  void SetPartitionInParallel(bool partition_in_parallel);
  void SetCacheWeightMap(const std::map<std::string, GeTensor> &weight_map);

 private:
  Status Initialize();
  static std::vector<DeviceIndex> GetDeviceIndices(
      const std::map<DeviceIndex, std::vector<int32_t>> &device_index_to_logic_device_id);
  Status InitForDeployMode(const std::map<DeviceIndex, std::vector<int32_t>> &device_index_to_logic_device_id);
  Status DoBuildShardedGraph(const ComputeGraph &src_graph, int32_t depth = 16);
  Status HandleHcomGroups();
  Status ClearAttrs() const;

  ComputeGraphPtr root_graph_;
  ComputeGraphPtr sharded_root_graph_;
  mutable PartitionState partition_state_;
};

class ShardedGraphBuilder {
 public:
  ShardedGraphBuilder(ComputeGraphPtr root_graph, PartitionState *partition_state);
  ~ShardedGraphBuilder() = default;
  Status BuildGraph(ComputeGraphPtr &sharded_root_graph);

 private:
  Status LinkPartitionedCallEdges(const ComputeGraphPtr &subgraph, const OpDescPtr &pc_op,
                                  const std::map<int32_t, NodePtr> &root_data_nodes, const bool link_data_anchor,
                                  NodePtr &out_node);
  void RegisterSubgraphToWrappedNode(const ComputeGraphPtr &subgraph, const NodePtr &out_node) const;
  void MakeSureHasNetOutputNode(const DeviceIndex &device_index, const ComputeGraphPtr &subgraph) const;
  Status WrapWithPartitionedCall(const ComputeGraphPtr &subgraph, const DeviceIndex &device_index, NodePtr &out_node);
  Status LinkSendRecvWithControlEdge(const ComputeGraphPtr &subgraph) const;
  Status HandleSubgraphData(const OpDescPtr &data_op,
                            const OpDescPtr &partitioned_call_op,
                            uint32_t parent_data_index,
                            NodePtr &root_data_node);
  static Status HandleSubgraphNetOutput(const OpDescPtr &op_desc, const OpDescPtr &partitioned_call_op);
  Status AddRootGroupNetOutput(const OpDescPtr &partitioned_call_op);
  NodePtr GetOrCreateNetOutput();
  static std::unique_ptr<DeviceIndex> GetSelectedDevice();
  static Status ReplacePlaceHolderWithData(const ComputeGraphPtr &subgraph,
                                           const std::vector<NodePtr> &placeholders,
                                           const OpDescPtr &partitioned_call_op,
                                           const int32_t parent_data_index);
  static Status ReplaceEndsWithNetOutput(const ComputeGraphPtr &subgraph,
                                         const OpDescPtr &partitioned_call_op,
                                         std::vector<NodePtr> &ends);
  static Status LinkToRootGroupData(const NodePtr &partitioned_call, const std::map<int32_t, NodePtr> &root_data_nodes);
  static Status HandlePldsWithData(std::vector<NodePtr> &place_holders,
                                   const int32_t data_index,
                                   const ComputeGraphPtr &subgraph);
  static Status HandleEndsWithNetOutPut(const ComputeGraphPtr &subgraph, std::vector<NodePtr> &ends);
  static Status HandleNetOutPutInputTensorDesc(std::vector<NodePtr> &ends,
                                               const ComputeGraphPtr &subgraph,
                                               OpDescPtr &netoutput_op,
                                               NodePtr &netoutput,
                                               int32_t &netoutput_index);
  static void GetAndSortEndpoints(const ComputeGraphPtr &subgraph,
                                  std::vector<NodePtr> &place_holders,
                                  std::vector<NodePtr> &ends);
  static Status CreateOpDesc(const std::string &op_name, const std::string &op_type, OpDescPtr &op_desc);
  Status LinkToRootGroupNetOutput(const NodePtr &partitioned_call, bool link_data_anchor);
  static Status LinkToPartitionedCallInput(NodePtr &node, NodePtr &partitioned_call);
  static Status LinkToPartitionedCallOutput(const ComputeGraphPtr &subgraph,
                                            const NodePtr &node,
                                            const NodePtr &partitioned_call);
  static Status HandlePartitionedCallInputs(const NodePtr &partitioned_call,
                                            const ComputeGraphPtr &subgraph,
                                            const std::map<int32_t, NodePtr> &root_data_nodes,
                                            bool link_to_root_data);
  Status HandlePartitionedCallOutputs(const ComputeGraphPtr &subgraph,
                                      bool link_to_root_netoutput,
                                      bool link_data_anchor,
                                      NodePtr &partitioned_call);
  static Status RemoveRedundantSubgraph(const ComputeGraphPtr &subgraph,
                                        const NodePtr &partitioned_call,
                                        const NodePtr &root_netoutput,
                                        bool &is_redundant);
  static void SetHostGraphVarPlacement(const ComputeGraphPtr &graph,
                                       const std::string &engine_type);
  Status RemoveRedundantSubgraphs(const NodePtr &root_netoutput);

  ComputeGraphPtr root_graph_;
  PartitionState *partition_state_;
  ComputeGraphPtr sharded_root_graph_;
  std::map<uint32_t, NodePtr> index_to_data_nodes_;
  NodePtr netoutput_node_;
  std::vector<NodePtr> nodes_to_add_control_edge_;
};
}  // namespace tp
}  // namespace ge
#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_PARTITIONER_H_

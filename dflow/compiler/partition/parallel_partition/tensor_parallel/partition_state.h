/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_PARTITION_STATE_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_PARTITION_STATE_H_

#include "graph/node.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/hcom_group_allocator.h"
#include "common/model/endpoint.h"
#include "common/thread_pool.h"

namespace ge {
namespace tp {
using NodeIo = std::pair<std::string, uint32_t>;
class NodeConnections {
 public:
  Status GetSourceInput(const DeviceIndex &device_index,
                        const NodeIo &dst_node_input,
                        NodeIo &src_node_output) const;

  Status RecordNodeConnection(const NodeIo &src_node,
                              const NodeIo &dst_node);

  Status RecordReshardedNodeConnection(const DeviceIndex &device_index,
                                       const NodeIo &src_node,
                                       const NodeIo &dst_node);

  static std::string ToString(const NodeIo &node_io);
 private:
  static Status DoAddConnection(const NodeIo &src_node, const NodeIo &dst_node, std::map<NodeIo, NodeIo> &connections);

  std::map<NodeIo, NodeIo> orig_connections_;
  mutable std::map<DeviceIndex, std::map<NodeIo, NodeIo>> resharded_connections_by_device_;
};

class PartitionState {
 public:
  ComputeGraphPtr GetOrCreateGraph(const DeviceIndex &device_index, const std::string &name);
  const std::map<std::string, std::map<DeviceIndex, ComputeGraphPtr>> &GetRootGraphs() const;
  Status GetSourceNodeAndOutputIndex(const DeviceIndex &device_index,
                                     const std::string &name,
                                     uint32_t input_index,
                                     NodePtr &src_node,
                                     uint32_t &output_index);
  void InitDeviceMesh(const std::vector<DeviceIndex> &device_list);
  void InitHcomGroupIndex();
  void RefreshHcomGroupIndex();
  int32_t GetDeviceId(const DeviceIndex &device_index) const;
  size_t NumDevices(const std::string &engine_type) const;
  bool IsNeeded(const DeviceIndex &device_index) const;
  bool IsSingleMode() const;
  void AddSelectedDeviceIndex(const DeviceIndex &device_index);
  std::vector<OutDataAnchorPtr> &MutableUniqueNodeSrcAnchors(std::string &unique_id);
  Status AddCtrlEdgeFromOrphanNodesToNetOutput(const ComputeGraphPtr &graph, const DeviceIndex &device_index) const;
  void AddEndpoint(const DeviceIndex &device_index,
                   const std::string &graph_name,
                   const Endpoint &endpoint);
  void SetEndpointSrcNode(const string &endpoint_tag, const NodePtr &src_node);
  void AddSendNode(const string &subgraph_name, const NodePtr &send_node);
  void AddRecvNode(const string &subgraph_name, const NodePtr &recv_node);
  // key1 : subgraph name, key2 : endpoint name, val : endpoint
  std::map<std::string, std::map<std::string, std::vector<Endpoint>>> GetAllEndpointsByGraphName() const;
  std::string GetOrCreateWorldGroup();
  const map<DeviceIndex, std::set<std::string>> &GetOrphanNodesNameByDevice() const;
  const NodePtr &GetEndpointSrcNode(std::string endpoint_tag);
  Status RenameAllEndpointsByGraphName();
  Status RenameEndpoints(std::vector<Endpoint> &endpoints);
  // used for multi-thread weight slice
  Status InitThreadPool(const bool is_heterogeneous_host);
  ThreadPool *GetThreadPool();
  std::vector<std::future<Status>> fut_rets;
  // key1 : sub_graph_name, value : vector<send_node>>
  std::map<std::string, std::vector<NodePtr>> subgraph_name_to_send_nodes;
  // key1 : sub_graph_name, value : vector<recv_node>>
  std::map<std::string, std::vector<NodePtr>> subgraph_name_to_recv_nodes;

 private:
  friend class NodeDeployer;
  friend class ReshardTaskHandler;
  friend class ReshardTaskContext;
  friend class ReshardApplier;
  friend class TensorParallelPartitioner;
  static std::atomic<int64_t> global_hcom_group_index_;
  HcomGroupAllocator hcom_group_allocator_;
  NodeConnections node_connections_;
  std::map<DeviceIndex, std::map<std::string, NodePtr>> all_nodes_by_device_;
  std::map<std::string, std::set<DeviceIndex>> node_to_devices_;
  std::map<DeviceIndex, NodePtr> device_id_node_by_device_;
  std::map<DeviceIndex, std::map<std::string, ComputeGraphPtr>> all_graphs_by_device_;
  std::map<std::string, std::map<DeviceIndex, ComputeGraphPtr>> root_graphs_;
  std::map<std::string, std::string> original_graph_names_;
  std::map<DeviceIndex, int32_t> device_index_to_device_id_;
  // device_index, graph_name, node_name, node
  std::map<DeviceIndex, std::map<std::string, std::map<std::string, std::set<NodePtr>>>> reshard_leaf_nodes_;
  std::set<DeviceIndex> selected_device_indices_;
  std::map<std::string, std::vector<OutDataAnchorPtr>> all_unique_nodes_src_anchors_;
  std::map<DeviceIndex, std::set<std::string>> orphan_nodes_names_by_device_;
  // key1 : device_index, key2 : org graph name, value : all endpoints
  std::map<DeviceIndex, std::map<std::string, std::vector<Endpoint>>> all_endpoint_by_device_;
  // key1 : device_index, value : logic_rank_id  ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID
  std::map<DeviceIndex, std::vector<int32_t>> device_index_to_logic_device_id_;
  // key1 : subgraph_name key2: device_index value: ordered_index
  std::map<std::string, std::map<DeviceIndex, std::atomic<int32_t>>> ordered_index_id_by_subgraph_;
  // key: endpoint_name + sr_tag, value : src_node of endpoint
  std::map<std::string, NodePtr> endpoint_to_src_node_;
  std::string world_group_name_;
  std::unique_ptr<ThreadPool> thread_pool_;
  bool partition_in_parallel_ = false;
  std::map<std::string, GeTensor> weight_map_;
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_PARTITION_STATE_H_

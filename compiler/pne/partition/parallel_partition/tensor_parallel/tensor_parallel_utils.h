/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_UTILS_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_UTILS_H_

#include <cstdint>
#include <vector>
#include "graph/node.h"
#include "graph/op_desc.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "graph/manager/graph_manager_utils.h"

namespace ge {
namespace tp {
class TensorParallelUtils {
 public:
  template<typename T>
  static T *DefaultPtr(T *value, T *default_value) {
    return value != nullptr ? value : default_value;
  }
  static std::vector<int64_t> GetTensorShardShape(const std::vector<DimSlice> &dim_slices);
  static Status GetDeviceIndex(const NodePtr &node, DeviceIndex &device_index);
  static Status AxisSlicesToTensorSlices(const std::vector<std::vector<DimSlice>> &axis_slices,
                                         std::vector<std::vector<DimSlice>> &tensor_slices);
  static Status ComputeTensorSlice(const ConstGeTensorPtr &tensor, const std::vector<DimSlice> &tensor_slice,
                                   GeTensorPtr &output_tensor);
  static int32_t FindCommGroup(const std::vector<CommGroup> &comm_groups, const DeviceIndex &device_index);
  static Status GetReshardAttr(const ConstNodePtr &node, std::unique_ptr<ReshardAttr> &reshard_attr);
  static Status GetDeviceDeployment(const OpDesc &op_desc, NodeDeployment &node_deployment);
  static std::string ShortKey(const DeviceIndex &device_index);
  static std::string DeviceListToString(const std::vector<DeviceIndex> &device_list);
  static std::string DeviceListToString(const std::set<DeviceIndex> &devices);
  static Status SetTensorValue(const std::vector<int64_t> &value, GeTensor &ge_tensor);
  static Status SetTensorValue(const std::vector<int32_t> &value, GeTensor &ge_tensor);
  static Status SetTensorValue(const int32_t value, GeTensor &ge_tensor);
  static Status InferShape(const NodePtr &node);
  static Status LinkAnchorsAndUpdateTensorDesc(const NodePtr &src_node, int32_t output_index,
                                               const NodePtr &dst_node, int32_t input_index);
  static Status AddControlEdge(const NodePtr &src_node, const NodePtr &dst_node);
  static bool IsConnectedViaQueue();
  static OpDesc::Vistor<GeTensorDescPtr> GetAllInputsDescPtr(const ConstOpDescPtr &op_desc);
  static bool IsVarsNodeDeployCompleted(const ComputeGraphPtr &root_graph);
  // call on dump mode
  static Status SerializeExtAttrsToShardGraph(const ComputeGraphPtr &root_graph);
  static Status DeserializeExtAttrsFromShardGraph(const ComputeGraphPtr &root_graph);
  // call on load mode
  static std::vector<DeviceIndex> GetDeviceIndices(const std::map<DeviceIndex, std::vector<int32_t>> &device_mapping);
  static std::vector<std::vector<DeviceIndex>> PrepareDeviceIndices(
      const std::map<DeviceIndex, std::vector<int32_t>> &device_mapping);
  static Status ParseTensorDeployment(const std::string tensor_deployment_str,
                                      const std::set<DeviceIndex> valid_device_indices,
                                      std::map<DeviceIndex, std::vector<DimSlice>> &tensor_shardings,
                                      bool &tensors_is_sharded);
  static Status ChangeSubgraphsOwnerShip(const ComputeGraphPtr &old_root_graph, const ComputeGraphPtr &new_root_graph,
                                         const ComputeGraphPtr &partition_graph);
  static Status CreateNetOutputOnHeterogeneousRootGraph(const ComputeGraphPtr &root_graph);
  static Status CollectNodesLinkWithNetOutput(const ComputeGraphPtr &root_graph, const OpDescPtr &netoutput_op,
                                              std::vector<NodePtr> &partitioned_call_nodes_link_data,
                                              std::vector<NodePtr> &partitioned_call_nodes_link_control);
  static Status GraphToSubgraphsByDeviceMesh(const ComputeGraphPtr &hete_root_graph,
                                             std::vector<ComputeGraphPtr> &subgraphs);
  static bool IsConstWeightHashConflict(const GeTensorPtr &cur_tensor, const NodePtr &cur_constant_node,
                                        const std::vector<NodePtr> &same_hash_constant_nodes,
                                        NodePtr &reuse_const_node);
  static Status ReuseWeightConstantNodesOnSameHash(
      const NodePtr &constant_node, const GeTensorPtr &tensor,
      std::map<ComputeGraphPtr, std::vector<NodePtr>> &graphs_to_constant_nodes,
      std::map<NodePtr, NodePtr> &node_to_exist_node, std::set<std::string> &reuse_weight_paths);
  static Status ReuseWeightByGraphsConstantNodes(
      const std::map<ComputeGraphPtr, std::vector<NodePtr>> &graphs_to_constant_nodes,
      std::set<std::string> &reuse_weight_paths);
  static Status MakeSureReuseNodeDumpWeight(const std::set<NodePtr> &first_record_nodes);
  static Status SetReusedExternalWeightAttr(const NodePtr &constant_node, const NodePtr &reuse_const_node,
                                            const size_t weight_size, std::set<std::string> &reuse_weight_paths);
  static Status SinkSubgraphsOwnerShipToPartitionGraph(const ComputeGraphPtr &root_graph);
  static Status RecoverShardedGraphs(const ComputeGraphPtr &root_graph);
  static bool IsParallelPartitioned(const ComputeGraphPtr &graph);
  static Status CacheConstWeight(const ComputeGraphPtr &graph, std::map<std::string, GeTensor> &weight_map);
  static Status SubgraphsToGraphByDeviceMesh(const std::vector<ComputeGraphPtr> &subgraphs,
                                             ComputeGraphPtr &hete_root_graph);
  static Status AddSubGraphNetOutputToRootGraph(const ComputeGraphPtr &root_graph, const NodePtr &sub_net_output,
                                                NodePtr &root_net_output);
  static Status AddSubGraphPartitionedCallToRootGraph(const ComputeGraphPtr &root_graph,
                                                      const ComputeGraphPtr &sub_graph, const NodePtr &sub_pc_node);
  static Status NormalizeDeviceMapping(const ComputeGraphPtr &compute_graph);
  static Status UpdateRootGraphExtAttrs(const ComputeGraphPtr &root_graph,
                                        const std::vector<ComputeGraphPtr> &subgraphs);
  template <typename T>
  static std::vector<T> ToVector(const OpDesc::Vistor<T> &visitor) {
    return std::vector<T>(visitor.begin(), visitor.end());
  }

  class NodeUniqueInserter {
   public:
    explicit NodeUniqueInserter(std::vector<NodePtr> &nodes);
    ~NodeUniqueInserter() = default;
    inline void Pushback(const NodePtr &node) {
      const auto key = node.get();
      if (unique_nodes_.find(key) == unique_nodes_.cend()) {
        nodes_.emplace_back(node);
        unique_nodes_.emplace(key);
      }
    }
   private:
    std::vector<NodePtr> &nodes_;
    std::unordered_set<const Node *> unique_nodes_;
  };
 private:
  static Status SerializeExtAttrsToOneGraph(const ComputeGraphPtr &graph);
  static Status DeserializeExtAttrsFromOneGraph(const ComputeGraphPtr &graph);
};
}  // namespace tp
}  // namespace ge
#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_UTILS_H_

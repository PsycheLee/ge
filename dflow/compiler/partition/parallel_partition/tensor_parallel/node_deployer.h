/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_NODE_DEPLOYER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_NODE_DEPLOYER_H_

#include "graph/compute_graph.h"
#include "graph/node.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/partition_state.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
class NodeDeployer {
 public:
  NodeDeployer(PartitionState *partition_state, NodePtr node);
  Status DeployNode();
  const std::map<DeviceIndex, NodePtr> &GetDeviceToNode() const;

 private:
  Status PrepareForDeploying();
  Status UpdateNodeInputs(const NodePtr &tp_node, const DeviceIndex &device_index);
  Status RecordNodeIoMapping();
  Status IndexReshardInfos();
  Status ReshardNodeOutputs(const DeviceIndex &device_index, const NodePtr &tp_node);
  NodePtr AddNode(ComputeGraph &compute_graph, const OpDescPtr &op_desc, const DeviceIndex &device_index);
  Status RecoverWeightFromCache(const OpDescPtr &tp_op_desc);
  Status RecordNewNode(NodePtr &new_const_node, const DeviceIndex &device_index);
  Status UpdateOutputShapes(const DeviceIndex &device_index, const NodePtr &tp_node);
  Status UpdateOutputForConstOp(const DeviceIndex &device_index, NodePtr &tp_node);
  static Status UpdateWeightForConst(const DeviceIndex &device_index, const std::vector<DimSlice> &current_sharding,
                                     const ConstGeTensorPtr &value_tensor, const OpDescPtr &tp_op_desc);
  Status CommitSlicingTaskForFileConstant(const DeviceIndex &device_index,
                                          const std::vector<DimSlice> &current_sharding,
                                          const std::vector<int64_t> &new_shape, NodePtr &tp_node);
  Status CommitSlicingTaskForConstant(const DeviceIndex &device_index, const std::vector<DimSlice> &current_sharding,
                                      const std::vector<int64_t> &new_shape, const NodePtr &tp_node);
  static std::string GetFileConstantShardInfo(const std::string &file_path, const std::vector<DimSlice> &dim_slices);
  static Status SetSlicingNameBySharding(const std::vector<DimSlice> &current_sharding, const NodePtr &tp_node);
  Status ParseTensorDeployments(const std::vector<GeTensorDescPtr> &tensor_descs,
                                std::vector<std::map<DeviceIndex, std::vector<DimSlice>>> &tensor_shardings,
                                std::vector<bool> &tensors_is_sharded);
  static void UpdateTensorDesc(GeTensorDesc &tensor_desc,
                               const DeviceIndex &device_index,
                               std::map<DeviceIndex, std::vector<DimSlice>> &device_to_tensor_shard);
  Status LinkControlToReshardDstNodes(const NodePtr &tp_node, const NodePtr &cur_dev_src_node,
                                      const DeviceIndex &device_index, const std::set<NodePtr> &src_control_nodes,
                                      const std::map<std::string, NodePtr> &names_to_nodes);
  Status LinkControlAnchors(const NodePtr &tp_node, const DeviceIndex &device_index);
  Status UpdateRefDataTensorDescSize(const NodePtr &tp_node);
  static std::vector<NodePtr> GetReshardRootNodes(const Node &tp_node);
  static std::vector<NodePtr> GetControlDstNodes(const NodePtr &ctrl_node,
                                                 const NodePtr &tp_node,
                                                 const std::vector<NodePtr> &reshard_root_nodes);
  static void RemoveAndLog(const NodePtr &node, const NodePtr &src_ctrl_node, std::vector<NodePtr> &reshard_root_nodes);
  static bool IsRefOutput(const OpDescPtr &src_op_desc, const int32_t output_index);
  static Status UpdateFileConstantOutput(bool convert_to_const, OpDescPtr &tp_op, const std::vector<int64_t> &new_shape);

  PartitionState *partition_state_;
  NodePtr orig_node_;
  std::string orig_graph_name_;

  std::unique_ptr<ReshardAttr> reshard_attr_;
  std::map<DeviceIndex, std::map<uint32_t, std::vector<const OutputReshardRes *>>> reshard_res_map_;
  NodeDeployment node_deployment_;
  std::set<DeviceIndex> valid_device_indices_;
  std::vector<std::map<DeviceIndex, std::vector<DimSlice>>> tensor_sharding_by_input_;
  std::vector<std::map<DeviceIndex, std::vector<DimSlice>>> tensor_sharding_by_output_;
  std::vector<bool> inputs_is_sharded_;
  std::vector<bool> outputs_is_sharded_;
  std::map<DeviceIndex, NodePtr> device_to_node_;
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_NODE_DEPLOYER_H_

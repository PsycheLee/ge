/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_TASK_HANDLER_H_

#include "external/ge/ge_api_error_codes.h"
#include "graph/anchor.h"
#include "graph/compute_graph.h"
#include "graph/node.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/partition_state.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/local_partition_state.h"

namespace ge {
namespace tp {
class ReshardTaskContext {
 public:
  using SrcAnchor = OutDataAnchorPtr;
  size_t NumInputs() const;

  void SetSrcAnchorsFromNode(const Node &node);
  void SetSrcAnchors(const std::vector<SrcAnchor> &src_anchors);
  SrcAnchor GetSrcAnchor(size_t index = 0U) const;
  const std::vector<SrcAnchor> &GetSrcAnchors() const;

  void SetOutputNode(const NodePtr &output_node);
  const NodePtr &GetOutputNode() const;

  void SetCommTask(const CommTask *comm_task);
  const CommTask *GetCommTask() const;

  void SetCommTaskId(const int32_t comm_task_id);
  int32_t GetCommTaskId() const;

  NodePtr GetSrcNode(size_t index = 0U) const;
  ConstGeTensorDescPtr GetSrcTensorDesc(size_t index = 0U) const;

  NodePtr AddNode(const OpDescPtr &op_desc, const DeviceIndex *device_index = nullptr);
  Status LinkSrcAnchorTo(size_t index, const InDataAnchorPtr &dst_anchor) const;
  Status LinkSrcAnchorTo(const InDataAnchorPtr &dst_anchor) const;

  std::string GetOrCreateHcomGroup(const std::vector<DeviceIndex> &device_indices,
                                   const std::string &comm_key = "",
                                   bool order_sensitive = true);
  void AddUsedGroup(const std::string &group_name) const;

  int32_t GetDeviceId(const DeviceIndex &device_index) const;

  size_t NumDevices() const;

  void SetDeviceIndex(const DeviceIndex *device_index);
  const DeviceIndex *GetDeviceIndex() const;
  void SetOriginalGraphName(const std::string &original_graph_name);
  void SetPartitionState(PartitionState *partition_state);
  void SetLocalPartitionState(LocalPartitionState *local_partition_state);
  void SetTaskContextLocalFlag(bool is_local = false) {
    is_local_ = is_local;
  }
  ComputeGraphPtr GetRootGraph();
  std::vector<OutDataAnchorPtr> &MutableUniqueNodeSrcAnchors(std::string &unique_id) const;

  const map<DeviceIndex, std::vector<int32_t>> &GetDeviceIndexToLogicDeviceId() const;
  ComputeGraphPtr GetOrCreateGraph(const DeviceIndex *dev_index) const;
  std::string GetOrCreateWorldGroup() const;
  int32_t GenOrderedIndexId(const CommPair &comm_pair, const std::string &graph_name) const;
  void SetEndpointSrcNode(const string &endpoint_tag, const NodePtr &src_node) const;
  void AddEndpoint(const Endpoint &endpoint, const DeviceIndex &device_index);

  // this two function is use to record Send/Recv Op, and link the control anchor between
  // them(LinkSendRecvWithControlEdge) to keep the execute in order
  void AddSendNode(const string &subgraph_name, const NodePtr &send_node) const;
  void AddRecvNode(const string &subgraph_name, const NodePtr &recv_node) const;

 private:
  friend class ReshardTaskHandler;
  const CommTask *comm_task_ = nullptr;
  int32_t comm_task_id_ = 0;
  PartitionState *partition_state_ = nullptr;
  LocalPartitionState *local_partition_state_ = nullptr;
  std::vector<SrcAnchor> src_anchors_;
  NodePtr output_node_;
  std::string original_graph_name_;
  const DeviceIndex *device_index_;
  bool is_local_ = false;
};

class ReshardTaskHandler {
 public:
  ReshardTaskHandler() = default;
  virtual ~ReshardTaskHandler() = default;
  void SetContext(ReshardTaskContext *context);
  virtual Status HandleReshardTask() = 0;
  static std::string GenerateUniqueId();

 protected:
  NodePtr GetOrCreateConstDataForDeviceId() const;

  static Status CreateOpDesc(const std::string &op_name, const std::string &op_type, OpDescPtr &op_desc);

  static GeTensorDesc CreateTensorDesc(const GeTensorDesc &src_tensor_desc, const bool keep_format = false);

  std::string GetNameSuffix() const;

  Status AddConstNode(const GeTensorPtr &ge_tensor, NodePtr &node) const;

 protected:
  ReshardTaskContext *context_ = nullptr;
};

class DefaultReshardTaskHandler : public ReshardTaskHandler {
 public:
  Status HandleReshardTask() override;

 protected:
  virtual Status CreateReshardOp(OpDescPtr &op_desc) = 0;
  virtual Status GetSrcAnchors(const std::vector<NodePtr> &nodes, std::vector<OutDataAnchorPtr> &src_anchors);
  virtual Status AddConstantNodes(std::vector<NodePtr> &nodes) {
    (void)nodes;
    return SUCCESS;
  }
  static Status LinkAnchors(const NodePtr &reshard_node, const std::vector<OutDataAnchorPtr> &src_anchors);
  static Status UpdateInputDesc(const OpDescPtr &reshard_op, const std::vector<OutDataAnchorPtr> &src_anchors);
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_TASK_HANDLER_H_

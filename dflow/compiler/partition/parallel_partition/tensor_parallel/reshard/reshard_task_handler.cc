/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "external/graph/operator_factory.h"
#include "framework/common/debug/log.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
ReshardTaskContext::SrcAnchor ReshardTaskContext::GetSrcAnchor(size_t index) const {
  GE_ASSERT_TRUE(index < src_anchors_.size(), "index (%zu) out of range [0, %zu)", index, src_anchors_.size());
  return src_anchors_[index];
}

const std::vector<ReshardTaskContext::SrcAnchor> &ReshardTaskContext::GetSrcAnchors() const {
  return src_anchors_;
}

NodePtr ReshardTaskContext::GetSrcNode(size_t index) const {
  auto src_anchor = GetSrcAnchor(index);
  GE_ASSERT_NOTNULL(src_anchor);
  return src_anchor->GetOwnerNode();
}

const NodePtr &ReshardTaskContext::GetOutputNode() const {
  return output_node_;
}

void ReshardTaskContext::SetOutputNode(const NodePtr &output_node) {
  output_node_ = output_node;
}

size_t ReshardTaskContext::NumInputs() const {
  return src_anchors_.size();
}

void ReshardTaskContext::SetSrcAnchors(const std::vector<SrcAnchor> &src_anchors) {
  src_anchors_ = src_anchors;
}

void ReshardTaskContext::SetSrcAnchorsFromNode(const Node &node) {
  std::vector<OutDataAnchorPtr> src_anchors;
  for (const auto &out_anchor : node.GetAllOutDataAnchors()) {
    src_anchors_.emplace_back(out_anchor);
  }
}

ComputeGraphPtr ReshardTaskContext::GetOrCreateGraph(const DeviceIndex *dev_index) const {
  return partition_state_->GetOrCreateGraph(*dev_index, original_graph_name_);
}

NodePtr ReshardTaskContext::AddNode(const OpDescPtr &op_desc, const DeviceIndex *device_index) {
  int64_t src_node_id = 0;
  const auto &src_node = GetSrcNode();
  if (src_node != nullptr) {
    const auto &src_op_desc = src_node->GetOpDesc();
    bool is_backward = false;
    if (AttrUtils::GetBool(src_op_desc, ATTR_NAME_BACKWARD, is_backward)) {
      (void) AttrUtils::SetBool(op_desc, ATTR_NAME_BACKWARD, is_backward);
    }
    bool is_optimizer = false;
    if (AttrUtils::GetBool(src_op_desc, ATTR_NAME_OPTIMIZER, is_optimizer)) {
      (void) AttrUtils::SetBool(op_desc, ATTR_NAME_OPTIMIZER, is_optimizer);
    }
    src_node_id = src_op_desc->GetId();
  }
  ComputeGraphPtr graph = nullptr;
  if (is_local_ && (local_partition_state_ != nullptr)) {
    graph = local_partition_state_->GetLocalGraph();
  } else {
    const auto *dev_index = TensorParallelUtils::DefaultPtr(device_index, device_index_);
    GE_ASSERT_NOTNULL(dev_index);
    const auto &json_str = TensorParallelAttrs::ToJson(*dev_index);
    GE_ASSERT_TRUE(AttrUtils::SetStr(op_desc, ATTR_NAME_DEVICE_INDEX, json_str),
                   "[%s] Failed to set attr device_index",
                   op_desc->GetName().c_str());
    graph = partition_state_->GetOrCreateGraph(*dev_index, original_graph_name_);
  }
  GE_ASSERT_NOTNULL(graph);
  auto node = graph->AddNode(op_desc);
  op_desc->SetId(src_node_id);
  return node;
}

ConstGeTensorDescPtr ReshardTaskContext::GetSrcTensorDesc(size_t index) const {
  auto src_anchor = GetSrcAnchor(index);
  GE_ASSERT_NOTNULL(src_anchor);
  return src_anchor->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(src_anchor->GetIdx());
}

Status ReshardTaskContext::LinkSrcAnchorTo(size_t index, const InDataAnchorPtr &dst_anchor) const {
  auto src_anchor = GetSrcAnchor(index);
  GE_ASSERT_NOTNULL(src_anchor);
  GE_CHK_GRAPH_STATUS_RET(src_anchor->LinkTo(dst_anchor), "Failed to link anchors");
  return SUCCESS;
}

Status ReshardTaskContext::LinkSrcAnchorTo(const InDataAnchorPtr &dst_anchor) const {
  return LinkSrcAnchorTo(0U, dst_anchor);
}

std::string ReshardTaskContext::GetOrCreateHcomGroup(const std::vector<DeviceIndex> &device_indices,
                                                     const std::string &comm_key,
                                                     bool order_sensitive) {
  const auto &key = comm_key.empty() ? original_graph_name_ : comm_key;
  return partition_state_->hcom_group_allocator_.GetOrCreateHcomGroup(device_indices, key, order_sensitive);
}

void ReshardTaskContext::AddUsedGroup(const string &group_name) const {
  return partition_state_->hcom_group_allocator_.AddUsedGroup(group_name);
}

void ReshardTaskContext::SetPartitionState(PartitionState *partition_state) {
  partition_state_ = partition_state;
}

void ReshardTaskContext::SetLocalPartitionState(LocalPartitionState *local_partition_state) {
  local_partition_state_ = local_partition_state;
}

const CommTask *ReshardTaskContext::GetCommTask() const {
  return comm_task_;
}

void ReshardTaskContext::SetCommTask(const CommTask *comm_task) {
  comm_task_ = comm_task;
}

void ReshardTaskContext::SetCommTaskId(const int32_t comm_task_id) {
  comm_task_id_ = comm_task_id;
}

int32_t ReshardTaskContext::GetCommTaskId() const {
  return comm_task_id_;
}

void ReshardTaskContext::SetDeviceIndex(const DeviceIndex *device_index) {
  device_index_ = device_index;
}

const DeviceIndex *ReshardTaskContext::GetDeviceIndex() const {
  return device_index_;
}

void ReshardTaskContext::SetOriginalGraphName(const std::string &original_graph_name) {
  original_graph_name_ = original_graph_name;
}

int32_t ReshardTaskContext::GetDeviceId(const DeviceIndex &device_index) const {
  return partition_state_->GetDeviceId(device_index);
}

size_t ReshardTaskContext::NumDevices() const {
  return partition_state_->NumDevices(device_index_->engine_type);
}

ge::ComputeGraphPtr ge::tp::ReshardTaskContext::GetRootGraph() {
  auto tp_parent_graph = partition_state_->GetOrCreateGraph(*device_index_, original_graph_name_);
  GE_ASSERT_NOTNULL(tp_parent_graph);
  auto root_graph = GraphUtils::FindRootGraph(tp_parent_graph);
  GE_ASSERT_NOTNULL(root_graph);
  return root_graph;
}

std::vector<OutDataAnchorPtr> &ReshardTaskContext::MutableUniqueNodeSrcAnchors(std::string &unique_id) const {
  return partition_state_->MutableUniqueNodeSrcAnchors(unique_id);
}

int32_t ReshardTaskContext::GenOrderedIndexId(const CommPair &comm_pair, const std::string &graph_name) const {
  // setattr index_id to keep the order of endpoint (place_holder and end node)
  int32_t ordered_index_id = -1;
  if (comm_pair.src_device_index.engine_type == PNE_ID_CPU) {
    ordered_index_id = partition_state_->ordered_index_id_by_subgraph_[graph_name][comm_pair.src_device_index]++;
  } else if (comm_pair.dst_device_index.engine_type == PNE_ID_CPU) {
    ordered_index_id = partition_state_->ordered_index_id_by_subgraph_[graph_name][comm_pair.dst_device_index]++;
  }
  return ordered_index_id;
}

const map<DeviceIndex, std::vector<int32_t>> &ReshardTaskContext::GetDeviceIndexToLogicDeviceId() const {
  return partition_state_->device_index_to_logic_device_id_;
}

void ReshardTaskContext::SetEndpointSrcNode(const string &endpoint_tag, const NodePtr &src_node) const {
  partition_state_->SetEndpointSrcNode(endpoint_tag, src_node);
}

void ReshardTaskContext::AddEndpoint(const Endpoint &endpoint, const DeviceIndex &device_index) {
  partition_state_->AddEndpoint(device_index, original_graph_name_, endpoint);
}

std::string ReshardTaskContext::GetOrCreateWorldGroup() const {
  return partition_state_->GetOrCreateWorldGroup();
}

void ReshardTaskContext::AddSendNode(const string &subgraph_name, const NodePtr &send_node) const {
  partition_state_->AddSendNode(subgraph_name, send_node);
}

void ReshardTaskContext::AddRecvNode(const string &subgraph_name, const NodePtr &recv_node) const {
  partition_state_->AddRecvNode(subgraph_name, recv_node);
}

NodePtr ReshardTaskHandler::GetOrCreateConstDataForDeviceId() const {
  auto src_node = context_->GetSrcNode();
  auto &node = context_->partition_state_->device_id_node_by_device_[*context_->GetDeviceIndex()];
  if (node == nullptr) {
    const auto &const_data_op = MakeShared<OpDesc>("__device_index" + GetNameSuffix(), "ConstData");
    GE_ASSERT_NOTNULL(const_data_op);
    GeTensorDesc tensor_desc{};
    tensor_desc.SetDataType(DT_INT64);
    GE_ASSERT_GRAPH_SUCCESS(const_data_op->AddOutputDesc("y", tensor_desc), "Failed to add output desc");
    (void) AttrUtils::SetStr(const_data_op, "key", "device_id");
    const auto &root_graph_by_device = context_->GetRootGraph();
    GE_ASSERT_NOTNULL(root_graph_by_device);
    auto const_data_node = root_graph_by_device->AddNode(const_data_op);
    GE_ASSERT_NOTNULL(const_data_node);
    node = std::move(const_data_node);
  }

  GE_ASSERT_NOTNULL(src_node);
  if (src_node->GetOwnerComputeGraph() != node->GetOwnerComputeGraph()) {
    GELOGE(UNSUPPORTED, "Link root data from subgraph is not supported yet, root_graph = %s, subgraph = %s",
           node->GetOwnerComputeGraph()->GetName().c_str(),
           src_node->GetOwnerComputeGraph()->GetName().c_str());
    return nullptr;
  }
  return node;
}

Status ReshardTaskHandler::CreateOpDesc(const std::string &op_name, const std::string &op_type, OpDescPtr &op_desc) {
  auto node_op = ge::OperatorFactory::CreateOperator(op_name.c_str(), op_type.c_str());
  GE_CHK_BOOL_RET_STATUS(!node_op.IsEmpty(), FAILED, "get op from OperatorFactory fail. opType: %s", op_type.c_str());
  node_op.BreakConnect();
  GELOGD("get op from OperatorFactory success. opType: %s", op_type.c_str());
  op_desc = ge::OpDescUtils::GetOpDescFromOperator(node_op);
  GE_CHECK_NOTNULL(op_desc, "Filed to GetOpDescFromOperator");
  return SUCCESS;
}

GeTensorDesc ReshardTaskHandler::CreateTensorDesc(const GeTensorDesc &src_tensor_desc, const bool keep_format) {
  GeTensorDesc tensor_desc = src_tensor_desc;
  for (const auto &name_and_attr : src_tensor_desc.GetAllAttrs()) {
    (void) tensor_desc.DelAttr(name_and_attr.first);
  }
  if (!keep_format) {
    tensor_desc.SetFormat(FORMAT_ND);
    tensor_desc.SetOriginFormat(FORMAT_ND);
  }
  return tensor_desc;
}

void ReshardTaskHandler::SetContext(ReshardTaskContext *context) {
  context_ = context;
}

std::string ReshardTaskHandler::GenerateUniqueId() {
  static std::atomic<uint64_t> id_generator;
  static const auto kMaxLen = std::to_string(std::numeric_limits<uint64_t>::max()).size();
  const auto id = ++id_generator;
  auto id_str = std::to_string(id);
  return std::string(kMaxLen - id_str.size(), '0') + id_str;
}

std::string ReshardTaskHandler::GetNameSuffix() const {
  if ((context_ != nullptr) && context_->is_local_) {
    const auto &graph = context_->local_partition_state_->GetLocalGraph();
    std::string subgraph_name;
    if ((graph != nullptr) && (graph->GetParentGraph() != nullptr)) {
      subgraph_name = graph->GetName();
    }
    return subgraph_name + kGraphSlicingSuffix + std::to_string(context_->GetCommTaskId());
  }
  return "_by_reshard_" + GenerateUniqueId();
}

Status ReshardTaskHandler::AddConstNode(const GeTensorPtr &ge_tensor, NodePtr &node) const {
  const auto &op_desc = OpDescUtils::CreateConstOpZeroCopy(ge_tensor);
  op_desc->SetName("const" + GetNameSuffix());
  GE_CHECK_NOTNULL(op_desc);
  node = context_->AddNode(op_desc);
  GE_CHECK_NOTNULL(node);
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(node));
  return SUCCESS;
}

Status DefaultReshardTaskHandler::HandleReshardTask() {
  OpDescPtr reshard_op;
  GE_CHK_STATUS_RET(CreateReshardOp(reshard_op), "Failed to create reshard op");
  std::vector<NodePtr> const_nodes;
  GE_CHK_STATUS_RET(AddConstantNodes(const_nodes), "Failed to add constant node");

  std::vector<OutDataAnchorPtr> src_anchors;
  GE_CHK_STATUS_RET(GetSrcAnchors(const_nodes, src_anchors), "Failed to get src anchors");

  GE_CHK_STATUS_RET(UpdateInputDesc(reshard_op, src_anchors), "Failed to update input tensor desc");
  auto reshard_node = context_->AddNode(reshard_op);
  GE_CHECK_NOTNULL(reshard_node);
  GE_CHK_STATUS_RET(LinkAnchors(reshard_node, src_anchors),
                    "[%s] failed to link input anchors",
                    reshard_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::InferShape(reshard_node),
                    "[%s] Failed to infershape",
                    reshard_node->GetName().c_str());
  context_->SetOutputNode(reshard_node);
  return SUCCESS;
}

Status DefaultReshardTaskHandler::GetSrcAnchors(const std::vector<NodePtr> &nodes,
                                                std::vector<OutDataAnchorPtr> &src_anchors) {
  src_anchors = context_->GetSrcAnchors();
  for (const auto &node : nodes) {
    auto out_data_anchor = node->GetOutDataAnchor(0);
    GE_CHECK_NOTNULL(out_data_anchor);
    src_anchors.emplace_back(std::move(out_data_anchor));
  }
  return SUCCESS;
}

Status DefaultReshardTaskHandler::LinkAnchors(const NodePtr &reshard_node,
                                              const std::vector<OutDataAnchorPtr> &src_anchors) {
  for (size_t i = 0U; i < src_anchors.size(); ++i) {
    const auto &src_anchor = src_anchors[i];
    GE_CHECK_NOTNULL(src_anchor);
    const auto &dst_anchor = reshard_node->GetInDataAnchor(static_cast<int32_t>(i));
    GE_CHECK_NOTNULL(dst_anchor);
    GE_CHK_GRAPH_STATUS_RET(src_anchor->LinkTo(dst_anchor), "Failed to link anchors");
  }
  return SUCCESS;
}

Status DefaultReshardTaskHandler::UpdateInputDesc(const OpDescPtr &reshard_op,
                                                  const std::vector<OutDataAnchorPtr> &src_anchors) {
  GE_CHK_BOOL_RET_STATUS(reshard_op->GetAllInputsSize() == src_anchors.size(),
                         FAILED,
                         "expect %zu input, but got %zu",
                         src_anchors.size(), reshard_op->GetAllInputsSize());

  uint32_t input_index = 0U;
  for (const auto &src_anchor : src_anchors) {
    GE_CHECK_NOTNULL(src_anchor);
    const auto &peer_node = src_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(peer_node);
    const auto &op_desc = peer_node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    auto src_tensor_desc = op_desc->GetOutputDescPtr(src_anchor->GetIdx());
    GE_CHECK_NOTNULL(src_tensor_desc);
    GeTensorDesc clean_tensor_desc = CreateTensorDesc(*src_tensor_desc);
    GE_CHK_GRAPH_STATUS_RET(reshard_op->UpdateInputDesc(input_index, clean_tensor_desc),
                            "[%s] Failed update input desc, index = %u", reshard_op->GetName().c_str(), input_index);
    ++input_index;
  }
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

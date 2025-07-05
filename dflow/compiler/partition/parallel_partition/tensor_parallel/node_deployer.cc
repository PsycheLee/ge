/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/node_deployer.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "framework/common/types.h"
#include "framework/common/debug/log.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "inc/kernel_factory.h"
#include "inc/kernel.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_applier.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "graph/ge_context.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/file_constant_slice_utils.h"
#include "utils/extern_math_util.h"

namespace ge {
namespace tp {
namespace {
constexpr int32_t kDefaultDataInputIndex = 0;
constexpr int32_t kSplitDataInputIndex = 1;
}  // namespace

NodeDeployer::NodeDeployer(PartitionState *partition_state, NodePtr node)
    : partition_state_(partition_state), orig_node_(std::move(node)) {
}

Status NodeDeployer::UpdateRefDataTensorDescSize(const NodePtr &tp_node) {
  if (tp_node->GetType() != ge::REFDATA) {
    return ge::SUCCESS;
  }
  const auto op_desc = tp_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  const auto &input_tensor_desc = op_desc->MutableInputDesc(0U);
  const auto &output_tensor_desc = op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(input_tensor_desc);
  GE_ASSERT_NOTNULL(output_tensor_desc);
  uint32_t dtype_len = 0U;
  GE_ASSERT_TRUE(TypeUtils::GetDataTypeLength(output_tensor_desc->GetDataType(), dtype_len),
                 "Get data type len failed");
  int64_t tensor_size = 0L;
  GE_ASSERT_TRUE(
      !MulOverflow(static_cast<int64_t>(dtype_len), output_tensor_desc->GetShape().GetShapeSize(), tensor_size));
  TensorUtils::SetSize(*input_tensor_desc, tensor_size);
  TensorUtils::SetSize(*output_tensor_desc, tensor_size);

  GELOGD("update tensor desc size success, node:%s, tensor_desc size:%ld", tp_node->GetName().c_str(), tensor_size);
  return SUCCESS;
}

Status NodeDeployer::DeployNode() {
  GELOGD("[%s] process started", orig_node_->GetName().c_str());
  GE_CHK_STATUS_RET(PrepareForDeploying(), "[%s] Failed to pre-deploy node", orig_node_->GetName().c_str());
  orig_graph_name_ = orig_node_->GetOwnerComputeGraph()->GetName();
  // parse reshard info
  for (const auto &device_index : node_deployment_.devices) {
    if (!partition_state_->IsNeeded(device_index)) {
      continue;
    }
    const auto &parent_graph = partition_state_->GetOrCreateGraph(device_index, orig_graph_name_);
    GE_CHECK_NOTNULL(parent_graph);
    GELOGD("node:%s, device_index:%s, parent_graph:%s, orig_graph_name_:%s",
           orig_node_->GetName().c_str(),
           device_index.DebugString().c_str(),
           parent_graph->GetName().c_str(),
           orig_graph_name_.c_str());
    // add node per-device
    NodePtr tp_node = AddNode(*parent_graph, orig_node_->GetOpDesc(), device_index);
    GE_CHECK_NOTNULL(tp_node);
    // update node input tensor desc
    GE_CHK_STATUS_RET(UpdateNodeInputs(tp_node, device_index),
                      "[%s] Failed to update node inputs",
                      orig_node_->GetName().c_str());
    GE_CHK_STATUS_RET(LinkControlAnchors(tp_node, device_index),
                      "[%s] Failed to add control edges",
                      orig_node_->GetName().c_str());
    if ((NodeUtils::IsConst(*tp_node)) || (tp_node->GetType() == FILECONSTANT)) {
      GE_CHK_STATUS_RET(UpdateOutputForConstOp(device_index, tp_node),
                        "[%s] Failed to update output for const",
                        orig_node_->GetName().c_str());
    } else {
      GE_CHK_STATUS_RET(UpdateOutputShapes(device_index, tp_node),
                        "[%s] Failed to update output shapes",
                        orig_node_->GetName().c_str());
    }
    GE_CHK_STATUS_RET(ReshardNodeOutputs(device_index, tp_node),
                      "[%s] Failed to reshard node outputs",
                      orig_node_->GetName().c_str());
    GE_ASSERT_SUCCESS(UpdateRefDataTensorDescSize(tp_node), "[%s] Failed to update refdata tensor desc size",
                      orig_node_->GetName().c_str());
  }
  return SUCCESS;
}

Status NodeDeployer::PrepareForDeploying() {
  const auto &orig_op_desc = orig_node_->GetOpDesc();
  GE_CHECK_NOTNULL(orig_op_desc);

  // Parse node deployment
  GE_ASSERT_SUCCESS(TensorParallelUtils::GetDeviceDeployment(*orig_op_desc, node_deployment_),
                    "[%s] failed to get device deployment", orig_node_->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(!node_deployment_.devices.empty(),
                         PARAM_INVALID,
                         "[%s] was not marked NodeDeployment attr",
                         orig_node_->GetName().c_str());

  // Parse reshard attr
  GE_CHK_STATUS_RET(IndexReshardInfos(), "[%s] Failed to index reshard infos", orig_node_->GetName().c_str());

  valid_device_indices_.insert(node_deployment_.devices.cbegin(), node_deployment_.devices.cend());

  const auto &input_tensor_descs =
      TensorParallelUtils::ToVector(TensorParallelUtils::GetAllInputsDescPtr(orig_op_desc));
  GE_CHK_STATUS_RET(ParseTensorDeployments(input_tensor_descs, tensor_sharding_by_input_, inputs_is_sharded_),
                    "[%s] failed to parse input tensor deployment", orig_node_->GetName().c_str());
  GELOGD("[%s] succ to parse input tensor deployment:%s", orig_node_->GetName().c_str(),
         StringUtils::Join(inputs_is_sharded_.cbegin(), inputs_is_sharded_.cend(), ",").c_str());

  const auto &output_tensor_descs = TensorParallelUtils::ToVector(orig_op_desc->GetAllOutputsDescPtr());
  GE_CHK_STATUS_RET(ParseTensorDeployments(output_tensor_descs, tensor_sharding_by_output_, outputs_is_sharded_),
                    "[%s] failed to parse output tensor deployment", orig_node_->GetName().c_str());
  GELOGD("[%s] succ to parse output tensor deployment:%s", orig_node_->GetName().c_str(),
         StringUtils::Join(outputs_is_sharded_.cbegin(), outputs_is_sharded_.cend(), ",").c_str());

  GE_CHK_STATUS_RET(RecordNodeIoMapping(),
                    "[%s] failed to record node input/output mapping",
                    orig_node_->GetName().c_str());
  return SUCCESS;
}

Status NodeDeployer::UpdateNodeInputs(const NodePtr &tp_node, const DeviceIndex &device_index) {
  const auto &op_desc = tp_node->GetOpDesc();
  for (uint32_t i = 0U; i < orig_node_->GetAllInDataAnchorsSize(); ++i) {
    const auto &in_data_anchor = orig_node_->GetInDataAnchor(static_cast<int32_t>(i));
    GE_ASSERT_NOTNULL(in_data_anchor, "[%s] in_data_anchor is nullptr", orig_node_->GetName().c_str());
    const auto &peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      // RefData has no input node, but need to update input shape
      if ((op_desc->GetType() == REFDATA) && inputs_is_sharded_[i]) {
        const auto &tensor_desc = op_desc->MutableInputDesc(i);
        GE_CHECK_NOTNULL(tensor_desc);
        UpdateTensorDesc(*tensor_desc, device_index, tensor_sharding_by_input_[i]);
        GELOGD("[%s:%u] update input shape by tensor deployment to [%s]", orig_node_->GetName().c_str(), i,
               tensor_desc->GetShape().ToString().c_str());
      }
      GELOGD("[%s] input[%u] not connected", orig_node_->GetName().c_str(), i);  // Data or optional input or ...
      continue;
    }

    NodePtr src_node;
    uint32_t output_index = 0U;
    GE_ASSERT_SUCCESS(partition_state_->GetSourceNodeAndOutputIndex(device_index,
                                                                    op_desc->GetName(),
                                                                    i,
                                                                    src_node,
                                                                    output_index),
                      "[%s] Failed to GetSourceNodeAndOutputIndex", orig_node_->GetName().c_str());
    GE_CHK_GRAPH_STATUS_RET(GraphUtils::AddEdge(src_node->GetOutDataAnchor(static_cast<int32_t>(output_index)),
                                                tp_node->GetInDataAnchor(static_cast<int32_t>(i))),
                            "Failed to add edge: [%s:%u]->[%s:%u]",
                            src_node->GetName().c_str(), output_index,
                            tp_node->GetName().c_str(), i);

    const auto &tensor_desc = op_desc->MutableInputDesc(i);
    GE_CHECK_NOTNULL(tensor_desc);
    if (inputs_is_sharded_[i]) {
      UpdateTensorDesc(*tensor_desc, device_index, tensor_sharding_by_input_[i]);
      GELOGD("[%s:%u] update input shape by tensor deployment to [%s]",
             orig_node_->GetName().c_str(), i, tensor_desc->GetShape().ToString().c_str());
      const auto &src_tensor_desc = src_node->GetOpDesc()->GetOutputDesc(output_index);
      GE_CHK_BOOL_RET_STATUS(src_tensor_desc.GetShape() == tensor_desc->GetShape(), FAILED,
                             "shape inconsistency detected, src = [%s:%u], shape = [%s], dst = [%s:%u], shape = [%s]",
                             src_node->GetName().c_str(), output_index, src_tensor_desc.GetShape().ToString().c_str(),
                             orig_node_->GetName().c_str(), i, tensor_desc->GetShape().ToString().c_str());
    } else {
      GELOGD("[%s:%u] Input shape was not sharded, keeping shape = [%s]",
             orig_node_->GetName().c_str(), i, tensor_desc->GetShape().ToString().c_str());
    }
  }
  return SUCCESS;
}

Status NodeDeployer::LinkControlToReshardDstNodes(const NodePtr &tp_node,
                                                  const NodePtr &cur_dev_src_node,
                                                  const DeviceIndex &device_index,
                                                  const std::set<NodePtr> &src_control_nodes,
                                                  const std::map<std::string, NodePtr> &names_to_nodes) {
  GELOGD("Begin to add control link to dst node, tp_node:%s:%s", tp_node->GetNamePtr(), tp_node->GetTypePtr());
  const auto &reshard_root_nodes = GetReshardRootNodes(*tp_node);
  for (const auto &src_ctrl_node : src_control_nodes) {
    NodePtr local_src_ctrl_node = src_ctrl_node;
    if (names_to_nodes.find(src_ctrl_node->GetName()) == names_to_nodes.cend()) {
      local_src_ctrl_node = cur_dev_src_node;
    }
    const auto &dst_nodes = GetControlDstNodes(local_src_ctrl_node, tp_node, reshard_root_nodes);
    for (const auto &dst_node : dst_nodes) {
      GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::AddControlEdge(local_src_ctrl_node, dst_node));
      GELOGD("Device: %s, control edge added, [%s]->[%s]",
             device_index.DebugString().c_str(),
             local_src_ctrl_node->GetName().c_str(),
             dst_node->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status NodeDeployer::LinkControlAnchors(const NodePtr &tp_node, const DeviceIndex &device_index) {
  for (const auto &src_control_node : orig_node_->GetInControlNodes()) {
    GE_CHECK_NOTNULL(src_control_node);
    std::string src_node_name = src_control_node->GetName();
    const auto &op_desc = src_control_node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    if (NodeUtils::IsConst(*src_control_node)) {
      (void)AttrUtils::GetStr(op_desc, ATTR_NAME_ORIGINAL_CONST_NAME, src_node_name);
      src_node_name = src_node_name.empty() ? src_control_node->GetName() : src_node_name;
    }
    const auto all_nodes_by_dev = partition_state_->all_nodes_by_device_.find(device_index);
    GE_CHK_BOOL_RET_STATUS(all_nodes_by_dev != partition_state_->all_nodes_by_device_.cend(), FAILED,
                           "Can not find device_index[%s] of all device.", device_index.DebugString().c_str());
    const auto node_by_name = all_nodes_by_dev->second.find(src_node_name);
    if (node_by_name == all_nodes_by_dev->second.cend()) {
      GELOGD("src node [%s] not in current device: %s， record as orphan node",
             src_node_name.c_str(), device_index.DebugString().c_str());
      const auto &node_to_devices_iter = partition_state_->node_to_devices_.find(src_node_name);
      GE_CHK_BOOL_RET_STATUS(node_to_devices_iter != partition_state_->node_to_devices_.cend(), FAILED,
                             "Can not find node[%s] of all device.", src_node_name.c_str());
      for (const auto &dev_id : node_to_devices_iter->second) {
        partition_state_->orphan_nodes_names_by_device_[dev_id].insert(src_node_name);
      }
      continue;
    }
    const auto &cur_dev_src_node = node_by_name->second;

    const auto &src_control_nodes = std::set<NodePtr>{cur_dev_src_node};
    GELOGD("To recover control anchor dependencies, src_node = %s, dst_node = %s:%s",
           src_control_node->GetName().c_str(),
           tp_node->GetNamePtr(), tp_node->GetTypePtr());
    if (tp_node->GetType() == NETOUTPUT) {
      GE_ASSERT_GRAPH_SUCCESS(TensorParallelUtils::AddControlEdge(cur_dev_src_node, tp_node),
                              "[Add][ControlEdge] from %s to %s", cur_dev_src_node->GetNamePtr(),
                              tp_node->GetNamePtr());
      GELOGD("Add control link from %s to %s", cur_dev_src_node->GetNamePtr(), tp_node->GetNamePtr());
      continue;
    }
    GE_ASSERT_GRAPH_SUCCESS(
        LinkControlToReshardDstNodes(tp_node, cur_dev_src_node, device_index, src_control_nodes,
                                     all_nodes_by_dev->second),
        "[Link][Control] to reshard dst nodes, tp node[%s], current device src node[%s], device index[%s]",
        tp_node->GetNamePtr(), cur_dev_src_node->GetNamePtr(), device_index.DebugString().c_str());
  }
  return SUCCESS;
}

Status NodeDeployer::RecoverWeightFromCache(const OpDescPtr &tp_op_desc) {
  GE_ASSERT_TRUE(!outputs_is_sharded_.empty(), "[%s] is const but output size is 0", tp_op_desc->GetName().c_str());
  const auto &weight_map = partition_state_->weight_map_;
  if (!outputs_is_sharded_[0U] && (weight_map.find(tp_op_desc->GetName()) != weight_map.cend())) {
    const auto &weight = weight_map.at(tp_op_desc->GetName());
    GE_ASSERT_TRUE(AttrUtils::SetTensor(tp_op_desc, ATTR_NAME_WEIGHTS, weight), "Failed to set tensor for op:%s",
                   tp_op_desc->GetName().c_str());
  }
  if (outputs_is_sharded_[0] && (weight_map.find(tp_op_desc->GetName()) != weight_map.cend())) {
    const auto &weight = weight_map.at(tp_op_desc->GetName());
    GE_ASSERT_TRUE(AttrUtils::SetShareTensor(tp_op_desc, ATTR_NAME_WEIGHTS, weight),
                   "Failed to set share tensor for op:%s", tp_op_desc->GetName().c_str());
  }
  return SUCCESS;
}

NodePtr NodeDeployer::AddNode(ComputeGraph &compute_graph, const OpDescPtr &op_desc, const DeviceIndex &device_index) {
  auto tp_op_desc = op_desc;
  // 考虑并行改图的场景，对于需要切分的const/constant节点，它们可以共用同一份原始权重，以节省内存&提高性能；
  if (!partition_state_->IsSingleMode() || partition_state_->partition_in_parallel_) {
    tp_op_desc = MakeShared<OpDesc>(*op_desc);
    GE_ASSERT_NOTNULL(tp_op_desc, "Failed to copy OpDesc");
    if ((tp_op_desc->GetType() == CONSTANT) || (tp_op_desc->GetType() == CONSTANTOP)) {
      GE_ASSERT_SUCCESS(RecoverWeightFromCache(tp_op_desc), "Failed to recover weight from cache, node:%s",
                        tp_op_desc->GetName().c_str());
    }
  }
  auto tp_node = compute_graph.AddNode(tp_op_desc);
  GE_ASSERT_NOTNULL(tp_node, "Failed to add node");
  RecordNewNode(tp_node, device_index);
  GELOGD("node: %s, device_index: %s.", op_desc->GetName().c_str(), device_index.DebugString().c_str());
  return tp_node;
}

Status NodeDeployer::RecordNewNode(NodePtr &new_const_node, const DeviceIndex &device_index) {
  partition_state_->all_nodes_by_device_[device_index][orig_node_->GetName()] = new_const_node;
  partition_state_->node_to_devices_[orig_node_->GetName()].emplace(device_index);
  device_to_node_[device_index] = new_const_node;
  return SUCCESS;
}

Status NodeDeployer::ReshardNodeOutputs(const DeviceIndex &device_index,
                                        const NodePtr &tp_node) {
  auto &output_to_reshards = reshard_res_map_[device_index];
  if (output_to_reshards.empty()) {
    GELOGD("[%s] does not need reshard on device %s", tp_node->GetName().c_str(), device_index.DebugString().c_str());
    return SUCCESS;
  }
  for (uint32_t output_idx = 0U; output_idx < tp_node->GetAllOutDataAnchorsSize(); ++output_idx) {
    const auto &reshard_list = output_to_reshards[output_idx];
    for (const auto *reshard_info : reshard_list) {
      ReshardApplier applier(&device_index, orig_graph_name_, partition_state_);
      GE_CHK_STATUS_RET(applier.ApplyReshard(tp_node, output_idx, *reshard_info),
                        "[%s] Failed to apply reshard", tp_node->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status NodeDeployer::RecordNodeIoMapping() {
  for (const auto &out_data_anchor : orig_node_->GetAllOutDataAnchors()) {
    auto src_output_index = static_cast<uint32_t>(out_data_anchor->GetIdx());
    for (const auto &in_data_anchor : out_data_anchor->GetPeerInDataAnchors()) {
      auto peer_node = in_data_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(peer_node);
      auto dst_input_index = static_cast<uint32_t>(in_data_anchor->GetIdx());
      NodeIo dst_node_io{peer_node->GetName(), dst_input_index};
      NodeIo src_node_io{orig_node_->GetName(), src_output_index};
      GE_ASSERT_SUCCESS(partition_state_->node_connections_.RecordNodeConnection(src_node_io, dst_node_io),
                        "Failed to record node = %s input/output mapping", orig_node_->GetNamePtr());
    }
  }
  return SUCCESS;
}

Status NodeDeployer::IndexReshardInfos() {
  GE_ASSERT_SUCCESS(TensorParallelUtils::GetReshardAttr(orig_node_, reshard_attr_),
                    "[%s] Failed to get reshard attr", orig_node_->GetName().c_str());
  if (reshard_attr_ == nullptr) {
    GELOGD("[%s] does not have reshard attr", orig_node_->GetName().c_str());
    return SUCCESS;
  }
  uint32_t output_index = 0U;
  for (const auto &output_reshard_info : reshard_attr_->reshard_infos) {
    for (const auto &reshard_info : output_reshard_info) {
      const auto &device_indices =
          reshard_info.device_indices.empty() ? node_deployment_.devices : reshard_info.device_indices;
      for (const auto &device_index : device_indices) {
        reshard_res_map_[device_index][output_index].emplace_back(&reshard_info);
      }
    }
    ++output_index;
  }
  return SUCCESS;
}

Status NodeDeployer::ParseTensorDeployments(
    const std::vector<GeTensorDescPtr> &tensor_descs,
    std::vector<std::map<DeviceIndex, std::vector<DimSlice>>> &tensor_shardings,
    std::vector<bool> &tensors_is_sharded) {
  const auto num_tensor_descs = static_cast<uint32_t>(tensor_descs.size());
  tensor_shardings.resize(num_tensor_descs);
  tensors_is_sharded.resize(num_tensor_descs);
  for (uint32_t index = 0U; index < num_tensor_descs; ++index) {
    const auto &tensor_desc = tensor_descs[index];
    if (tensor_desc == nullptr) {
      continue;  // optional input
    }
    std::string tensor_deployment_str;
    if (!AttrUtils::GetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_str)) {
      GELOGW("[%s:%u] tensor deployment attr not set", orig_node_->GetName().c_str(), index);
      continue;
    }

    TensorDeployment tensor_deployment;
    GE_ASSERT_SUCCESS(TensorParallelAttrs::FromJson(tensor_deployment_str, tensor_deployment),
                      "[%s] Failed to parse json for tensor deployment", orig_node_->GetName().c_str());
    const auto &axis_slices = tensor_deployment.shard_deployment.axis_slices;
    std::vector<std::vector<DimSlice>> tensor_slices;
    GE_ASSERT_SUCCESS(TensorParallelUtils::AxisSlicesToTensorSlices(axis_slices, tensor_slices),
                      "[%s] Failed to invoke AxisSlicesToTensorSlices, tensor_deployment = %s",
                      orig_node_->GetName().c_str(),
                      tensor_deployment_str.c_str());
    tensors_is_sharded[index] = tensor_slices.size() > 1U;
    std::set<DeviceIndex> deployed_device_indices;
    GE_CHK_BOOL_RET_STATUS(tensor_slices.size() == tensor_deployment.shard_deployment.device_indices_each_slice.size(),
                           PARAM_INVALID,
                           "[%s] number of tensor slices(%zu) mismatches that of device_indices_each_slice (%zu), "
                           "tensor_deployment = %s",
                           orig_node_->GetName().c_str(),
                           tensor_slices.size(),
                           tensor_deployment.shard_deployment.device_indices_each_slice.size(),
                           tensor_deployment_str.c_str());
    for (size_t i = 0U; i < tensor_slices.size(); ++i) {
      for (const auto &device_index : tensor_deployment.shard_deployment.device_indices_each_slice[i]) {
        deployed_device_indices.emplace(device_index);
        tensor_shardings[index][device_index] = tensor_slices[i];
      }
    }
    GE_CHK_BOOL_RET_STATUS(valid_device_indices_ == deployed_device_indices,
                           PARAM_INVALID,
                           "Tensor deployment mismatches node deployment, index = %u, former = %s, latter = %s",
                           index,
                           TensorParallelUtils::DeviceListToString(valid_device_indices_).c_str(),
                           TensorParallelUtils::DeviceListToString(deployed_device_indices).c_str());
  }
  return SUCCESS;
}

Status NodeDeployer::UpdateOutputShapes(const DeviceIndex &device_index, const NodePtr &tp_node) {
  const auto &tp_op_desc = tp_node->GetOpDesc();
  for (size_t i = 0U; i < tp_op_desc->GetOutputsSize(); ++i) {
    auto tensor_desc = tp_op_desc->MutableOutputDesc(static_cast<uint32_t>(i));
    GE_CHECK_NOTNULL(tensor_desc);
    if (outputs_is_sharded_[i]) {
      UpdateTensorDesc(*tensor_desc, device_index, tensor_sharding_by_output_[i]);
      GELOGD("[%s:%zu] update output shape by tensor slice to [%s], device = %s",
             tp_op_desc->GetName().c_str(),
             i,
             tensor_desc->GetShape().ToString().c_str(),
             device_index.DebugString().c_str());
    } else {
      GELOGD("[%s:%zu] Output shape was not sharded, keeping shape = %s",
             tp_op_desc->GetName().c_str(),
             i,
             tensor_desc->GetShape().ToString().c_str());
    }
  }
  return SUCCESS;
}

std::string NodeDeployer::GetFileConstantShardInfo(const std::string &file_path,
                                                   const std::vector<DimSlice> &dim_slices) {
  std::stringstream ss;
  for (const auto &dim_slice : dim_slices) {
    ss << "[" << dim_slice.begin << ", " << dim_slice.end << "]";
  }
  return file_path + "_" + ss.str();
}

Status NodeDeployer::UpdateFileConstantOutput(bool convert_to_const, OpDescPtr &tp_op,
                                              const std::vector<int64_t> &new_shape) {
  if (convert_to_const) {
    OpDescUtilsEx::SetTypeAndResetFuncHandle(tp_op, CONSTANT);
    (void)tp_op->DelAttr(ATTR_NAME_OFFSET);
    (void)tp_op->DelAttr(ATTR_NAME_LENGTH);
    (void)tp_op->DelAttr(ATTR_NAME_LOCATION);
  }
  const auto &output_desc = tp_op->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(output_desc);
  output_desc->SetShape(GeShape(new_shape));
  output_desc->SetOriginShape(GeShape(new_shape));
  return SUCCESS;
}

Status NodeDeployer::CommitSlicingTaskForFileConstant(const DeviceIndex &device_index,
                                                      const std::vector<DimSlice> &current_sharding,
                                                      const std::vector<int64_t> &new_shape, NodePtr &tp_node) {
  auto original_tp_op = tp_node->GetOpDesc();
  auto original_desc = original_tp_op->GetOutputDesc(0U);
  FileConstantSliceInfo file_constant_info{};
  GE_ASSERT_SUCCESS(FileConstantSliceUtils::GetFileConstantSliceInfo(original_tp_op, current_sharding, file_constant_info),
                    "[Get][ShardingFileConstantInfo] failed, op:%s", tp_node->GetNamePtr());
  // store original tensor desc
  bool external_weight = ParallelOptionParser::Instance().IsTargetShardedGraph();
  const auto &shard_info = GetFileConstantShardInfo(file_constant_info.file_path, current_sharding);
  bool can_reuse = FileConstantSliceUtils::CanReuseSlicedFileConstant(tp_node, shard_info);
  UpdateFileConstantOutput(!(external_weight && can_reuse), original_tp_op, new_shape);
  GELOGI(
      "UpdateOutputForFileConstant [%s][%s] after sliced shape[%s], before slice shape:%s, original shape:%s, need "
      "slice:%d, slice dim:%zu, slice length:%zu, slice offset:%zu, file length:%zu.",
      tp_node->GetNamePtr(), tp_node->GetTypePtr(), GeShape(new_shape).ToString().c_str(),
      original_desc.GetShape().ToString().c_str(), original_desc.GetOriginShape().ToString().c_str(),
      file_constant_info.need_extra_slice, file_constant_info.slice_dim, file_constant_info.slice_length,
      file_constant_info.slice_offset, file_constant_info.file_length);
  if (external_weight && can_reuse) {
    GELOGI("[%s] can reuse sliced fileconstant, skip slice", tp_node->GetName().c_str());
    return SUCCESS;
  }
  auto thread_pool = partition_state_->GetThreadPool();
  GE_ASSERT_NOTNULL(thread_pool);
  auto fut = thread_pool->commit([device_index, current_sharding, tp_node, file_constant_info, original_desc,
                                  external_weight, shard_info]() -> Status {
    // Read weight and update weight
    GeTensorPtr const_value;
    GE_CHK_STATUS_RET(
        FileConstantSliceUtils::CreateConstValue(file_constant_info, current_sharding, original_desc, const_value),
        "[Create][ConstValue] failed, op:%s", tp_node->GetNamePtr());
    auto tp_op = tp_node->GetOpDesc();
    GE_ASSERT_SUCCESS(FileConstantSliceUtils::ReadFileConstTensorData(file_constant_info, const_value),
                      "[Read][FileConst] failed for op:%s.", tp_op->GetNamePtr());
    if (file_constant_info.need_extra_slice) {
      GE_ASSERT_SUCCESS(UpdateWeightForConst(device_index, current_sharding, const_value, tp_op),
                        "[%s] Failed to update weight", tp_node->GetName().c_str());
    } else {
      GE_ASSERT_TRUE(AttrUtils::SetShareTensor(tp_op, ATTR_NAME_WEIGHTS, *const_value),
                     "[Set][Tensor] for op:%s failed", tp_op->GetNamePtr());
    }
    if (external_weight) {
      GE_CHK_STATUS_RET_NOLOG(FileConstantSliceUtils::ConvertSlicedConstToFileConst(tp_node, shard_info));
    }
    return SUCCESS;
  });
  partition_state_->fut_rets.emplace_back(std::move(fut));
  return SUCCESS;
}

Status NodeDeployer::CommitSlicingTaskForConstant(const DeviceIndex &device_index,
                                                  const std::vector<DimSlice> &current_sharding,
                                                  const std::vector<int64_t> &new_shape, const NodePtr &tp_node) {
  // const的infer shape会导致GeTensorDesc的属性丢失，所以这里直接设置shape
  auto tp_op_desc = tp_node->GetOpDesc();
  GE_ASSERT_NOTNULL(tp_op_desc);
  const auto &output_desc = tp_op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(output_desc);
  output_desc->SetShape(GeShape(new_shape));
  output_desc->SetOriginShape(GeShape(new_shape));
  GELOGI("UpdateOutputForConstant [%s][%s] after sliced shape[%s]", tp_node->GetNamePtr(), tp_node->GetTypePtr(),
         GeShape(new_shape).ToString().c_str());
  auto thread_pool = partition_state_->GetThreadPool();
  GE_ASSERT_NOTNULL(thread_pool);
  bool external_weight = ParallelOptionParser::Instance().IsTargetShardedGraph();
  auto fut = thread_pool->commit([device_index, current_sharding, tp_node, external_weight]() -> Status {
    ConstGeTensorPtr value_tensor;
    const auto &name = tp_node->GetName();
    GE_ASSERT_TRUE(AttrUtils::GetTensor(tp_node->GetOpDesc(), ATTR_NAME_WEIGHTS, value_tensor),
                   "[%s] Failed to get value", tp_node->GetName().c_str());
    GE_ASSERT_SUCCESS(UpdateWeightForConst(device_index, current_sharding, value_tensor, tp_node->GetOpDesc()),
                      "[%s] Failed to update weight", tp_node->GetName().c_str());
    if (external_weight) {
      GE_CHK_STATUS_RET_NOLOG(FileConstantSliceUtils::ConvertSlicedConstToFileConst(tp_node));
    }
    return SUCCESS;
  });
  partition_state_->fut_rets.emplace_back(std::move(fut));
  return SUCCESS;
}

Status NodeDeployer::SetSlicingNameBySharding(const std::vector<DimSlice> &current_sharding, const NodePtr &tp_node) {
  auto tp_op_desc = tp_node->GetOpDesc();
  GE_CHECK_NOTNULL(tp_op_desc);
  std::string new_name = tp_node->GetName();
  (void) AttrUtils::SetStr(tp_op_desc, ATTR_NAME_ORIGINAL_CONST_NAME, tp_node->GetName());
  for (const auto &dim_slice : current_sharding) {
    new_name += ("_" + std::to_string(dim_slice.begin));
  }
  GELOGD("Update name from %s to %s", tp_node->GetName().c_str(), new_name.c_str());
  tp_op_desc->SetName(new_name);
  return SUCCESS;
}

Status NodeDeployer::UpdateOutputForConstOp(const DeviceIndex &device_index, NodePtr &tp_node) {
  GE_CHK_BOOL_RET_STATUS(!outputs_is_sharded_.empty(), PARAM_INVALID, "[%s] is const but output size is 0",
                         tp_node->GetName().c_str());
  if (!outputs_is_sharded_[0U]) {
    GELOGI("[%s] Const not sharded", tp_node->GetName().c_str());
    if (ParallelOptionParser::Instance().IsTargetShardedGraph()) {
      if (tp_node->GetType() == FILECONSTANT) {
        // 对于不需要切分的fileconstant节点，此处先转成const再落盘到指定位置，避免依赖原始权重路径
        GE_ASSERT_SUCCESS(FileConstantUtils::ConvertFileConstToConst(tp_node),
                          "Failed to convert fileconstant to const, node:%s", tp_node->GetName().c_str());
      }
      GE_ASSERT_SUCCESS(FileConstantUtils::ConvertConstToFileConst(tp_node),
                        "Failed to convert const to fileconstant, node:%s", tp_node->GetName().c_str());
    }
    return SUCCESS;
  }
  auto &tensor_sharding = tensor_sharding_by_output_[0U];
  const auto &current_sharding = tensor_sharding[device_index];
  std::vector<int64_t> new_shape;
  new_shape.reserve(current_sharding.size());
  for (const auto &dim_slice : current_sharding) {
    new_shape.emplace_back(dim_slice.end - dim_slice.begin);
  }
  GE_ASSERT_SUCCESS(SetSlicingNameBySharding(current_sharding, tp_node),
                    "[Set][SlicingNameBySharding] failed, node:%s, device index:%s", tp_node->GetNamePtr(),
                    device_index.DebugString().c_str());
  if (tp_node->GetType() != FILECONSTANT) {
    GE_ASSERT_SUCCESS(CommitSlicingTaskForConstant(device_index, current_sharding, new_shape, tp_node),
                      "[Commit][SlicingTaskForFileConstant] failed, node:%s, device index:%s, shape:%s",
                      tp_node->GetNamePtr(), device_index.DebugString().c_str(), ToString(new_shape).c_str());
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(CommitSlicingTaskForFileConstant(device_index, current_sharding, new_shape, tp_node),
                    "[Commit][SlicingTaskForFileConstant] failed, node:%s, device index:%s, shape:%s",
                    tp_node->GetNamePtr(), device_index.DebugString().c_str(), ToString(new_shape).c_str());
  return SUCCESS;
}

Status NodeDeployer::UpdateWeightForConst(const DeviceIndex &device_index,
                                          const std::vector<DimSlice> &current_sharding,
                                          const ConstGeTensorPtr &value_tensor, const OpDescPtr &tp_op_desc) {
  GeTensorPtr sliced_tensor;
  GE_CHK_STATUS_RET(TensorParallelUtils::ComputeTensorSlice(value_tensor, current_sharding, sliced_tensor),
                    "[%s] Failed to compute const slice, device_index = %s", tp_op_desc->GetName().c_str(),
                    device_index.DebugString().c_str());
  GELOGD("[%s] Invoke host kernel compute slice successfully, device_index = %s", tp_op_desc->GetName().c_str(),
         device_index.DebugString().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetShareTensor(tp_op_desc, ATTR_NAME_WEIGHTS, *sliced_tensor), FAILED,
                         "[%s] Set value failed", tp_op_desc->GetName().c_str());
  return SUCCESS;
}

void NodeDeployer::UpdateTensorDesc(GeTensorDesc &tensor_desc,
                                    const DeviceIndex &device_index,
                                    std::map<DeviceIndex, std::vector<DimSlice>> &device_to_tensor_shard) {
  const auto &tensor_shard = device_to_tensor_shard[device_index];
  const auto &tensor_shape = GeShape(TensorParallelUtils::GetTensorShardShape(tensor_shard));
  tensor_desc.SetShape(tensor_shape);
  tensor_desc.SetOriginShape(tensor_shape);
}

const std::map<DeviceIndex, NodePtr> &NodeDeployer::GetDeviceToNode() const {
  return device_to_node_;
}

std::vector<NodePtr> NodeDeployer::GetReshardRootNodes(const Node &tp_node) {
  std::vector<NodePtr> reshard_root_nodes;
  std::vector<NodePtr> reshard_nodes;
  for (const auto &in_node : tp_node.GetInDataNodes()) {
    if (!AttrUtils::HasAttr(in_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT)) { // insert by reshard
      reshard_nodes.emplace_back(in_node);
    }
  }
  TensorParallelUtils::NodeUniqueInserter reshard_root_nodes_inserter(reshard_root_nodes);
  while (!reshard_nodes.empty()) {
    std::vector<NodePtr> in_reshard_nodes;
    TensorParallelUtils::NodeUniqueInserter in_reshard_nodes_inserter(in_reshard_nodes);
    for (const auto &node : reshard_nodes) {
      if ((node->GetAllInDataAnchorsSize() == 0U) || (node->GetType() == PLACEHOLDER)) {
        // HcomReceive | offload PlaceHolder
        continue;
      }
      // 性能敏感, 这里根据算子类型判断, 考虑到该算子由切分流程自己插入，风险不大
      const auto data_input_index = node->GetType() == SPLIT ? kSplitDataInputIndex : kDefaultDataInputIndex;
      // reshard node is inserted by partitioner, must have src node, no need for checking
      const auto &src_out_anchor = node->GetInDataAnchor(data_input_index)->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(src_out_anchor);
      const auto &in_node = src_out_anchor->GetOwnerNode();
      const auto &src_op_desc = in_node->GetOpDesc();
      if (!AttrUtils::HasAttr(in_node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT)) { // insert by reshard
        in_reshard_nodes_inserter.Pushback(in_node);
        continue;
      }
      // check if src output is ref
      if (IsRefOutput(src_op_desc, src_out_anchor->GetIdx())) {
        GELOGD("%s:%d is ref output to %s, need restore control dependency",
               in_node->GetName().c_str(),
               src_out_anchor->GetIdx(),
               node->GetName().c_str());
        reshard_root_nodes_inserter.Pushback(node);
      }
    }
    reshard_nodes = std::move(in_reshard_nodes);
  }
  return reshard_root_nodes;
}

std::vector<NodePtr> NodeDeployer::GetControlDstNodes(const NodePtr &ctrl_node,
                                                      const NodePtr &tp_node,
                                                      const std::vector<NodePtr> &reshard_root_nodes) {
  if (reshard_root_nodes.empty()) {
    return {tp_node};
  }
  auto dst_nodes = reshard_root_nodes;
  auto min_node_id = INT64_MAX;
  for (const auto &reshard_node : reshard_root_nodes) {
    min_node_id = std::min(min_node_id, reshard_node->GetOpDesc()->GetId());
  }
  std::vector<NodePtr> nodes{ctrl_node};
  std::unordered_set<const Node *> visited;
  while ((!nodes.empty()) && (!dst_nodes.empty())) {
    std::vector<NodePtr> in_nodes;
    TensorParallelUtils::NodeUniqueInserter in_nodes_inserter(in_nodes);
    for (const auto &node : nodes) {
      visited.emplace(node.get());
      for (const auto &in_node : node->GetInAllNodes()) {
        if ((visited.find(in_node.get()) != visited.cend()) || (in_node->GetOpDesc()->GetId() < min_node_id)) {
          continue;
        }
        RemoveAndLog(in_node, ctrl_node, dst_nodes);
        in_nodes_inserter.Pushback(in_node);
      }
    }
    nodes = std::move(in_nodes);
  }

  if (!dst_nodes.empty()) {
    return dst_nodes;
  }
  return {tp_node};
}

void NodeDeployer::RemoveAndLog(const NodePtr &node,
                                const NodePtr &src_ctrl_node,
                                std::vector<NodePtr> &reshard_root_nodes) {
  const auto &it = std::find(reshard_root_nodes.cbegin(), reshard_root_nodes.cend(), node);
  if (it != reshard_root_nodes.cend()) {
    GELOGD("Already has dependency, cannot add control edge. src = %s, dst = %s",
           node->GetName().c_str(),
           src_ctrl_node->GetName().c_str());
    reshard_root_nodes.erase(it);
  }
}

bool NodeDeployer::IsRefOutput(const OpDescPtr &src_op_desc, const int32_t output_index) {
  static const std::set<std::string> kRefOutputOpTypes {
    VARIABLE, VARIABLEV2, ASSIGN, ASSIGNADD, ASSIGNSUB
  };
  const auto &src_op_type = src_op_desc->GetType();
  if (kRefOutputOpTypes.find(src_op_type) != kRefOutputOpTypes.cend()) {
    return true;
  }
  const auto &output_name = src_op_desc->GetOutputNameByIndex(output_index);
  return src_op_desc->GetInputIndexByName(output_name) >= 0;
}
}  // namespace tp
}  // namespace ge

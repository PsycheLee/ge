/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/comm_group_reshard_task_handler.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"

namespace ge {
namespace tp {
namespace {
constexpr const char_t *kReductionTypeSum = "sum";
constexpr const char_t *kReductionTypeMean = "mean";
constexpr const char_t *kBufferPoolAllocator = "BufferPoolAllocator";
constexpr const char_t *kHcomDeviceList = "_hcom_device_list";
constexpr int64_t kBytesPerMb = 1024 * 1024;
}  // namespace

template<typename T>
CommGroupReshardTaskHandler<T>::CommGroupReshardTaskHandler(std::string op_type)
    : op_type_(std::move(op_type)) {
}

template<typename T>
Status CommGroupReshardTaskHandler<T>::HandleReshardTask() {
  const auto &task_info = GetReshardTaskInfo();
  GE_CHECK_NOTNULL(task_info);
  const auto &comm_groups = task_info->comm_groups;
  RecordHcomGroups(comm_groups);
  int32_t group_index =
      TensorParallelUtils::FindCommGroup(comm_groups, *context_->GetDeviceIndex());
  if (group_index < 0) {
    GELOGD("device index not found in comm groups, do not reshard at: %s",
           context_->GetDeviceIndex()->DebugString().c_str());
    context_->SetOutputNode(context_->GetSrcNode());
    return SUCCESS;
  }

  comm_group_ = &comm_groups[group_index];
  OpDescPtr hcom_op;
  const auto &device_list = comm_group_->device_indices;
  GE_CHK_STATUS_RET(CreateCommOpDesc(*task_info, group_index, device_list, hcom_op));
  auto hcom_node = context_->AddNode(hcom_op);
  GE_CHECK_NOTNULL(hcom_node);
  GE_CHK_STATUS_RET(context_->LinkSrcAnchorTo(hcom_node->GetInDataAnchor(0)),
                    "[%s] Failed to link anchors", hcom_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(hcom_node));

  NodePtr reshard_node;
  GE_CHK_STATUS_RET(PostProcess(*task_info, hcom_node, reshard_node));
  context_->SetOutputNode(reshard_node);
  return SUCCESS;
}

template<typename T>
void CommGroupReshardTaskHandler<T>::RecordHcomGroups(const vector<CommGroup> &comm_groups) const {
  for (const auto &comm_group : comm_groups) {
    (void) context_->GetOrCreateHcomGroup(comm_group.device_indices);
  }
}

template <typename T>
Status CommGroupReshardTaskHandler<T>::HandleDynamicIo(const OpDescPtr &op_desc) const {
  (void) op_desc;
  return SUCCESS;
}

template<typename T>
Status CommGroupReshardTaskHandler<T>::CreateCommOpDesc(const T &task_info,
                                                        size_t group_index,
                                                        const std::vector<DeviceIndex> &device_list,
                                                        OpDescPtr &op_desc) {
  const auto &src_output_tensor_desc = context_->GetSrcTensorDesc();
  GE_CHECK_NOTNULL(src_output_tensor_desc);
  auto input_tensor_desc = CreateTensorDesc(*src_output_tensor_desc);
  input_tensor_desc.SetOriginShape(input_tensor_desc.GetShape());
  auto group_name = context_->GetOrCreateHcomGroup(device_list);
  context_->AddUsedGroup(group_name);
  GE_CHK_STATUS_RET_NOLOG(CreateOpDesc(op_type_ + GetNameSuffix(), op_type_, op_desc));
  GE_CHK_STATUS_RET_NOLOG(HandleDynamicIo(op_desc));
  GE_CHK_GRAPH_STATUS_RET(op_desc->UpdateInputDesc(0U, input_tensor_desc));
  (void) AttrUtils::SetStr(op_desc, ATTR_NAME_GROUP, group_name);
  (void)AttrUtils::SetStr(op_desc, kHcomDeviceList,
                          ge::tp::TensorParallelAttrs::ToJson({device_list, PipelineConfig()}));
  GE_CHK_STATUS_RET(SetAttrs(task_info, op_desc, group_index));
  return SUCCESS;
}

template <>
Status CommGroupReshardTaskHandler<BroadcastReshardTask>::HandleDynamicIo(const OpDescPtr &op_desc) const {
  const auto num_inputs = static_cast<uint32_t>(context_->GetSrcAnchors().size());
  (void) op_desc->AddDynamicInputDesc("x", num_inputs);
  (void) op_desc->AddDynamicOutputDesc("y", num_inputs);
  return SUCCESS;
}

template<typename T>
Status CommGroupReshardTaskHandler<T>::SetAttrs(const T &task_info, const OpDescPtr &op_desc, size_t group_index) {
  (void) task_info;
  (void) op_desc;
  (void) group_index;
  return SUCCESS;
}

template<typename T>
Status CommGroupReshardTaskHandler<T>::PostProcess(const T &task_info, const NodePtr &hcom_node, NodePtr &out_node) {
  (void) task_info;
  out_node = hcom_node;
  return SUCCESS;
}

template<typename T>
Status CommGroupReshardTaskHandler<T>::DivByGroupSize(const NodePtr &hcom_node, NodePtr &div_node) const {
  auto divisor_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(divisor_tensor);
  const auto *comm_group = GetCommGroup();
  GE_CHECK_NOTNULL(comm_group);
  const auto num_devices = static_cast<int32_t>(comm_group->device_indices.size());
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(num_devices, *divisor_tensor));
  NodePtr num_device_node;
  GE_CHK_STATUS_RET(AddConstNode(divisor_tensor, num_device_node));

  OpDescPtr cast_op;
  GE_CHK_STATUS_RET(CreateOpDesc("cast" + GetNameSuffix(), CAST, cast_op));
  // constant folding later
  (void) AttrUtils::SetInt(cast_op,
                           CAST_ATTR_DST_TYPE,
                           static_cast<int32_t>(hcom_node->GetOpDesc()->GetOutputDesc(0U).GetDataType()));
  const auto cast_node = context_->AddNode(cast_op);
  GE_CHECK_NOTNULL(cast_node);
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(num_device_node, 0,
                                                                        cast_node, 0),
                    "[%s] Failed to link anchor", cast_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(cast_node));

  OpDescPtr div_op;
  GE_CHK_STATUS_RET(CreateOpDesc("div" + GetNameSuffix(), "Div", div_op));
  div_node = context_->AddNode(div_op);
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(hcom_node, 0,
                                                                        div_node, 0),
                    "[%s:0] Failed to link from %s", div_node->GetName().c_str(), hcom_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(cast_node, 0,
                                                                        div_node, 1),
                    "[%s:1] Failed to link from %s", div_node->GetName().c_str(), cast_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(div_node));
  return SUCCESS;
}

AllReduceReshardTaskHandler::AllReduceReshardTaskHandler()
    : CommGroupReshardTaskHandler(HCOMALLREDUCE) {
}

const AllReduceReshardTask *AllReduceReshardTaskHandler::GetReshardTaskInfo() const {
  return context_->GetCommTask()->all_reduce_reshard_task.get();
}

Status AllReduceReshardTaskHandler::SetAttrs(const AllReduceReshardTask &task_info,
                                             const OpDescPtr &op_desc,
                                             size_t group_index) {
  (void) group_index;
  (void) AttrUtils::SetStr(op_desc, HCOM_ATTR_REDUCE_TYPE, task_info.reduction);
  (void) AttrUtils::SetInt(op_desc, HCOM_ATTR_FUSION, 0);
  if (!task_info.parallel_group.empty()) {
    GELOGI("AllReduceReshardTask, parallel_group:%s.", task_info.parallel_group.c_str());
    (void) AttrUtils::SetStr(op_desc, ATTR_NAME_PARALLEL_GROUP, task_info.parallel_group);
  }

  return SUCCESS;
}

AllReduceMeanReshardTaskHandler::AllReduceMeanReshardTaskHandler()
    : CommGroupReshardTaskHandler(HCOMALLREDUCE) {
}

const AllReduceMeanReshardTask *AllReduceMeanReshardTaskHandler::GetReshardTaskInfo() const {
  return context_->GetCommTask()->all_reduce_mean_reshard_task.get();
}

Status AllReduceMeanReshardTaskHandler::SetAttrs(const AllReduceMeanReshardTask &task_info,
                                                 const OpDescPtr &op_desc,
                                                 size_t group_index) {
  (void) group_index;
  (void) task_info;
  (void) AttrUtils::SetStr(op_desc, HCOM_ATTR_REDUCE_TYPE, kReductionTypeSum);
  (void) AttrUtils::SetInt(op_desc, HCOM_ATTR_FUSION, 0);
  if (!task_info.parallel_group.empty()) {
    GELOGI("AllReduceMeanReshardTask, parallel_group:%s.", task_info.parallel_group.c_str());
    (void) AttrUtils::SetStr(op_desc, ATTR_NAME_PARALLEL_GROUP, task_info.parallel_group);
  }
  return SUCCESS;
}

// ReduceSum  ->  Div
// divisor->Cast /
Status AllReduceMeanReshardTaskHandler::PostProcess(const AllReduceMeanReshardTask &task_info,
                                                    const NodePtr &hcom_node,
                                                    NodePtr &out_node) {
  (void) task_info;
  return DivByGroupSize(hcom_node, out_node);
}

ReduceScatterReshardTaskHandler::ReduceScatterReshardTaskHandler()
    : CommGroupReshardTaskHandler(HCOMREDUCESCATTER) {
}

const ReduceScatterReshardTask *ReduceScatterReshardTaskHandler::GetReshardTaskInfo() const {
  return context_->GetCommTask()->reduce_scatter_reshard_task.get();
}

Status ReduceScatterReshardTaskHandler::SetAttrs(const ReduceScatterReshardTask &task_info,
                                                 const OpDescPtr &op_desc,
                                                 size_t group_index) {
  (void) group_index;
  const auto &reduction = task_info.reduction != kReductionTypeMean ? task_info.reduction : kReductionTypeSum;
  (void) AttrUtils::SetStr(op_desc, HCOM_ATTR_REDUCE_TYPE, reduction);
  (void) AttrUtils::SetInt(op_desc, HCOM_ATTR_RANK_SIZE, static_cast<int64_t>(GetCommGroup()->device_indices.size()));
  if (!task_info.parallel_group.empty()) {
    (void) AttrUtils::SetStr(op_desc, ATTR_NAME_PARALLEL_GROUP, task_info.parallel_group);
  }
  return SUCCESS;
}

Status ReduceScatterReshardTaskHandler::PostProcess(const ReduceScatterReshardTask &task_info,
                                                    const NodePtr &hcom_node,
                                                    NodePtr &out_node) {
  if (task_info.reduction != kReductionTypeMean) {
    return CommGroupReshardTaskHandler::PostProcess(task_info, hcom_node, out_node);
  }
  GELOGD("reduction is mean, convert to sum + div");
  return DivByGroupSize(hcom_node, out_node);
}

BroadcastReshardTaskHandler::BroadcastReshardTaskHandler()
    : CommGroupReshardTaskHandler(HCOMBROADCAST) {
}

Status BroadcastReshardTaskHandler::SetAttrs(const BroadcastReshardTask &task_info,
                                             const OpDescPtr &op_desc,
                                             size_t group_index) {
  GE_CHK_BOOL_RET_STATUS(task_info.comm_groups.size() == task_info.root_device_indices.size(),
                         PARAM_INVALID,
                         "number of comm_groups (%zu) mismatches that of root devices (%zu)",
                         task_info.comm_groups.size(), task_info.root_device_indices.size());
  const auto &root_device_index = task_info.root_device_indices[group_index];
  const auto &device_list = task_info.comm_groups[group_index].device_indices;
  const auto &it = std::find(device_list.cbegin(), device_list.cend(), root_device_index);
  GE_CHK_BOOL_RET_STATUS(it != device_list.cend(),
                         PARAM_INVALID,
                         "root device (%s) not in device list",
                         root_device_index.DebugString().c_str());
  const auto rank_id = it - device_list.cbegin();
  (void) AttrUtils::SetInt(op_desc, HCOM_ATTR_ROOT_RANK, rank_id);
  GELOGD("%s created, root rank = %ld", op_desc->GetName().c_str(), rank_id);
  return SUCCESS;
}

AllToAllReshardTaskHandler::AllToAllReshardTaskHandler()
    : CommGroupReshardTaskHandler("HcomAllToAll") {
}

Status AllToAllReshardTaskHandler::SetAttrs(const AllToAllReshardTask &task_info,
                                            const OpDescPtr &op_desc,
                                            size_t group_index) {
  (void) task_info;
  (void) group_index;
  (void) AttrUtils::SetInt(op_desc, HCOM_ATTR_RANK_SIZE, static_cast<int64_t>(GetCommGroup()->device_indices.size()));
  return SUCCESS;
}

AllGatherReshardTaskHandler::AllGatherReshardTaskHandler()
    : CommGroupReshardTaskHandler(HCOMALLGATHER) {
}

Status AllGatherReshardTaskHandler::SetAttrs(const AllGatherReshardTask &task_info,
                                             const OpDescPtr &op_desc,
                                             size_t group_index) {
  (void) task_info;
  (void) group_index;
  (void) AttrUtils::SetInt(op_desc, HCOM_ATTR_RANK_SIZE, static_cast<int64_t>(GetCommGroup()->device_indices.size()));
  GELOGD("[%s] output allocator = [%s]", op_desc->GetName().c_str(), task_info.output_allocator.c_str());
  if (!task_info.parallel_group.empty()) {
    GELOGI("AllGatherReshardTaskHandler, parallel_group:%s.", task_info.parallel_group.c_str());
    (void) AttrUtils::SetStr(op_desc, ATTR_NAME_PARALLEL_GROUP, task_info.parallel_group);
  }
  if (task_info.output_allocator == kBufferPoolAllocator) {
    (void) AttrUtils::SetInt(op_desc, ATTR_NAME_BUFFER_POOL_ID, 0U);
    const auto &dp_option = ParallelOptionParser::Instance().GetGraphParallelOption().data_parallel_option;
    const auto pool_size = dp_option.model_weight_prefetch_buffer_size;
    GE_CHK_BOOL_RET_STATUS(pool_size > 0U,
                           PARAM_INVALID,
                           "weight prefetch buffer size should > 0, but = %u",
                           pool_size);
    int64_t pool_size_in_bytes = static_cast<int64_t>(pool_size) * kBytesPerMb;
    (void) AttrUtils::SetInt(op_desc, ATTR_NAME_BUFFER_POOL_SIZE, pool_size_in_bytes);
    GELOGD("[%s] buffer pool size = %ld", op_desc->GetName().c_str(), pool_size_in_bytes);
  }
  return SUCCESS;
}

Status AllGatherReshardTaskHandler::PostProcess(const AllGatherReshardTask &task_info,
                                                const NodePtr &all_gather_node, NodePtr &out_node) {
  const auto &src_shape = all_gather_node->GetOpDesc()->GetInputDesc(0U).GetShape().GetDims();
  auto num_dims = static_cast<int32_t>(src_shape.size());
  auto axis = task_info.axis >= 0 ? task_info.axis : num_dims + task_info.axis;
  GE_CHK_BOOL_RET_STATUS(axis < num_dims, PARAM_INVALID, "Axis out of range, axis = %d, shape = [%s]",
                         axis, ToString(src_shape).c_str());
  bool need_insert = axis > 0;
  GELOGD("[%s] shape = %s, gather axis = %d, need insert split and concat = %d",
         all_gather_node->GetName().c_str(), ToString(src_shape).c_str(), task_info.axis, need_insert);
  if (!need_insert) {
    return CommGroupReshardTaskHandler::PostProcess(task_info, all_gather_node, out_node);
  }

  // split and concat
  const auto *comm_group = GetCommGroup();
  GE_CHECK_NOTNULL(comm_group);
  const auto num_splits = static_cast<uint32_t>(comm_group->device_indices.size()); // checked
  GE_CHECK_GE(num_splits, 0);
  // Create Split
  NodePtr split_node;
  GE_CHK_STATUS_RET(CreateSplitNode(all_gather_node, num_splits, split_node));
  NodePtr concat_node;
  GE_CHK_STATUS_RET(CreateConcatNode(split_node, task_info.axis, concat_node));
  out_node = concat_node;
  return SUCCESS;
}

Status AllGatherReshardTaskHandler::CreateSplitNode(const NodePtr &all_gather_node,
                                                    int32_t num_splits,
                                                    NodePtr &split_node) const {
  auto split_dim_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(split_dim_tensor);
  const int32_t split_dim = 0;
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(split_dim, *split_dim_tensor));
  NodePtr split_dim_node;
  GE_CHK_STATUS_RET(AddConstNode(split_dim_tensor, split_dim_node));

  OpDescPtr split_op;
  GE_CHK_STATUS_RET(CreateOpDesc("split" + GetNameSuffix(), SPLIT, split_op));
  (void) AttrUtils::SetInt(split_op, SPLIT_ATTR_NAME_NUM_SPLIT, num_splits);
  GE_CHK_GRAPH_STATUS_RET(split_op->AddDynamicOutputDesc("y", static_cast<uint32_t>(num_splits)));
  split_node = context_->AddNode(split_op);
  GE_CHECK_NOTNULL(split_node);

  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(split_dim_node, 0,
                                                                        split_node, 0),
                    "[%s] Failed to link from split_dim",
                    split_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(all_gather_node, 0,
                                                                        split_node, 1),
                    "[%s] Failed to link from allgather",
                    split_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(split_node));
  return SUCCESS;
}

Status AllGatherReshardTaskHandler::CreateConcatNode(const NodePtr &split_node,
                                                     int32_t concat_dim,
                                                     NodePtr &concat_node) const {
  auto concat_dim_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(concat_dim_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(concat_dim, *concat_dim_tensor),
                    "Failed to set tensor value for concat_dim");
  NodePtr concat_dim_node;
  GE_CHK_STATUS_RET(AddConstNode(concat_dim_tensor, concat_dim_node), "Failed to add concat_dim node");

  OpDescPtr concat_op;
  GE_CHK_STATUS_RET(CreateOpDesc("concat" + GetNameSuffix(), CONCAT_V2, concat_op),
                    "Failed to create ConcatV2 node");
  uint32_t num_splits = split_node->GetAllOutDataAnchorsSize();
  (void) AttrUtils::SetInt(concat_op, CONCAT_V2_ATTR_N, num_splits);
  GE_CHK_GRAPH_STATUS_RET(concat_op->AddDynamicInputDesc("x", num_splits, false));
  concat_node = context_->AddNode(concat_op);
  GE_CHECK_NOTNULL(concat_node, "Failed to add node");

  int32_t concat_input_index = 0;
  for (uint32_t i = 0U; i < num_splits; ++i) {
    GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(split_node, concat_input_index,
                                                                          concat_node, concat_input_index),
                      "[%s] Failed to link anchors between split and concat",
                      concat_node->GetName().c_str());
    ++concat_input_index;
  }
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(concat_dim_node, 0,
                                                                        concat_node, concat_input_index),
                    "[%s] Failed to link anchors between concat_dim and concat",
                    concat_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(concat_node));
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "pne/partition/parallel_partition/tensor_parallel/reshard/slice_by_axis_reshard_task_handler.h"
#include "common/plugin/ge_util.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "pne/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "mmpa/mmpa_api.h"

namespace ge {
namespace tp {
namespace {
constexpr int32_t kGatherV2IndexIndices = 1;
constexpr int32_t kGatherV2IndexAxis = 2;
constexpr char_t kSliceAxesName[] = "axes";
}  // namespace
bool SliceByAxisReshardTaskHandler::CanSliceOpBeUsed(const ReshardTaskContext &ctx) {
  return !(ctx.GetSrcTensorDesc()->GetShape().IsUnknownShape());
}

//    offsets   ->     Gather ->
//  Data(device_index)  /
Status SliceByAxisReshardTaskHandler::AddNodeForGetOffsets(NodePtr &out_node) {
  std::vector<int64_t> tensor_values;
  for (const auto &slice_indices : slice_indices_per_device_) {
    std::vector<int64_t> offset_values = slice_sizes_;
    for (size_t i = 0U; i < slice_sizes_.size(); ++i) {
      offset_values[i] *= slice_indices[i];
    }
    tensor_values.insert(tensor_values.cend(), offset_values.cbegin(), offset_values.cend());
  }
  auto offsets_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(offsets_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(tensor_values, *offsets_tensor));
  const auto num_dims = static_cast<int64_t>(slice_sizes_.size());
  const auto num_devices = static_cast<int64_t>(slice_indices_per_device_.size());
  std::vector<int64_t> offsets_shape{num_devices, num_dims};
  offsets_tensor->MutableTensorDesc().SetShape(GeShape(offsets_shape));
  NodePtr offset_node;
  GE_CHK_STATUS_RET(AddConstNode(offsets_tensor, offset_node));

  NodePtr device_id_data_node;
  GE_CHK_STATUS_RET(GetOrCreateDeviceIdNode(device_id_data_node));

  OpDescPtr gather_op;
  GE_CHK_STATUS_RET(CreateOpDesc("gather_slice_offsets" + GetNameSuffix(), GATHERV2, gather_op));
  auto gather_node = context_->AddNode(gather_op);
  GE_CHECK_NOTNULL(gather_node);

  auto axis_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(axis_tensor);
  int32_t axis = 0;
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(axis, *axis_tensor));
  NodePtr axis_node;
  GE_CHK_STATUS_RET(AddConstNode(axis_tensor, axis_node));
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(offset_node, 0,
                                                                        gather_node, 0),
                    "[%s] Failed to link anchor for offsets", gather_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(device_id_data_node, 0,
                                                                        gather_node, kGatherV2IndexIndices),
                    "[%s] Failed to link anchor for indices", gather_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::LinkAnchorsAndUpdateTensorDesc(axis_node, 0,
                                                                        gather_node, kGatherV2IndexAxis),
                    "[%s] Failed to link anchor for axis", gather_node->GetName().c_str());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(gather_node));
  out_node = std::move(gather_node);
  return SUCCESS;
}

Status SliceByAxisReshardTaskHandler::GetOrCreateDeviceIdNode(NodePtr &out_node) const {
  const char_t *env = nullptr;
  MM_SYS_GET_ENV(MM_ENV_REUSE_GRAPH, env);
  if (env != nullptr) {
    GELOGD("graph need reuse, use const data");
    out_node = GetOrCreateConstDataForDeviceId();
    GE_CHECK_NOTNULL(out_node);
    return SUCCESS;
  }

  auto device_id = context_->GetDeviceId(*context_->GetDeviceIndex());
  GE_CHECK_GE(device_id, 0);
  auto device_id_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(device_id_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(device_id, *device_id_tensor));
  GE_CHK_STATUS_RET(AddConstNode(device_id_tensor, out_node));
  return SUCCESS;
}

Status SliceByAxisReshardTaskHandler::AddConstantNodes(std::vector<NodePtr> &nodes) {
  GE_CHK_STATUS_RET_NOLOG(ParseTensorSlices());
  const auto device_id = context_->GetDeviceId(*context_->GetDeviceIndex());
  GE_CHECK_GE(device_id, 0);
  const auto &slice_indices = slice_indices_per_device_[device_id];
  std::vector<int64_t> offsets;
  for (size_t axis = 0U; axis < slice_indices.size(); ++axis) {
    auto offset = slice_sizes_[axis] * slice_indices[axis];
    offsets.emplace_back(offset);
  }

  GELOGD("Device index = %s, offset = %s",
         context_->GetDeviceIndex()->DebugString().c_str(),
         ToString(offsets).c_str());

  NodePtr get_offset_node;
  GE_CHK_STATUS_RET(AddNodeForGetOffsets(get_offset_node));

  auto size_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(size_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(slice_sizes_, *size_tensor));
  NodePtr size_node;
  GE_CHK_STATUS_RET(AddConstNode(size_tensor, size_node));

  nodes.emplace_back(get_offset_node);
  nodes.emplace_back(size_node);
  return SUCCESS;
}

Status SliceByAxisReshardTaskHandler::ParseTensorSlices() {
  const auto &task_info = context_->GetCommTask()->slice_by_axis_reshard_task;
  GE_CHECK_NOTNULL(task_info);
  const auto &src_tensor_desc = context_->GetSrcTensorDesc();
  GE_CHECK_NOTNULL(src_tensor_desc);
  const auto &tensor_shape = src_tensor_desc->GetShape().GetDims();
  SetSlicedTensorDims(tensor_shape);
  // index: device_id
  slice_indices_per_device_.resize(context_->NumDevices(), std::vector<int32_t>(slice_sizes_.size()));
  for (const auto &axis_and_slice_deployment : task_info->axis_to_slice_deployments) {
    const auto axis = axis_and_slice_deployment.first;
    GE_CHECK_GE(axis, 0);
    GE_CHK_BOOL_RET_STATUS(static_cast<size_t>(axis) < tensor_shape.size(), PARAM_INVALID,
                           "axis output range, axis = %d, shape = %s",
                           axis, ToString(tensor_shape).c_str());
    const auto dim_size = tensor_shape[axis];
    GE_CHECK_GE(dim_size, 0);
    const auto &slice_deployment = axis_and_slice_deployment.second;
    const auto num_slices = slice_deployment.size();
    GE_CHK_BOOL_RET_STATUS(static_cast<size_t>(dim_size) % num_slices == 0U,
                           PARAM_INVALID, "dim %d cannot be evenly cut by size = %zu, shape = %s",
                           axis, num_slices, ToString(tensor_shape).c_str());
    int64_t slice_axes_id = 0;
    GE_CHK_STATUS_RET(GetSliceAxisId(axis, slice_axes_id), "[Get][SliceAxisId] failed, tensor_shape = %s.",
                      ToString(tensor_shape).c_str());
    slice_sizes_[slice_axes_id] /= static_cast<int64_t>(num_slices);
    int32_t slice_index = 0;
    for (const auto &device_indices : slice_deployment) {
      for (const auto &device_index : device_indices) {
        const auto device_id = context_->GetDeviceId(device_index);
        GE_CHECK_GE(device_id, 0);
        slice_indices_per_device_[device_id][slice_axes_id] = slice_index;
      }
      ++slice_index;
    }
  }
  return SUCCESS;
}

std::unique_ptr<SliceByAxisReshardTaskHandler> SliceByAxisReshardTaskHandler::Create(const ReshardTaskContext &ctx) {
  std::unique_ptr<SliceByAxisReshardTaskHandler> instance;
  if (CanSliceOpBeUsed(ctx)) {
    instance = MakeUnique<SliceByAxisStaticShapeReshardTaskHandler>();
  } else {
    instance = MakeUnique<SliceByAxisDynamicShapeReshardTaskHandler>();
  }
  return instance;
}

Status SliceByAxisDynamicShapeReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  GE_CHK_STATUS_RET(CreateOpDesc("slice_with_axes" + GetNameSuffix(), SLICEWITHAXES, op_desc),
                    "Failed to create slice_with_axes op");
  const auto &task_info = context_->GetCommTask()->slice_by_axis_reshard_task;
  GE_CHECK_NOTNULL(task_info);
  for (const auto &axis_and_slice_deployment : task_info->axis_to_slice_deployments) {
    slice_axes_.emplace_back(static_cast<int32_t>(axis_and_slice_deployment.first));
  }
  std::sort(slice_axes_.begin(), slice_axes_.end());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(op_desc, kSliceAxesName, slice_axes_), PARAM_INVALID,
                         "[Set][ListInt] failed, op = %s, slice_axes = %s", op_desc->GetNamePtr(),
                         ToString(slice_axes_).c_str());
  GELOGD("Set axes = %s to node = %s", ToString(slice_axes_).c_str(), op_desc->GetNamePtr());
  return SUCCESS;
}

void SliceByAxisDynamicShapeReshardTaskHandler::SetSlicedTensorDims(const std::vector<int64_t> &tensor_shape) {
  SetSliceSizes(GetSliceAxisShape(tensor_shape));
}

Status SliceByAxisDynamicShapeReshardTaskHandler::GetSliceAxisId(const int64_t axis, int64_t &slice_axis_id) {
  GE_CHK_BOOL_RET_STATUS(IsSliceDim(axis), FAILED, "Get axis = %ld is not slice axis.", axis);
  for (size_t i = 0UL; i < static_cast<size_t>(axis); i++) {
    if (IsSliceDim(i)) {
      slice_axis_id++;
    }
  }
  GE_CHK_BOOL_RET_STATUS(static_cast<size_t>(slice_axis_id) < GetSliceSizes().size(), PARAM_INVALID,
                         "axis output range, slice_axes_id = %ld, slice_sizes = %s", slice_axis_id,
                         ToString(GetSliceSizes()).c_str());
  GELOGD("Get slice axis id = %ld by reshard node = %s.", slice_axis_id,
         context_->GetSrcNode() == nullptr ? "nil" : context_->GetSrcNode()->GetNamePtr());
  return SUCCESS;
}

bool SliceByAxisDynamicShapeReshardTaskHandler::IsSliceDim(const int64_t axis) const {
  return std::find(slice_axes_.cbegin(), slice_axes_.cend(), axis) != slice_axes_.cend();
}

std::vector<int64_t> SliceByAxisDynamicShapeReshardTaskHandler::GetSliceAxisShape(
    const std::vector<int64_t> &dims) const {
  std::vector<int64_t> slice_dims;
  for (size_t axis = 0UL; axis < dims.size(); axis++) {
    if (IsSliceDim(axis)) {
      slice_dims.emplace_back(dims[axis]);
    }
  }
  GELOGD("Get slice dims = %s by reshard node = %s", ToString(slice_dims).c_str(),
         context_->GetSrcNode()->GetNamePtr());
  return slice_dims;
}

Status SliceByAxisStaticShapeReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  GE_CHK_STATUS_RET(CreateOpDesc("slice" + GetNameSuffix(), SLICE, op_desc),
                    "Failed to create SliceWithAxes op");
  return SUCCESS;
}

void SliceByAxisStaticShapeReshardTaskHandler::SetSlicedTensorDims(const std::vector<int64_t> &tensor_shape) {
  SetSliceSizes(tensor_shape);
}

Status SliceByAxisStaticShapeReshardTaskHandler::GetSliceAxisId(const int64_t axis, int64_t &slice_axis_id) {
  slice_axis_id = axis;
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

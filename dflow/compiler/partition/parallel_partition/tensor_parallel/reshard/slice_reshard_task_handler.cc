/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/slice_reshard_task_handler.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/utils/op_desc_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
namespace {
constexpr char_t kSliceAxesName[] = "axes";
}  // namespace
Status SliceReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  if (CanSliceOpBeUsed()) {
    GE_CHK_STATUS_RET(CreateOpDesc("slice" + GetNameSuffix(), SLICE, op_desc),
                      "Failed to create SliceWithAxes op");
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(CreateOpDesc("slice_with_axes" + GetNameSuffix(), SLICEWITHAXES, op_desc),
                    "Failed to create slice_with_axes op");
  const auto &task_info = context_->GetCommTask()->slice_reshard_task;
  GE_CHECK_NOTNULL(task_info);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetListInt(op_desc, kSliceAxesName, task_info->axes), PARAM_INVALID,
                         "[Set][ListInt] failed, op = %s", op_desc->GetNamePtr());
  return SUCCESS;
}

Status SliceReshardTaskHandler::AddConstantNodes(std::vector<NodePtr> &nodes) {
  const auto &task_info = context_->GetCommTask()->slice_reshard_task;
  GE_CHECK_NOTNULL(task_info);

  auto offset_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(offset_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(task_info->offsets, *offset_tensor),
                    "Failed to set tensor value for offsets");
  NodePtr offset_node;
  GE_CHK_STATUS_RET(AddConstNode(offset_tensor, offset_node),
                    "Failed to add offset const node");

  auto size_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(size_tensor, "Failed to create size tensor");
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(task_info->sizes, *size_tensor),
                    "Failed to set tensor value for sizes");
  NodePtr size_node;
  GE_CHK_STATUS_RET(AddConstNode(size_tensor, size_node), "Failed to add sizes const node");

  nodes.emplace_back(offset_node);
  nodes.emplace_back(size_node);
  return SUCCESS;
}

bool SliceReshardTaskHandler::CanSliceOpBeUsed() const {
  return !(context_->GetSrcTensorDesc()->GetShape().IsUnknownShape());
}
}  // namespace tp
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshape_reshard_task_handler.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
Status ReshapeReshardTaskHandler::AddConstantNodes(vector<NodePtr> &nodes) {
  const auto *task_info = context_->GetCommTask()->reshape_reshard_task.get();
  GE_CHECK_NOTNULL(task_info);
  auto shape_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(shape_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(task_info->shape, *shape_tensor));
  NodePtr shape_node;
  GE_CHK_STATUS_RET(AddConstNode(shape_tensor, shape_node));
  nodes.emplace_back(std::move(shape_node));
  return SUCCESS;
}

Status ReshapeReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  GE_CHK_STATUS_RET(CreateOpDesc("reshape" + GetNameSuffix(), RESHAPE, op_desc));
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

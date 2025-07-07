/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/concat_reshard_task_handler.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
Status ConcatReshardTaskHandler::AddConstantNodes(vector<NodePtr> &nodes) {
  const auto &task_info = context_->GetCommTask()->concat_reshard_task;
  GE_CHECK_NOTNULL(task_info);

  auto concat_dim_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(concat_dim_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(task_info->concat_dim, *concat_dim_tensor),
                    "Failed to set tensor value");
  NodePtr concat_dim_node;
  GE_CHK_STATUS_RET(AddConstNode(concat_dim_tensor, concat_dim_node),
                    "Failed to add const node for concat_dim");
  nodes.emplace_back(std::move(concat_dim_node));
  return SUCCESS;
}

Status ConcatReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  GE_CHK_STATUS_RET(CreateOpDesc("concat" + GetNameSuffix(), CONCAT_V2, op_desc),
                    "Failed to create OpDesc for ConcatV2");
  auto num_inputs = static_cast<uint32_t>(context_->NumInputs());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc, CONCAT_V2_ATTR_N, num_inputs),
                         FAILED,
                         "[%s] failed to set attr T",
                         op_desc->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(op_desc->AddDynamicInputDesc("x", num_inputs, false),
                          "Failed to add dynamic input desc");
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

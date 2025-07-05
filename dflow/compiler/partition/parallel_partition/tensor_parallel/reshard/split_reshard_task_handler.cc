/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/split_reshard_task_handler.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
Status SplitReshardTaskHandler::AddConstantNodes(std::vector<NodePtr> &nodes) {
  const auto *task_info = context_->GetCommTask()->split_reshard_task.get();
  GE_CHECK_NOTNULL(task_info);

  auto split_dim_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(split_dim_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(task_info->split_dim, *split_dim_tensor));
  NodePtr split_dim_node;
  GE_CHK_STATUS_RET(AddConstNode(split_dim_tensor, split_dim_node));
  nodes.emplace_back(std::move(split_dim_node));
  return SUCCESS;
}

Status SplitReshardTaskHandler::CreateReshardOp(OpDescPtr &split_op) {
  const auto *task_info = context_->GetCommTask()->split_reshard_task.get();
  GE_CHK_STATUS_RET(CreateOpDesc("split" + GetNameSuffix(), SPLIT, split_op));
  (void) AttrUtils::SetInt(split_op, SPLIT_ATTR_NAME_NUM_SPLIT, task_info->num_split);
  GE_CHK_GRAPH_STATUS_RET(split_op->AddDynamicOutputDesc("y", static_cast<uint32_t>(task_info->num_split)));
  return SUCCESS;
}

Status SplitReshardTaskHandler::GetSrcAnchors(const std::vector<NodePtr> &nodes,
                                              std::vector<OutDataAnchorPtr> &src_anchors) {
  const auto &split_dim_node = nodes.front();  // non-empty when AddConstantNodes succeeded
  src_anchors.emplace_back(split_dim_node->GetOutDataAnchor(0));  // split_dim
  src_anchors.emplace_back(context_->GetSrcAnchor());  // x
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

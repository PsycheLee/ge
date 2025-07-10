/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/unique_concat_reshard_task_handler.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_desc_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
Status UniqueConcatReshardTaskHandler::HandleReshardTask() {
  const auto &task_info = context_->GetCommTask()->unique_concat_reshard_task;
  GE_CHECK_NOTNULL(task_info);
  const auto &src_anchors = context_->GetSrcAnchors();
  const auto inputs_size = src_anchors.size();
  GE_CHK_BOOL_RET_STATUS(inputs_size <= 1U, FAILED, "Expect 0 or 1 input, but got %zu", inputs_size);
  if (inputs_size == 0) {
    context_->SetOutputNode(nullptr);
    return SUCCESS;
  }
  auto &all_src_anchors = context_->MutableUniqueNodeSrcAnchors(task_info->unique_id);
  all_src_anchors.emplace_back(src_anchors[0U]);
  if (all_src_anchors.size() != task_info->src_device_indices.size()) {
    GELOGD("Unique concat expects %zu inputs, gets %zu, inputs is not ready",
           task_info->src_device_indices.size(), all_src_anchors.size());
    context_->SetOutputNode(nullptr);
    return SUCCESS;
  }

  OpDescPtr reshard_op;
  GE_CHK_STATUS_RET(CreateReshardOp(reshard_op), "Failed to create reshard op");
  std::vector<NodePtr> const_nodes;
  GE_CHK_STATUS_RET(AddConstantNodes(const_nodes), "Failed to add constant node");
  GE_CHK_STATUS_RET(GetSrcAnchors(const_nodes, all_src_anchors), "Failed to get src anchors");
  GE_CHK_STATUS_RET(UpdateInputDesc(reshard_op, all_src_anchors), "Failed to update input tensor desc");
  auto reshard_node = context_->AddNode(reshard_op, &task_info->dst_device_index);
  GE_CHECK_NOTNULL(reshard_node);
  GE_CHK_STATUS_RET(LinkAnchors(reshard_node, all_src_anchors),
                    "[%s] failed to link input anchors",
                    reshard_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::InferShape(reshard_node),
                    "[%s] Failed to infershape",
                    reshard_node->GetName().c_str());
  context_->SetOutputNode(reshard_node);
  return SUCCESS;
}

Status UniqueConcatReshardTaskHandler::GetSrcAnchors(const std::vector<NodePtr> &nodes,
                                                     std::vector<OutDataAnchorPtr> &src_anchors) {
  const NodePtr &node = nodes.front();
  auto out_data_anchor = node->GetOutDataAnchor(0);
  GE_CHECK_NOTNULL(out_data_anchor);
  src_anchors.emplace_back(std::move(out_data_anchor));
  return SUCCESS;
}

Status UniqueConcatReshardTaskHandler::AddConstantNodes(vector<NodePtr> &nodes) {
  const auto &task_info = context_->GetCommTask()->unique_concat_reshard_task;
  GE_CHECK_NOTNULL(task_info);

  auto concat_dim_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(concat_dim_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(task_info->concat_dim, *concat_dim_tensor),
                    "Failed to set tensor value");
  NodePtr concat_dim_node;
  const auto &op_desc = OpDescUtils::CreateConstOp(concat_dim_tensor);
  GE_CHECK_NOTNULL(op_desc);
  op_desc->SetName("const" + GetNameSuffix());
  concat_dim_node = context_->AddNode(op_desc, &task_info->dst_device_index);
  GE_CHECK_NOTNULL(concat_dim_node);
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(concat_dim_node));
  nodes.emplace_back(std::move(concat_dim_node));
  return SUCCESS;
}

Status UniqueConcatReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  GE_CHK_STATUS_RET(CreateOpDesc("concat" + GetNameSuffix(), CONCAT_V2, op_desc),
                    "Failed to create OpDesc for ConcatV2");
  const auto &task_info = context_->GetCommTask()->unique_concat_reshard_task;
  GE_CHECK_NOTNULL(task_info);
  auto num_inputs = static_cast<uint32_t>(task_info->src_device_indices.size());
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

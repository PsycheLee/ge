/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/local_reduce_reshard_task_handler.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
const int32_t kDefaultAxis = 0;
namespace tp {
Status LocalReduceReshardTaskHandler::CreateConstantNode(NodePtr &node) const {
  auto axis_tensor = MakeShared<GeTensor>();
  GE_CHECK_NOTNULL(axis_tensor);
  GE_CHK_STATUS_RET(TensorParallelUtils::SetTensorValue(kDefaultAxis, *axis_tensor));
  NodePtr axis_node;
  GE_CHK_STATUS_RET(AddConstNode(axis_tensor, axis_node));
  node = std::move(axis_node);
  return SUCCESS;
}

Status LocalReduceReshardTaskHandler::HandleReshardNode(const OpDescPtr reshard_node_op,
                                                        const std::vector<OutDataAnchorPtr> &src_anchors,
                                                        NodePtr &reshard_node) const {
  GE_CHK_STATUS_RET(UpdateInputDesc(reshard_node_op, src_anchors), "Failed to update input tensor desc");
  reshard_node = context_->AddNode(reshard_node_op);
  GE_CHECK_NOTNULL(reshard_node);
  GE_CHK_STATUS_RET(LinkAnchors(reshard_node, src_anchors), "[%s] failed to link input anchors",
                    reshard_node->GetName().c_str());
  GE_CHK_STATUS_RET(TensorParallelUtils::InferShape(reshard_node), "[%s] Failed to infershape",
                    reshard_node->GetName().c_str());
  return SUCCESS;
}

Status LocalReduceReshardTaskHandler::CreateReshardNode(const LocalReduceReshardTask &task_info,
                                                        const std::vector<OutDataAnchorPtr> &src_anchors,
                                                        const OutDataAnchorPtr &const_anchor,
                                                        NodePtr &reshard_node) const {
  // create expend dims op
  std::vector<OutDataAnchorPtr> concat_node_src_anchors;
  for (size_t i = 0U; i < src_anchors.size(); ++i) {
    OpDescPtr expand_dims_node_op;
    GE_CHK_STATUS_RET(CreateOpDesc("expand_dims_before_local_reduce_" + std::to_string(i) + GetNameSuffix(), EXPANDDIMS,
                                   expand_dims_node_op));
    const std::vector<OutDataAnchorPtr> &expand_dims_src_anchors = {src_anchors[i], const_anchor};
    NodePtr expand_dims_node = nullptr;
    GE_CHK_STATUS_RET(HandleReshardNode(expand_dims_node_op, expand_dims_src_anchors, expand_dims_node),
                      "Failed to Handle expand dims node");
    concat_node_src_anchors.emplace_back(expand_dims_node->GetOutDataAnchor(0));
  }

  // create concat op
  OpDescPtr concat_node_op;
  GE_CHK_STATUS_RET(CreateOpDesc("concat_before_local_reduce" + GetNameSuffix(), CONCAT_V2, concat_node_op));
  auto num_inputs = concat_node_src_anchors.size();
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(concat_node_op, CONCAT_V2_ATTR_N, num_inputs),
                         FAILED,
                         "[%s] failed to set attr T",
                         concat_node_op->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(concat_node_op->AddDynamicInputDesc("x", num_inputs, false),
                          "Failed to add dynamic input desc");
  concat_node_src_anchors.emplace_back(const_anchor);
  NodePtr concat_node = nullptr;
  GE_CHK_STATUS_RET(HandleReshardNode(concat_node_op, concat_node_src_anchors, concat_node),
                    "Failed to Handle concat node");

  // create local reduce op
  const std::string &op_type = task_info.op_type;
  OpDescPtr reshard_node_op;
  GE_CHK_STATUS_RET(CreateOpDesc("reduce" + GetNameSuffix(), op_type, reshard_node_op));
  (void)AttrUtils::SetBool(reshard_node_op, REDUCE_OP_ATTR_KEEP_DIMS, false);
  GE_CHK_STATUS_RET(HandleReshardNode(reshard_node_op, {concat_node->GetOutDataAnchor(0), const_anchor}, reshard_node),
                    "Failed to Handle concat node");
  return SUCCESS;
}

Status LocalReduceReshardTaskHandler::HandleReshardTask() {
  const auto &task_info = context_->GetCommTask()->local_reduce_reshard_task;
  GE_CHECK_NOTNULL(task_info, "local_reduce_reshard_task not set");

  NodePtr constant_node;
  GE_CHK_STATUS_RET(CreateConstantNode(constant_node), "Failed to create const node");

  NodePtr reshard_node;
  GE_CHK_STATUS_RET(
      CreateReshardNode(*task_info, context_->GetSrcAnchors(), constant_node->GetOutDataAnchor(0), reshard_node),
      "Failed to create reshard node");
  context_->SetOutputNode(reshard_node);
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

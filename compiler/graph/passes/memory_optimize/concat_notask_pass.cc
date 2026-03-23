/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/passes/memory_optimize/concat_notask_pass.h"
#include "graph/utils/graph_utils.h"
#include "common/checker.h"

namespace ge {
Status ConcatNotaskPass::Run(ComputeGraphPtr graph) {
  GE_CHECK_NOTNULL(graph);
  if (ge::GraphUtils::IsSingleOpScene(graph)) {
    GELOGI("Single op scene has no need to do concat optimize.");
    return SUCCESS;
  }
  bool is_memory_discontinuous = false;
  (void)ge::AttrUtils::GetBool(graph, ge::ATTR_NAME_MEMORY_DISCONTIGUOUS_ALLOCATION, is_memory_discontinuous);
  if (is_memory_discontinuous) {
    GELOGI("memory discontinuous scene has no need to do concat optimize.");
    return SUCCESS;
  }
  for (const auto &node : graph->GetDirectNode()) {
    const auto op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);

    bool is_not_concat = op_desc->GetType() != "ConcatD" && op_desc->GetType() != "ConcatV2D";
    if (is_not_concat) {
      continue;
    }
    GELOGI("concat node [%s] start notask check.", node->GetName().c_str());
    cur_pro_node_name_ = node->GetName();

    if (IsUnknownShapeOp(op_desc)) {
      GELOGI("concat node [%s] is unknown shape op.", node->GetName().c_str());
      continue;
    }

    if (IsOwnerGraphUnknown(node)) {
      GELOGI("concat node [%s] is belong to unknown graph.", node->GetName().c_str());
      continue;
    }

    if (!InputCheck(node)) {
      GELOGI("concat node [%s] input does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!CheckConcatDim(op_desc)) {
      GELOGI("concat node [%s] concat dim does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!OutputCheck(node)) {
      GELOGI("concat node [%s] output does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!LxFusionCheck(node)) {
      GELOGI("concat node [%s] lxFusion does not meet the conditons.", node->GetName().c_str());
      continue;
    }

    SetNotaskAttr(node);
  }

  return SUCCESS;
}

bool ConcatNotaskPass::CheckConcatDim(const ge::OpDescPtr &op_desc) const {
  int64_t concat_dim = 0;

  (void)ge::AttrUtils::GetInt(op_desc, "concat_dim", concat_dim);
  for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); ++i) {
    ge::GeTensorDesc input_tensor = op_desc->GetInputDesc(i);
    ge::GeShape input_orinal_shape = input_tensor.GetOriginShape();
    gert::Shape src_shape;
    src_shape.SetDimNum(input_orinal_shape.GetDimNum());
    for (size_t j = 0; j < src_shape.GetDimNum(); j++) {
      src_shape[j] = input_orinal_shape.GetDim(j);
    }
    PrintShape("src_shape", src_shape);
    int64_t reshape_type_mask = 0;
    (void)ge::AttrUtils::GetInt(input_tensor, ge::ATTR_NAME_RESHAPE_TYPE_MASK, reshape_type_mask);

    if (concat_dim < 0) {
      GELOGD("Concat_dim[%lld] is negative number, change it to positive.", concat_dim);
      concat_dim = static_cast<int64_t>(input_orinal_shape.GetDimNum()) + concat_dim;
    }
    GE_ASSERT_TRUE((concat_dim >= 0) && (static_cast<size_t>(concat_dim) < input_orinal_shape.GetDimNum()));
    gert::Shape align_shape;
    if (!GetAlignedShape(op_desc, src_shape, reshape_type_mask, input_tensor, align_shape)) {
      return false;
    }

    transformer::AxisIndexMapping axis_index_mapping;
    if (!GetTransferDims(op_desc, src_shape, reshape_type_mask, input_tensor, axis_index_mapping)) {
      return false;
    }

    // 1.整体判断逻辑是concat轴前面的轴都为1
    if (!CheckRealDim(align_shape, src_shape, axis_index_mapping, concat_dim, input_tensor)) {
      GELOGD("Concat [%s] notask check real concat dim, concat_dim = %lld.", op_desc->GetName().c_str(),
        concat_dim);
      return false;
    }

    // 2.concat轴是否满足轴对齐条件即concat轴不带padding
    if (!CheckDimAlignment(op_desc, align_shape, concat_dim, input_orinal_shape)) {
        GELOGD("Concat notask [%s] check concat dim alignment failed.", op_desc->GetName().c_str());
      return false;
    }
  }
  return true;
}

REG_PASS_OPTION("ConcatNotaskPass").LEVELS(OoLevel::kO3);
}  // namespace ge

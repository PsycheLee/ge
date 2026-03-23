/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/passes/memory_optimize/pack_notask_pass.h"
#include "graph/utils/graph_utils.h"
#include "common/checker.h"

namespace ge {
Status PackNotaskPass::Run(ComputeGraphPtr graph) {
  GE_CHECK_NOTNULL(graph);
  if (ge::GraphUtils::IsSingleOpScene(graph)) {
    GELOGI("Single op scene has no need to do pack optimize.");
    return SUCCESS;
  }
  bool is_memory_discontinuous = false;
  (void)ge::AttrUtils::GetBool(graph, ge::ATTR_NAME_MEMORY_DISCONTIGUOUS_ALLOCATION, is_memory_discontinuous);
  if (is_memory_discontinuous) {
    GELOGI("memory discontinuous scene has no need to do pack optimize.");
    return SUCCESS;
  }
  for (const auto &node : graph->GetDirectNode()) {
    const auto op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);

    if (op_desc->GetType() != "PackD") {
      continue;
    }
    GELOGI("pack node [%s] start notask check.", node->GetName().c_str());
    cur_pro_node_name_ = node->GetName();

    if (IsUnknownShapeOp(op_desc)) {
      GELOGI("pack node [%s] is unknown shape op.", node->GetName().c_str());
      continue;
    }

    if (IsOwnerGraphUnknown(node)) {
      GELOGI("pack node [%s] is belong to unknown graph.", node->GetName().c_str());
      continue;
    }

    if (!InputCheck(node)) {
      GELOGI("pack node [%s] input does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!CheckPackDim(op_desc)) {
      GELOGI("pack node [%s] pack dim does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!OutputCheck(node)) {
      GELOGI("pack node [%s] output does not meet the conditions.", node->GetName().c_str());
      continue;
    }

    if (!LxFusionCheck(node)) {
      GELOGI("pack node [%s] lxFusion does not meet the conditons.", node->GetName().c_str());
      continue;
    }

    SetNotaskAttr(node);
  }

  return SUCCESS;
}

// Pack的axis作用于原始输入shape，判断axis前的轴是否全为1
bool PackNotaskPass::CheckPackDim(const ge::OpDescPtr &op_desc) const {
  int64_t pack_dim = 0;

  (void)ge::AttrUtils::GetInt(op_desc, "axis", pack_dim);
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

    if (pack_dim < 0) {
      GELOGD("Pack_dim[%lld] is nagtive number, change it to positive.", pack_dim);
      pack_dim = static_cast<int64_t>(input_orinal_shape.GetDimNum()) + 1 + pack_dim;
    }
    // Pack的axis范围是[0, rank]，axis==rank表示在最后插入新维度
    GE_ASSERT_TRUE((pack_dim >= 0) && (static_cast<size_t>(pack_dim) <= input_orinal_shape.GetDimNum()));

    // axis==0时，前面没有轴，天然满足条件
    if (pack_dim == 0) {
      continue;
    }
    // axis超出原始shape维度范围时跳过
    if (static_cast<size_t>(pack_dim) > input_orinal_shape.GetDimNum()) {
      continue;
    }
    // pack_dim在[1, rank]范围内，检查[0, pack_dim)的轴
    int64_t check_dim = pack_dim;
    if (static_cast<size_t>(pack_dim) == input_orinal_shape.GetDimNum()) {
      // axis==rank，使用最后一个有效轴索引
      check_dim = pack_dim - 1;
    }

    gert::Shape align_shape;
    if (!GetAlignedShape(op_desc, src_shape, reshape_type_mask, input_tensor, align_shape)) {
      return false;
    }

    transformer::AxisIndexMapping axis_index_mapping;
    if (!GetTransferDims(op_desc, src_shape, reshape_type_mask, input_tensor, axis_index_mapping)) {
      return false;
    }

    // 整体判断逻辑是pack轴前面的轴都为1
    if (!CheckRealDim(align_shape, src_shape, axis_index_mapping, check_dim, input_tensor)) {
      GELOGD("Pack [%s] notask check real pack dim, pack_dim = %lld.", op_desc->GetName().c_str(),
        pack_dim);
      return false;
    }

    // pack轴是否满足轴对齐条件即pack轴不带padding
    if (static_cast<size_t>(pack_dim) < input_orinal_shape.GetDimNum()) {
      if (!CheckDimAlignment(op_desc, align_shape, pack_dim, input_orinal_shape)) {
        GELOGD("Pack notask [%s] check pack dim alignment failed.", op_desc->GetName().c_str());
        return false;
      }
    }
  }
  return true;
}

REG_PASS_OPTION("PackNotaskPass").LEVELS(OoLevel::kO3);
}  // namespace ge

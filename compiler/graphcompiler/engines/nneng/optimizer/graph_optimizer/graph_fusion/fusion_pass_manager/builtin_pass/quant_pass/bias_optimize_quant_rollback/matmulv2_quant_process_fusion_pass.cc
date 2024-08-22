/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "matmulv2_quant_process_fusion_pass.h"
#include "bias_optimize_quant_rollback_base.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
static const string kMatMulV2 = "MatMulV2";

/*
 *  fusion pattern
 *           input
 *               \
 *             AscendQuant
 *                \
 *                 v
 *     weights--->MatmulV2--->AscendDequant--->output
 *                ^          ^
 *               /          /
 *              /          /
 *           bias      deq_scale
 */
vector<FusionPattern *> MatmulV2QuantProcessFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define matmulv2 quant process fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("MatmulV2QuantProcessFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_CUBE, {kMatMulV2})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_QUANT})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern);

  return patterns;
}

Status MatmulV2QuantProcessFusionPass::GetCoValue(ge::NodePtr &cube_node, int64_t &co) {
  auto filter_shape = cube_node->GetOpDesc()->MutableInputDesc(1)->MutableShape();
  auto filter_dims = filter_shape.GetDims();
  if (filter_dims.size() == 2) {
    co = IsWeightTranspose(cube_node) ? filter_dims[0] : filter_dims[1];
  }

  return SUCCESS;
}

Status MatmulV2QuantProcessFusionPass::GetQuantProcessMode(ge::NodePtr &quant_node, ge::NodePtr &cube_node,
                                                           QuantProcessMode &quant_process_mode) {
  if (!IsCubeNodeSupported(cube_node)) {
    quant_process_mode = QuantProcessMode::QUANT_ROLLBACK;
    return SUCCESS;
  }
  ge::OpDescPtr op_desc_ptr = quant_node->GetOpDesc();
  auto input_shape = op_desc_ptr->MutableInputDesc(0)->MutableShape();

  // JudgeUnknownShape
  if (UnknownShapeUtils::IsUnknownShapeValue(input_shape.GetDim(0)) ||
      UnknownShapeUtils::IsUnknownShapeValue(input_shape.GetDim(1))) {
    FE_LOGW("quantRollbackBiasOptimizeFusion cannot be applied for unknown shape.");
    quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
    return SUCCESS;
  }

  quant_process_mode = QuantProcessMode::BIAS_OPTIMIZE;
  return SUCCESS;
}
REG_PASS("MatmulV2QuantProcessFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         MatmulV2QuantProcessFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

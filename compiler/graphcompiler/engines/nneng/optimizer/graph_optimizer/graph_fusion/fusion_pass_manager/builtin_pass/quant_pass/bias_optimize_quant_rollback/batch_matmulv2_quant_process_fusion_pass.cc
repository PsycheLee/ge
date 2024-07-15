/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "batch_matmulv2_quant_process_fusion_pass.h"
#include "bias_optimize_quant_rollback_base.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
/*
 *  fusion pattern
 *           input
 *               \
 *             AscendQuant
 *                \
 *                 v
 *     weights--->BatchMatmulV2--->AscendDequant--->output
 *                ^          ^
 *               /          /
 *              /          /
 *           bias      deq_scale
 */
vector<FusionPattern *> BatchMatmulV2QuantProcessFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define batch_matmulv2 quant process fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("BatchMatmulV2QuantProcessFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_CUBE, {BATCH_MATMULV2})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_QUANT})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern);

  return patterns;
}

Status BatchMatmulV2QuantProcessFusionPass::GetCoValue(ge::NodePtr &cube_node, int64_t &co) {
  auto weight_shape = cube_node->GetOpDesc()->MutableInputDesc(1)->MutableShape();
  auto filter_dims = weight_shape.GetDims();
  if (filter_dims.size() == 2) {  // current only support 2D weight
    co = IsWeightTranspose(cube_node) ? filter_dims[0] : filter_dims[1];
  }
  return SUCCESS;
}

Status BatchMatmulV2QuantProcessFusionPass::GetQuantProcessMode(ge::NodePtr &quant_node, ge::NodePtr &cube_node,
                                                                QuantProcessMode &quant_process_mode) {
  if (!IsCubeNodeSupported(cube_node)) {
    quant_process_mode = QuantProcessMode::QUANT_ROLLBACK;
    return SUCCESS;
  }
  ge::OpDescPtr op_desc_ptr = quant_node->GetOpDesc();
  auto input_shape = op_desc_ptr->MutableInputDesc(0)->MutableShape();
  auto weight_shape = cube_node->GetOpDesc()->MutableInputDesc(1)->MutableShape();

  if (cube_node->GetInDataNodes().at(1)->GetType() == ASCEND_QUANT) {
    FE_LOGD("BatchMatmul node[%s] weight node is ascend quant.", cube_node->GetName().c_str());
    quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
    cube_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(ge::FORMAT_HWCN);
    cube_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(ge::FORMAT_HWCN);
    return SUCCESS;
  }

  if (weight_shape.GetDims().size() != 2) {
    REPORT_FE_ERROR(
        "[GraphOpt][BtcMulV2QntPcsFus][GetQntPcsMode] dim size of weight does not equal 2, the situation does not "
        "support quant currently.");
    return FAILED;
  }
  // JudgeUnknownShape
  if (UnknownShapeUtils::IsUnknownShapeValue(weight_shape.GetDim(0)) ||
      UnknownShapeUtils::IsUnknownShapeValue(weight_shape.GetDim(1))) {
    FE_LOGW("quantRollbackBiasOptimizeFusion cannot be applied for unknown shape.");
    quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
    return SUCCESS;
  }
  quant_process_mode = QuantProcessMode::BIAS_OPTIMIZE;
  return SUCCESS;
}
REG_PASS("BatchMatmulV2QuantProcessFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         BatchMatmulV2QuantProcessFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "conv2dtd_quant_process_fusion_pass.h"
#include "bias_optimize_quant_rollback_base.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
/*
 *  fusion pattern
 *           input
 *               \
 *             AscendQuant
 *                \
 *                 v
 *     weights--->Conv2DTransposeD--->AscendDequant--->output
 *                ^                    ^
 *               /                    /
 *              /                    /
 *           bias                deq_scale
 */
vector<FusionPattern *> Conv2DTDQuantProcessFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define Conv2DTransposeD quant process fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("Conv2DTransposeDQuantProcessFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_CUBE, {CONV2DTD})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_QUANT})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern);

  return patterns;
}

void Conv2DTDQuantProcessFusionPass::SetCinCoutReverse(ge::NodePtr &nodePtr) {
  (void)ge::AttrUtils::SetBool(nodePtr->GetOpDesc(), ATTR_CIN_COUT_REVERSE, true);
}
REG_PASS("Conv2DTDQuantProcessFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         Conv2DTDQuantProcessFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

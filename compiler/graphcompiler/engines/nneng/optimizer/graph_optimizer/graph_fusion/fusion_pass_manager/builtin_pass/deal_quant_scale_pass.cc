/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deal_quant_scale_pass.h"
#include <string>
#include <cfloat>
#include <cmath>
#include "common/fe_log.h"
#include "common/util/op_info_util.h"
#include "common/platform_utils.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"

namespace fe {
static const string kDealQuantScalePassName = "DealQuantScalePass";
static const std::string PATTERN_QUANT = "quant";
std::vector<FusionPattern *> DealQuantScalePass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("dealquantscale");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][pattern][DefPtn] new an object failed."), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {"AscendQuant"}, true)
          .SetOutput(PATTERN_QUANT);
  patterns.push_back(pattern);
  return patterns;
}

Status DealQuantScalePass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                  vector<ge::NodePtr> &fusionNodes) {
  (void)graph;
  (void)fusionNodes;
  FE_LOGD("Start to do DealQuantScalePass.");
  if (!PlatformUtils::Instance().IsSupportFixpipe()) {
    FE_LOGD("[GraphOpt][GraphFusion][DealQauntSqrtMode] No need to deal qaunt node.");
    return NOT_CHANGED;
  }
  float scale = 0.0;
  bool sqrt_mode = false;
  ge::NodePtr quant_node = GetNodeFromMapping(PATTERN_QUANT, mapping);
  FE_CHECK_NOTNULL(quant_node);
  ge::OpDescPtr op_desc = quant_node->GetOpDesc();
  FE_CHECK_NOTNULL(op_desc);
  (void)ge::AttrUtils::GetBool(op_desc, ATTR_SQRT_MODE, sqrt_mode);
  if (sqrt_mode) {
    FE_LOGD("[GraphOpt][GraphFusion][DealQauntSqrtMode] Sqrt mode has been set, need to skip.");
    return NOT_CHANGED;
  }
  if (!ge::AttrUtils::GetFloat(op_desc, ATTR_SCALE, scale)) {
    REPORT_FE_ERROR("[GraphOpt][GraphFusion][DealQauntSqrtMode] Get quant scale failed!");
    return FAILED;
  }
  if ((scale > 0) && ((scale < MIN_SCALE_VALUE) || (scale > MAX_SCALE_VALUE))) {
    do {
      scale = sqrt(scale);
    } while ((scale < MIN_SCALE_VALUE) || (scale > MAX_SCALE_VALUE));
    if (!ge::AttrUtils::SetFloat(op_desc, ATTR_SCALE, scale)) {
      REPORT_FE_ERROR("[GraphOpt][GraphFusion][DealQauntSqrtMode] Set quant scale failed!");
      return FAILED;
    }
    if (!ge::AttrUtils::SetBool(op_desc, ATTR_SQRT_MODE, true)) {
      REPORT_FE_ERROR("[GraphOpt][GraphFusion][DealQauntSqrtMode] Set sqrt mode failed!");
      return FAILED;
    }
  } else {
    if (!ge::AttrUtils::SetBool(op_desc, ATTR_SQRT_MODE, false)) {
      REPORT_FE_ERROR("[GraphOpt][GraphFusion][DealQauntSqrtMode] Set sqrt mode failed!");
      return FAILED;
    }
  }
  return SUCCESS;
}

REG_PASS(kDealQuantScalePassName, SECOND_ROUND_BUILT_IN_GRAPH_PASS,
         DealQuantScalePass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "quant_bias_optimize_switch_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"
#include "common/configuration.h"
#include "common/aicore_util_constants.h"

namespace fe {
namespace {
static const std::string kPatternQuantBiasOptimize = "pattern_quant_bias_optimize";
static const std::string kQuantBiasOptimizeSwitch = "quant_bias_optimize_switch";
}
vector<FusionPattern *> QuantBiasOptimizeSwitchFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define quant bias optimize switch fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("QuantBiasOptimizeSwitchFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(kPatternQuantBiasOptimize, {QUANT_BIAS_OPTIMIZATION})
          .SetOutput(kPatternQuantBiasOptimize);
  patterns.push_back(pattern);

  return patterns;
}

Status QuantBiasOptimizeSwitchFusionPass::Fusion(ge::ComputeGraph &graph, fe::PatternFusionBasePass::Mapping &mapping,
                                                 vector<ge::NodePtr> &fusion_nodes) {
  (void)graph;
  (void)fusion_nodes;
  if (Configuration::Instance(AI_CORE_NAME).IsEnableQuantBiasOptimize()) {
    return NOT_CHANGED;
  }
  ge::NodePtr quant_bias_optimize_node = GetNodeFromMapping(kPatternQuantBiasOptimize, mapping);
  FE_CHECK_NOTNULL(quant_bias_optimize_node);
  ge::OpDescPtr op_desc = quant_bias_optimize_node->GetOpDesc();
  FE_CHECK_NOTNULL(op_desc);
  (void)ge::AttrUtils::SetBool(op_desc, kQuantBiasOptimizeSwitch, false);
  FE_LOGD("Node[%s, %s]: set bias optimize switch off successfully.", op_desc->GetName().c_str(),
          op_desc->GetType().c_str());
  return SUCCESS;
}
REG_PASS("ZQuantBiasOptimizeSwitchFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         QuantBiasOptimizeSwitchFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

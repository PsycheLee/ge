/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "maxpool_quant_process_fusion_pass.h"
#include "bias_optimize_quant_rollback_base.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
static const std::string PATTERN_ANTIQUANT = "pattern_antiquant";
static const std::string ANTIQUANT         = "AscendAntiQuant";
static const std::string MAXPOOL           = "MaxPool";

/*
 *  fusion pattern
 *
 *  MaxPool/ConcatV2 ---> AscendQuant ---> AscendAntiQuant ---> MaxPool--->
 *                                  |
 *                                  v
 *               MaxPool/ConcatV2 ---> AscendQuant --->
 *                      |
 *                      `------------> MaxPool--->
 *
 */
vector<FusionPattern *> MaxPoolQuantProcessFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define MaxPool quant process fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("MaxPoolQuantProcessFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_ANTIQUANT, {ANTIQUANT})
      .AddOpDesc(PATTERN_CUBE, {MAXPOOL})
      .SetInputs(PATTERN_ANTIQUANT, {PATTERN_QUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_ANTIQUANT})
      .SetOutput(PATTERN_CUBE);
  patterns.push_back(pattern);

  return patterns;
}

/*
 * in maxpool quant rollback, we need to remove antiquant node and link edge
 */
Status MaxPoolQuantProcessFusionPass::Fusion(ge::ComputeGraph &graph, fe::PatternFusionBasePass::Mapping &mapping,
                                             vector<ge::NodePtr> &fusion_nodes) {
  (void)fusion_nodes;
  ge::NodePtr quant_node = GetNodeFromMapping(PATTERN_QUANT, mapping);
  ge::NodePtr antiquant = GetNodeFromMapping(PATTERN_ANTIQUANT, mapping);
  ge::NodePtr maxpool = GetNodeFromMapping(PATTERN_CUBE, mapping);
  auto out_anchor = quant_node->GetInDataAnchor(0)->GetPeerOutAnchor();
  FE_CHECK_NOTNULL(out_anchor);
  ge::NodePtr pre_node = out_anchor->GetOwnerNode();
  FE_CHECK_NOTNULL(pre_node);
  // only when quant node pre_node is MaxPool or ConcatV2, do quant rollback
  if (pre_node->GetType() != MAXPOOL && pre_node->GetType() != CONCATV2) {
    FE_LOGD("MaxPool node[%s] not need to do quant rollback.", maxpool->GetName().c_str());
    return NOT_CHANGED;
  }
  auto in_anchors = antiquant->GetOutDataAnchor(0)->GetPeerInDataAnchors();
  // relink
  for (auto &in_anchor : in_anchors) {
    (void)ge::GraphUtils::RemoveEdge(antiquant->GetOutDataAnchor(0), in_anchor);
    (void)ge::GraphUtils::AddEdge(out_anchor, in_anchor);
  }
  (void)ge::GraphUtils::RemoveEdge(quant_node->GetOutDataAnchor(0), antiquant->GetInDataAnchor(0));
  if (graph.RemoveNode(antiquant) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][MaxPoolQntPcsFus][Fus] Remove node[%s] failed.", antiquant->GetName().c_str());
    return FAILED;
  }
  FE_LOGD("MaxPool node[%s] quant rollback successfully.", maxpool->GetName().c_str());
  return SUCCESS;
}
REG_PASS("MaxPoolQuantProcessFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         MaxPoolQuantProcessFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

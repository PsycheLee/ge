/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/ub_fusion/tbe_pass/tbe_dynamic_elemwise_broadcast_fusion_pass.h"
#include "common/fe_log.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {

static const string PATTERN_ELTWISE_BROADCAST_1 = "eltwise_or_broadcast_1";
static const string PATTERN_ELTWISE_BROADCAST_2 = "eltwise_or_broadcast_2";

/*
 * @brief: define reduce and elementwise op fusion pattern
 *
 * pattern configuration limit:
 * 1. total min value must be 1 for all head candidated desc.
 * 2. any head candidated desc max value must be 1.
 * 3. output desc can not be itself.
 *
 *    1) Reduce-->ElemWise_1-->ElemWise_2
 *    2) ElemWise_1-->Reduce-->ElemWise_2
 *    3)ElemWise_1-->ElemWise_2-->Reduce
 *
 * fusion node: ElemWise_1, ElemWise_2, Reduce
 *
 * @return BufferFusionPattern: return all valid patterns.
 */
vector<BufferFusionPattern *> TbeDynamicElemwiseBroadcastFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;
  string elemwise_broadcast_pass_name = "TbeElemwiseBroadcastFusion";

  BufferFusionPattern *pattern = new (std::nothrow) BufferFusionPattern(elemwise_broadcast_pass_name);
  FE_CHECK((pattern == nullptr), REPORT_FE_ERROR("[SubGraphOpt][DymElemBroadFus][DefPtn] new an object failed."),
           return patterns);
  FE_LOGD("Start to define %s pass pattern.", elemwise_broadcast_pass_name.c_str());
  // define pattern rules
  pattern
      ->AddOpDesc(PATTERN_ELTWISE_BROADCAST_1, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                  TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .AddOpDesc(PATTERN_ELTWISE_BROADCAST_2, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_NUM_MAX, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .SetHead({PATTERN_ELTWISE_BROADCAST_1})
      .SetOutputs(PATTERN_ELTWISE_BROADCAST_1, {PATTERN_ELTWISE_BROADCAST_2}, TBE_OUTPUT_BRANCH_SINGLE, true)
      .SetOutputs(PATTERN_ELTWISE_BROADCAST_2, {}, TBE_OUTPUT_BRANCH_SINGLE, true);

  patterns.push_back(pattern);
  FE_LOGD("End to define %s pass pattern by broadcast and elemwise.", elemwise_broadcast_pass_name.c_str());

  return patterns;
}

Status TbeDynamicElemwiseBroadcastFusionPass::GetFusionNodes(const BufferFusionMapping &mapping,
                                                             vector<ge::NodePtr> &fusion_nodes) {
  FE_LOGD("Begin to do TbeDynamicElemwiseBroadcastFusionPass.");
  fusion_nodes = GetMatchedNodes(mapping);
  for (auto &node : fusion_nodes) {
    if (ge::AttrUtils::SetStr(node->GetOpDesc(), "_ub_fusion_op_type", "EltwiseBroadcastFusionOp")) {
      FE_LOGD("Node[%s]: set ub_fusion_op_type[EltwiseBroadcastFusionOp] successfully.", node->GetName().c_str());
    }
  }
  FE_LOGD("End to do TbeDynamicElemwiseBroadcastFusionPass.");
  return SUCCESS;
}

REG_BUFFER_FUSION_PASS("TbeDynamicElemwiseBroadcastFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeDynamicElemwiseBroadcastFusionPass, FE_PASS);
}  // namespace fe

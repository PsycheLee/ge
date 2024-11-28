/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tbe_elemwise_quant_fusion_pass.h"
#include <string>
#include <vector>
#include "common/fe_log.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {
namespace {
const string kPatternElemwise = "eltwise";
const string kPatternQuant = "quant";
const size_t kInputSizeLimit = 2;
const string kOpTypeElt = "Eltwise";
}

vector<BufferFusionPattern *> TbeElemwiseQuantFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;

  string pattern_name1 = "TbeElemwiseQuantFusionPattern";
  BufferFusionPattern *pattern1 = new (std::nothrow) BufferFusionPattern(pattern_name1);
  FE_CHECK(pattern1 == nullptr, FE_LOGE("Fail to create new pattern[%s].", pattern_name1.c_str()), return patterns);
  FE_LOGD("Start to define %s buffer fusion pass pattern.", pattern_name1.c_str());
  // define pattern Elemwise -> AscendQuant
  pattern1
      ->AddOpDesc(kPatternElemwise, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                  TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(kPatternQuant, {OP_PATTERN_QUANT}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .SetHead({kPatternElemwise})
      .SetOutputs(kPatternElemwise, {kPatternQuant});
  patterns.push_back(pattern1);
  FE_LOGD("End to define %s buffer fusion pass pattern.", pattern_name1.c_str());
  return patterns;
}

/*
 * @brief: parse nodes matched in mapping and call DoFusion
 * @param [in] graph: original graph
 * @param [out] mapping: nodes matched by pattern
 * @return bool: fusion status ok or not.
 */
Status TbeElemwiseQuantFusionPass::GetFusionNodes(const BufferFusionMapping &mapping,
                                                  vector<ge::NodePtr> &fusion_nodes) {
  FE_LOGD("Begin to verify fused nodes for TbeTbeElemwiseQuantFusionPass ub fusion pass.");
  vector<ge::NodePtr> elemwise_nodes = GetMatchedNodesByDescName(kPatternElemwise, mapping);
  if (elemwise_nodes.size() != 1) {
    FE_LOGE("There should be only one elemwise node, but actually is [%zu.]", elemwise_nodes.size());
    return FAILED;
  }
  ge::NodePtr elemwise_node = elemwise_nodes.at(0);
  FE_CHECK(elemwise_node == nullptr, FE_LOGW("Null pointer is unexpected."), return FAILED);
  if (elemwise_node->GetType() == kOpTypeElt) {
    FE_LOGD("The type of elemwise node[%s, %s] can not be Eltwise.", elemwise_node->GetName().c_str(),
            elemwise_node->GetType().c_str());
    return SUCCESS;
  }

  if (elemwise_node->GetOpDesc()->GetInputsSize() != kInputSizeLimit) {
    FE_LOGD("The elemwise node[%s] should have two input tensors, but actually is [%zu]",
            elemwise_node->GetName().c_str(), elemwise_node->GetOpDesc()->GetInputsSize());
    return SUCCESS;
  }
  fusion_nodes = GetMatchedNodes(mapping);
  FE_LOGD("End to verify fused nodes for TbeTbeElemwiseQuantFusionPass ub fusion pass.");
  return SUCCESS;
}

REG_BUFFER_FUSION_PASS("TbeElemwiseQuantFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeElemwiseQuantFusionPass, FE_PASS);
}  // namespace fe

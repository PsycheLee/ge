/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/ub_fusion/tbe_pass/tbe_dynamic_elemwise_reduce_fusion_pass.h"
#include "common/fe_log.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {

static const string PATTERN_REDUCE = "reduce";
static const string PATTERN_ELTWISE0 = "eltwise0";
static const string PATTERN_ELTWISE1 = "eltwise1";
static const string PATTERN_ELTWISE2 = "eltwise2";

/*
 * @brief: define reduce and elementwise op fusion pattern
 *
 * ElemWise_1-->Reduce-->ElemWise_2
 *
 * fusion node: ElemWise_1, ElemWise_2, Reduce
 *
 * @return BufferFusionPattern: return all valid patterns.
 */
vector<BufferFusionPattern *> TbeDynamicElemwiseReduceFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;

  string elemwise_reduce_pass_name = "TbeElemwiseReduceFusion";
  BufferFusionPattern *pattern = new (std::nothrow) BufferFusionPattern(elemwise_reduce_pass_name);
  FE_CHECK((pattern == nullptr), REPORT_FE_ERROR("[SubGraphOpt][DynmElemRdcFus][DefPtn] new an object failed."),
           return patterns);
  FE_LOGD("Start to define %s pass pattern.", elemwise_reduce_pass_name.c_str());
  // define pattern rules
  pattern
      ->AddOpDesc(PATTERN_ELTWISE0, {OP_PATTERN_ELEMWISE}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                  TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .AddOpDesc(PATTERN_ELTWISE1, {OP_PATTERN_ELEMWISE}, TBE_PATTERN_NUM_NONE, TBE_PATTERN_NUM_MAX,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .AddOpDesc(PATTERN_REDUCE, {OP_PATTERN_COMMONREDUCE}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .AddOpDesc(PATTERN_ELTWISE2, {OP_PATTERN_ELEMWISE}, TBE_PATTERN_NUM_NONE, TBE_PATTERN_NUM_MAX,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .SetHead({PATTERN_ELTWISE0})
      .SetOutputs(PATTERN_ELTWISE0, {PATTERN_ELTWISE1}, TBE_OUTPUT_BRANCH_SINGLE, true)
      .SetOutputs(PATTERN_ELTWISE1, {PATTERN_REDUCE}, TBE_OUTPUT_BRANCH_SINGLE, true)
      .SetOutputs(PATTERN_REDUCE, {PATTERN_ELTWISE2}, TBE_OUTPUT_BRANCH_SINGLE, true);
  patterns.push_back(pattern);
  FE_LOGD("End to define %s pass pattern by reduce and elemwise.", elemwise_reduce_pass_name.c_str());

  string elemwise_reduce_pass_name1 = "TbeElemwiseReduceFusion1";
  BufferFusionPattern *pattern1 = new (std::nothrow) BufferFusionPattern(elemwise_reduce_pass_name1);
  FE_CHECK((pattern1 == nullptr), REPORT_FE_ERROR("[SubGraphOpt][DynmElemRdcFus][DefPtn] new an object failed."),
           return patterns);
  FE_LOGD("Start to define %s pass pattern.", elemwise_reduce_pass_name1.c_str());
  // define pattern rules
  pattern1
      ->AddOpDesc(PATTERN_REDUCE, {OP_PATTERN_COMMONREDUCE}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                  TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .AddOpDesc(PATTERN_ELTWISE2, {OP_PATTERN_ELEMWISE}, TBE_PATTERN_NUM_NONE, TBE_PATTERN_NUM_MAX,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_DYNAMIC)
      .SetHead({PATTERN_REDUCE})
      .SetOutputs(PATTERN_REDUCE, {PATTERN_ELTWISE2}, TBE_OUTPUT_BRANCH_SINGLE, true);
  patterns.push_back(pattern1);
  FE_LOGD("End to define %s pass pattern by reduce and elemwise.", elemwise_reduce_pass_name1.c_str());

  return patterns;
}

/*
 * @brief: parse nodes matched in mapping and call DoFusion
 * @param [in] graph: original graph
 * @param [out] mapping: nodes matched by pattern
 * @return bool: fusion status ok or not.
 */
Status TbeDynamicElemwiseReduceFusionPass::GetFusionNodes(const BufferFusionMapping &mapping,
                                                          vector<ge::NodePtr> &fusion_nodes) {
  FE_LOGD("Begin to do TbeDynamicElemwiseReduceFusionPass.");
  std::vector<ge::NodePtr> elemwise0_nodes = GetMatchedNodesByDescName(PATTERN_ELTWISE0, mapping);
  std::vector<ge::NodePtr> elemwise1_nodes = GetMatchedNodesByDescName(PATTERN_ELTWISE1, mapping);
  std::vector<ge::NodePtr> elemwise2_nodes = GetMatchedNodesByDescName(PATTERN_ELTWISE2, mapping);
  if (elemwise0_nodes.empty() && elemwise1_nodes.empty() && elemwise2_nodes.empty()) {
    FE_LOGD("Both elemwise nodes before reduce node and after reduce node are empty. No need to do fusion.");
    return SUCCESS;
  }

  fusion_nodes = GetMatchedNodes(mapping);
  FE_LOGD("End to do TbeDynamicElemwiseReduceFusionPass.");
  return SUCCESS;
}

REG_BUFFER_FUSION_PASS("TbeDynamicElemwiseReduceFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeDynamicElemwiseReduceFusionPass, FE_PASS);
}  // namespace fe

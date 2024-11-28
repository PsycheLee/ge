/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/ub_fusion/tbe_pass/tbe_eltwise_cast_fusion_pass.h"
#include <string>
#include <vector>
#include "common/fe_log.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {
namespace {
const string PATTERN_ELTWISE = "eltwise";
const string PATTERN_CAST = "cast";
const string CAST = "Cast";
const string PATTERN_OTHER_OUTPUT = "OutputData";
const vector<string> eltWiseWhiteList = {"Relu", "Add", "Mul", "Sqrt"};
}

/*
 * @brief:  define multi elementwise fusion pattern
 *
 * pattern configuration limit:
 * 1. total min value must be 1 for all head candidated desc.
 * 2. any head candidated desc max value must be 1.
 * 3. output desc can not be itself.
 *
 *    1) ElemWise-->Cast
 *    2) Cast-->ElemWise
 *    3 ElemWise-->Cast
 *          |
 *          V
 *      OtherOutput
 *    4) Cast-->ElemWise
 *          |
 *          V
 *      OtherOutput
 * fusion node: ElemWise, Cast
 *
 * @return BufferFusionPattern: return all valid patterns.
 */
vector<BufferFusionPattern*> TbeEltwiseCastFusionPass::DefinePatterns() {
  vector<BufferFusionPattern*> patterns;

  const string pass_name1 = "TbeEltwiseCastFusion";

  BufferFusionPattern* pattern1 = new (std::nothrow) BufferFusionPattern(pass_name1);

  FE_CHECK((pattern1 == nullptr), REPORT_FE_ERROR("[SubGraphOpt][TbeEltwiseCastFusion][DefPtn] new an object failed."),
           return patterns);

  FE_LOGD("Start to define %s pass pattern.", pass_name1.c_str());

  // define pattern rules
  pattern1->AddOpDesc(PATTERN_ELTWISE, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                      TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(PATTERN_CAST, {CAST}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID,
                 ONLY_SUPPORT_STATIC, true)
      .SetHead({PATTERN_ELTWISE})
      .SetOutputs(PATTERN_ELTWISE, {PATTERN_CAST}, TBE_OUTPUT_BRANCH_SINGLE, true)
      .SetOutputs(PATTERN_CAST, {}, TBE_OUTPUT_BRANCH_DEFAULT, false, true);

  patterns.push_back(pattern1);
  FE_LOGD("End to define %s pass pattern.", pass_name1.c_str());

  const string pass_name2 = "TbeCastEltwiseFusion";

  BufferFusionPattern* pattern2 = new (std::nothrow) BufferFusionPattern(pass_name2);

  FE_CHECK((pattern2 == nullptr), REPORT_FE_ERROR("[SubGraphOpt][TbeCastEltwiseFusion][DefPtn] new an object failed."),
           return patterns);

  FE_LOGD("Start to define %s pass pattern.", pass_name2.c_str());

  // define pattern rules
  pattern2->AddOpDesc(PATTERN_ELTWISE, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                      TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(PATTERN_CAST, {CAST}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID,
                 ONLY_SUPPORT_STATIC, true)
      .SetHead({PATTERN_CAST})
      .SetOutputs(PATTERN_CAST, {PATTERN_ELTWISE}, TBE_OUTPUT_BRANCH_SINGLE, true)
      .SetOutputs(PATTERN_ELTWISE, {}, TBE_OUTPUT_BRANCH_DEFAULT, true, true);

  patterns.push_back(pattern2);
  FE_LOGD("End to define %s pass pattern.", pass_name2.c_str());

  const string pass_name3 = "TbeMultiEltwiseCastFusion";

  BufferFusionPattern* pattern3 = new (std::nothrow) BufferFusionPattern(pass_name3);

  FE_CHECK((pattern3 == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][TbeMultiEltwiseCastFusion][DefPtn] new an object failed."), return patterns);

  FE_LOGD("Start to define %s pass pattern.", pass_name3.c_str());

  // define pattern rules
  pattern3->AddOpDesc(PATTERN_ELTWISE, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                      TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(PATTERN_CAST, {CAST}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID,
                 ONLY_SUPPORT_STATIC, true)
      .AddOpDesc(PATTERN_OTHER_OUTPUT, {TBE_PATTERN_OUTPUT_NODE}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .SetHead({PATTERN_ELTWISE})
      .SetOutputs(PATTERN_ELTWISE, {PATTERN_CAST, PATTERN_OTHER_OUTPUT}, TBE_OUTPUT_BRANCH_MULTI, true, false)
      .SetOutputs(PATTERN_CAST, {}, TBE_OUTPUT_BRANCH_DEFAULT, false, true)
      .SetOutputs(PATTERN_OTHER_OUTPUT, {}, TBE_OUTPUT_BRANCH_DEFAULT, true, true);

  patterns.push_back(pattern3);
  FE_LOGD("End to define %s pass pattern.", pass_name3.c_str());

  const string pass_name4 = "TbeMultiCastEltwiseFusion";

  BufferFusionPattern* pattern4 = new (std::nothrow) BufferFusionPattern(pass_name4);

  FE_CHECK((pattern4 == nullptr),
           REPORT_FE_ERROR("[SubGraphOpt][TbeMultiCastEltwiseFusion][DefPtn] new an object failed."), return patterns);

  FE_LOGD("Start to define %s pass pattern.", pass_name4.c_str());

  // define pattern rules
  pattern4->AddOpDesc(PATTERN_ELTWISE, {OP_PATTERN_ELEMWISE, OP_PATTERN_BROAD_CAST}, TBE_PATTERN_NUM_DEFAULT,
                      TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .AddOpDesc(PATTERN_CAST, {CAST}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID,
                 ONLY_SUPPORT_STATIC, true)
      .AddOpDesc(PATTERN_OTHER_OUTPUT, {TBE_PATTERN_OUTPUT_NODE}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_GROUPID_INVALID, ONLY_SUPPORT_STATIC)
      .SetHead({PATTERN_CAST})
      .SetOutputs(PATTERN_CAST, {PATTERN_ELTWISE, PATTERN_OTHER_OUTPUT}, TBE_OUTPUT_BRANCH_MULTI, true, false)
      .SetOutputs(PATTERN_ELTWISE, {}, TBE_OUTPUT_BRANCH_DEFAULT, false, true)
      .SetOutputs(PATTERN_OTHER_OUTPUT, {}, TBE_OUTPUT_BRANCH_DEFAULT, true, true);

  patterns.push_back(pattern4);
  FE_LOGD("End to define %s pass pattern.", pass_name4.c_str());

  return patterns;
}

/*
 * @brief: parse nodes matched in mapping and call DoFusion
 * @param [in] graph: original graph
 * @param [out] mapping: nodes matched by pattern
 * @return bool: fusion status ok.
 */
Status TbeEltwiseCastFusionPass::GetFusionNodes(const BufferFusionMapping& mapping, vector<ge::NodePtr>& fusion_nodes) {
  FE_LOGD("Begin to do TbeEltwiseCastFusionPass!");
  vector<ge::NodePtr> castNodes = GetMatchedNodesByDescName(PATTERN_CAST, mapping);
  bool validCastType = false;
  for (const auto& castNode : castNodes) {
    FE_CHECK(castNode == nullptr, FE_LOGD("cast node is null"), return FAILED);
    ge::OpDescPtr castDesc = castNode->GetOpDesc();
    auto castInput = castDesc->MutableInputDesc(0);
    auto castOutput = castDesc->MutableOutputDesc(0);
    if (castInput == nullptr || castOutput == nullptr) {
      continue;
    }
    ge::DataType castInputDataType = castInput->GetDataType();
    ge::DataType castOutputDataType = castOutput->GetDataType();
    validCastType = (castInputDataType == ge::DT_FLOAT16 && castOutputDataType == ge::DT_FLOAT) ||
                    (castInputDataType == ge::DT_FLOAT && castOutputDataType == ge::DT_FLOAT16);
  }

  fusion_nodes = GetMatchedNodes(mapping);
  if (!validCastType) {
    fusion_nodes.clear();
    FE_LOGD("TbeEltwiseCastFusionPass UB fusion only support cast FP16<->FP32.");
    return SUCCESS;
  }

  // check whether in the eltWiseWhiteList
  vector<ge::NodePtr> eltWiseNodes = GetMatchedNodesByDescName(PATTERN_ELTWISE, mapping);
  for (const auto &eltWiseNode : eltWiseNodes) {
    if (find(eltWiseWhiteList.begin(), eltWiseWhiteList.end(), eltWiseNode->GetType()) == eltWiseWhiteList.end()) {
      fusion_nodes.clear();
      FE_LOGD("eltwise type [%s] is not support in the eltWiseWhiteList, skip fusion.",
              eltWiseNode->GetType().c_str());
      return SUCCESS;
    }
  }

  // the output_data can't be fused
  for (auto& item : mapping) {
    auto opdesc = find(item.first->types.begin(), item.first->types.end(), TBE_PATTERN_OUTPUT_NODE);
    if (opdesc != item.first->types.end()) {
      for (auto& node : item.second) {
        auto node_ptr = find(fusion_nodes.begin(), fusion_nodes.end(), node);
        if (node_ptr != fusion_nodes.end()) {
          fusion_nodes.erase(node_ptr);
        }
      }
    }
  }
  FE_LOGD("End to do TbeEltwiseCastFusionPass!");
  return SUCCESS;
}

REG_BUFFER_FUSION_PASS("TbeEltwiseCastFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeEltwiseCastFusionPass, FE_PASS);
}  // namespace fe

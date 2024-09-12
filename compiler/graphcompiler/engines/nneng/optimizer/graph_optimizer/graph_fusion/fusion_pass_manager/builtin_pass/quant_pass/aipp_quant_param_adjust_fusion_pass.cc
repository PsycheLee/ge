/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aipp_quant_param_adjust_fusion_pass.h"
#include <string>
#include <nlohmann/json.hpp>
#include "common/fe_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
static const char* kPatternAipp = "aipp";
static const char* kPatternQuant = "quant";
static const char* kTypeQuant = "AscendQuant";
static const char* kTypeAipp = "Aipp";

// when soc version before v300, AIPP only support uint8 to uint8 trans, wo we need adjust param in math
vector<FusionPattern *> AippQuantParamAdjust::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("aippQuantParamAdjustFusion");
  FE_CHECK(pattern == nullptr,
    REPORT_FE_ERROR("[GraphOpt][TfTagNoCstFold][DefPtn] new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(kPatternAipp, {kTypeAipp})
    .AddOpDesc(kPatternQuant, {kTypeQuant}, true)
    .SetInputs(kPatternQuant, {kPatternAipp})
    .SetOutput(kPatternQuant);
  patterns.push_back(pattern);
  return patterns;
}

Status AippQuantParamAdjust::UpdateAippJsonStr(const ge::NodePtr aipp_node, std::vector<int64_t> &aipp_mean_vec) {
  std::string aipp_cfg_str;
  if (!ge::AttrUtils::GetStr(aipp_node->GetOpDesc(), kAippConfigPath, aipp_cfg_str)) {
    FE_LOGE("[GraphOpt][AippQuantProc][UpdateAippJsonStr]Aipp[%s] get config path attr failed.",
            aipp_node->GetName().c_str());
    return FAILED;
  }
  nlohmann::json aipp_cfg_json;
  try {
    aipp_cfg_json = nlohmann::json::parse(aipp_cfg_str);
  } catch (nlohmann::json::exception &ex) {
    REPORT_CALL_ERROR("E29999", "Failed to parse aipp_cfg_str, which [%s] is invalid, err:%s", aipp_cfg_str.c_str(),
                      ex.what());
    FE_LOGE(FAILED, "Failed to parse aipp_cfg_str, which [%s] is invalid, err:%s", aipp_cfg_str.c_str(), ex.what());
    return FAILED;
  }
  for (size_t i = 0; i < aipp_mean_vec.size(); ++i) {
    aipp_cfg_json[std::get<0>(kAippKey[i])] = static_cast<int32_t>(aipp_mean_vec[i]);
    aipp_cfg_json[std::get<1>(kAippKey[i])] = static_cast<float>(0);
  }
  std::string new_str = aipp_cfg_json.dump();
  if (!ge::AttrUtils::SetStr(aipp_node->GetOpDesc(), kAippConfigPath, new_str)) {
    FE_LOGE("[GraphOpt][AippQuantProc][UpdateAippJsonStr]Aipp[%s] set new config path attr failed.",
            aipp_node->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status AippQuantParamAdjust::Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) {
  (void)graph;
  (void)fusion_nodes;
  ge::NodePtr quant_node = GetNodeFromMapping(kPatternQuant, mapping);
  FE_CHECK_NOTNULL(quant_node);
  if (!quant_node->GetOpDesc()->HasAttr(kAippQuantNeedAdjust)) {
    return SUCCESS;
  }
  ge::NodePtr aipp_node = GetNodeFromMapping(kPatternAipp, mapping);
  FE_LOGD("Aipp quant param adjust pass proc begin.");
  FE_CHECK_NOTNULL(aipp_node);
  std::vector<int64_t> aipp_mean_vec;
  if (!ge::AttrUtils::GetListInt(aipp_node->GetOpDesc(), kAippQuantMeanVec, aipp_mean_vec) ||
      aipp_mean_vec.empty()) {
    REPORT_FE_ERROR("[GraphOpt][AippQuantProc][Fusion]Aipp[%s] get mean attr failed.",
                    aipp_node->GetName().c_str());
    return FAILED;
  }
  ge::NamedAttrs aipp_attr;
  if (!ge::AttrUtils::GetNamedAttrs(aipp_node->GetOpDesc(), ge::ATTR_NAME_AIPP, aipp_attr)) {
    REPORT_FE_ERROR("[GraphOpt][AippQuantProc][Fusion]Aipp[%s] has no attr aipp.",
                    aipp_node->GetName().c_str());
    return FAILED;
  }
  float min_val = 0.0;
  for (size_t i = 0; i < aipp_mean_vec.size(); ++i) {
    FE_LOGD("Aipp set chn:%zu mean val:%ld.", i, aipp_mean_vec[i]);
    AippSetAttrValue(aipp_attr, std::get<0>(kAippKey[i]), aipp_mean_vec[i]);
    AippSetAttrValue(aipp_attr, std::get<1>(kAippKey[i]), min_val);
  }
  if (!ge::AttrUtils::SetNamedAttrs(aipp_node->GetOpDesc(), ge::ATTR_NAME_AIPP, aipp_attr)) {
    REPORT_FE_ERROR("[GraphOpt][AvgPolQntPcsFus][PostProc]Aipp[%s] update attr aipp failed.",
                    aipp_node->GetName().c_str());
    return FAILED;
  }
  if (UpdateAippJsonStr(aipp_node, aipp_mean_vec) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][AvgPolQntPcsFus][PostProc]Aipp[%s] update cfg json failed.",
                    aipp_node->GetName().c_str());
    return FAILED;
  }
  (void)ge::AttrUtils::SetFloat(quant_node->GetOpDesc(), ATTR_SCALE, 1);
  (void)ge::AttrUtils::SetFloat(quant_node->GetOpDesc(), ATTR_OFFSET, 0);
  FE_LOGD("Aipp quant param adjust pass proc end.");
  return SUCCESS;
}
REG_PASS("AippQuantParamAdjust", BUILT_IN_EN_ISA_ARCH_V100_GRAPH_PASS,
         AippQuantParamAdjust, SINGLE_SCENE_OPEN | FE_PASS);
REG_PASS("AippQuantParamAdjust", BUILT_IN_EN_ISA_ARCH_V200_GRAPH_PASS,
         AippQuantParamAdjust, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

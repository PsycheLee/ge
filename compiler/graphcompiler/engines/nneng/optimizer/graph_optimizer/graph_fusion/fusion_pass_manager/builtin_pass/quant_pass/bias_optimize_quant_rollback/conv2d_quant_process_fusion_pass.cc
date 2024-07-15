/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "conv2d_quant_process_fusion_pass.h"
#include <cmath>
#include "bias_optimize_quant_rollback_base.h"
#include "common/fe_inner_attr_define.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
namespace {
constexpr const char* SOC_VERSION_ASCEND910B1 = "Ascend910B1";
constexpr const char* SOC_VERSION_ASCEND910B2 = "Ascend910B2";
constexpr const char* SOC_VERSION_ASCEND910B2C = "Ascend910B2C";
constexpr const char* SOC_VERSION_ASCEND910B3 = "Ascend910B3";
constexpr const char* SOC_VERSION_ASCEND910B4 = "Ascend910B4";
constexpr const char* SOC_VERSION_ASCEND910C1 = "Ascend910C1";
constexpr const char* SOC_VERSION_ASCEND910C2 = "Ascend910C2";
constexpr const char* SOC_VERSION_ASCEND910C3 = "Ascend910C3";
constexpr const char* SOC_VERSION_ASCEND910C4 = "Ascend910C4";

// opp not support first aipp with first conv yet
const std::unordered_set<std::string> kAIPPNotSupportedVersion = {
    SOC_VERSION_ASCEND910B1,
    SOC_VERSION_ASCEND910B2,
    SOC_VERSION_ASCEND910B2C,
    SOC_VERSION_ASCEND910B3,
    SOC_VERSION_ASCEND910B4,
    SOC_VERSION_ASCEND910C1,
    SOC_VERSION_ASCEND910C2,
    SOC_VERSION_ASCEND910C3,
    SOC_VERSION_ASCEND910C4
};
}
/*
 *  fusion pattern
 *           input
 *               \
 *             AscendQuant
 *                \
 *                 v
 *     weights--->Conv2D--->AscendDequant--->output
 *                ^          ^
 *               /          /
 *              /          /
 *           bias      deq_scale
 *
 *  fusion pattern1
 *           input
 *               \
 *             AscendQuant
 *                \
 *                Pad
 *                  \
 *                  v
 *     weights--->Conv2D--->AscendDequant--->output
 *                 /           ^
 *                /           /
 *               /           /
 *             bias       deq_scale
 */
vector<FusionPattern *> Conv2DQuantProcessFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define Conv2D quant process fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("Conv2DQuantProcessFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_CUBE, {CONV2D})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_QUANT})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern);

  FusionPattern *pattern1 = new (std::nothrow) FusionPattern("Conv2DQuantProcessFusion1");
  FE_CHECK(pattern1 == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern1->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_PAD, {PAD, PADV3})
      .AddOpDesc(PATTERN_CUBE, {CONV2D})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_PAD, {PATTERN_QUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_PAD})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern1);

  return patterns;
}

Status Conv2DQuantProcessFusionPass::GetCoValue(ge::NodePtr &cube_node, int64_t &co) {
  std::vector<int64_t> filter_dims4_d;
  ge::Format filter_format = static_cast<ge::Format>(ge::GetPrimaryFormat(
      cube_node->GetOpDesc()->GetInputDesc(1).GetFormat()));
  auto filter_shape = cube_node->GetOpDesc()->MutableInputDesc(1)->MutableShape();
  if (filter_format != ge::FORMAT_ND) {
    (void)PadShapeTo4Dim(filter_format, filter_shape.GetDims(), filter_dims4_d);
    if (filter_dims4_d.empty()) {
      REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][GetCoVal] Node[%s] filter_dims4_d is empty.",
                      cube_node->GetName().c_str());
      return FAILED;
    }
    int64_t index_co = GetAxisIndexByFormat(filter_format, "N");
    if (index_co < 0) {
      REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][GetCoVal] Node[%s] index_co is negative, Check filter_format.",
                      cube_node->GetName().c_str());
      return FAILED;
    }
    if (index_co >= static_cast<int64_t>(filter_dims4_d.size())) {
      REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][GetCoVal] Node[%s] index_co is larger than the size of filter dims.",
                      cube_node->GetName().c_str());
      return FAILED;
    }
    co = filter_dims4_d[index_co];
  }
  return SUCCESS;
}

/*
 * Conv2D may have Pad node before
 * so we need to refresh Pad node dtype
 */
Status Conv2DQuantProcessFusionPass::SetPadNodeDataType(const ge::NodePtr &pad_node) const {
  ge::OpDescPtr pad_op_desc = pad_node->GetOpDesc();
  ge::GeTensorDesc pad_input_desc = pad_op_desc->GetInputDesc(0);
  ge::GeTensorDesc pad_output_desc = pad_op_desc->GetOutputDesc(0);
  pad_input_desc.SetDataType(ge::DT_FLOAT16);
  pad_input_desc.SetOriginDataType(ge::DT_FLOAT16);
  pad_output_desc.SetDataType(ge::DT_FLOAT16);
  pad_output_desc.SetOriginDataType(ge::DT_FLOAT16);
  if (pad_op_desc->UpdateInputDesc(0, pad_input_desc) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][SetPadNdDtype] Fail to update input desc of Node[%s].",
                    pad_op_desc->GetName().c_str());
    return FAILED;
  }
  if (pad_op_desc->UpdateOutputDesc(0, pad_output_desc) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][SetPadNdDtype] Fail to update output desc of Node[%s].",
                    pad_op_desc->GetName().c_str());
    return FAILED;
  }
  FE_LOGD("Data type of Pad[%s] has been updated to float during quant rollback", pad_op_desc->GetName().c_str());
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::SetDataTypeOfNodes(const ge::NodePtr &cube_node) {
  ge::DataType data_type = ge::DT_FLOAT;
  ge::DataType target_data_type = ge::DT_FLOAT16;

  if (SetCubeNodeDataType(cube_node, data_type, target_data_type) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][SetDtype] Set cube node[%s] data type failed.",
                    cube_node->GetName().c_str());
    return FAILED;
  }
  FE_LOGD("Set cube node[%s] data type successfully.", cube_node->GetName().c_str());

  ge::NodePtr cube_input_node = cube_node->GetInAllNodes().at(0);
  if (cube_input_node->GetType() == PAD || cube_input_node->GetType() == PADV3) {
    if (SetPadNodeDataType(cube_input_node) != SUCCESS) {
      REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][SetDtype] Set node[%s] data type failed.",
                      cube_input_node->GetName().c_str());
      return FAILED;
    }
    FE_LOGD("Set pad node[%s] data type successfully.", cube_input_node->GetName().c_str());
  }
  return SUCCESS;
}

ge::NodePtr Conv2DQuantProcessFusionPass::GetCubeNodeInputNode(const ge::NodePtr &cube_node) const {
  ge::NodePtr node_after_quant = cube_node;
  ge::NodePtr cube_input_node = cube_node->GetInAllNodes().at(0);
  if (cube_input_node->GetType() == PAD || cube_input_node->GetType() == PADV3) {
    node_after_quant = cube_input_node;
  }
  return node_after_quant;
}

Status Conv2DQuantProcessFusionPass::GetAippCfgInfo(const ge::NodePtr &aipp_node) {
  ge::NamedAttrs aipp_attr;
  if (!ge::AttrUtils::GetNamedAttrs(aipp_node->GetOpDesc(), ge::ATTR_NAME_AIPP, aipp_attr)) {
    REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][GetAippCfgInfo] Aipp[%s] has no attr aipp.",
                    aipp_node->GetName().c_str());
    return FAILED;
  }
  ge::OpDescPtr op_desc = aipp_node->GetOpDesc();
  const auto &in_tensor = op_desc->MutableInputDesc(0);
  FE_CHECK_NOTNULL(in_tensor);
  auto input_shape = in_tensor->MutableShape();
  ge::Format input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(in_tensor->GetFormat()));
  int32_t index_c = GetAxisIndexByFormat(input_format, "C");
  if (index_c < 0) {
    REPORT_FE_ERROR("[GraphOpt][GetQntPcsMode][GetAippCfgInfo]Can not get C index of format [%s]",
                    ge::TypeUtils::FormatToSerialString(input_format).c_str());
    return FAILED;
  }
  int64_t c_num = input_shape.GetDim(index_c);
  if (c_num <= 0 || c_num > kMaxChnNum) {
    REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][GetAippCfgInfo]Aipp[%s] axis c's size[%ld] is out of range.",
                    op_desc->GetName().c_str(), c_num);
    return FAILED;
  }
  FE_LOGD("Aipp's channel num is %ld.", c_num);
  for (int64_t i = 0; i < c_num; ++i) {
    int64_t val_i = 0;
    AippGetInt64Value(aipp_attr, std::get<0>(kAippKey[i]), val_i);
    aipp_chn_info_.mean_chn_vec.emplace_back(val_i);
    float val_f = 0.0;
    AippGetFloatValue(aipp_attr, std::get<1>(kAippKey[i]), val_f);
    aipp_chn_info_.min_chn_vec.emplace_back(val_f);
    AippGetFloatValue(aipp_attr, std::get<2>(kAippKey[i]), val_f);
    aipp_chn_info_.var_reci_chn_vec.emplace_back(val_f);
  }
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::CheckAippVarChn(const ge::NodePtr &aipp_node, bool &equal) {
  if (GetAippCfgInfo(aipp_node) != SUCCESS) {
    return FAILED;
  }
  for (size_t i = 0; i < aipp_chn_info_.var_reci_chn_vec.size(); ++i) {
    if (!FloatEqual(aipp_chn_info_.var_reci_chn_vec[i], aipp_chn_info_.var_reci_chn_vec[0])) {
      FE_LOGD("Aipp not all var channel's value is equal.");
      equal = false;
      return SUCCESS;
    }
  }
  equal = true;
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::IsAippWithFirstConv(const ge::NodePtr &quant_node, ge::NodePtr &aipp_node) {
  if (!Configuration::Instance(AI_CORE_NAME).IsEnableFirstLayerQuantization()) {
    return SUCCESS;
  }
  if (quant_node->GetAllInDataAnchorsSize() != 1) {
    FE_LOGD("Quant node(%s)'s in data size not one.", quant_node->GetName().c_str());
    return SUCCESS;
  }
  ge::InDataAnchorPtr anchor = quant_node->GetInDataAnchor(0);
  if (anchor == nullptr || anchor->GetPeerOutAnchor() == nullptr) {
    REPORT_FE_ERROR("[GraphOpt][Conv2DQntPcsFus][IsAippWithFirstConv]Quant[%s] has no in anchor.",
                    quant_node->GetName().c_str());
    return FAILED;
  }
  ge::NodePtr pre_node = anchor->GetPeerOutAnchor()->GetOwnerNode();
  if (pre_node == nullptr || pre_node->GetType() != AIPP) {
    FE_LOGD("Quant[%s]'s first in node is not aipp.", quant_node->GetName().c_str());
    return SUCCESS;
  }
  ISAArchVersion arch_version = PlatformUtils::Instance().GetIsaArchVersion();
  std::string soc_version = PlatformUtils::Instance().GetSocVersion();
  if (kAIPPNotSupportedVersion.count(soc_version) != 0 || (arch_version == ISAArchVersion::EN_ISA_ARCH_V100)) {
    FE_LOGD("Current version not support yet.");
    return SUCCESS;
  }

  if ((arch_version != ISAArchVersion::EN_ISA_ARCH_V200) && (arch_version != ISAArchVersion::EN_ISA_ARCH_V220)) {
    FE_LOGD("Current arch version:%d no need adjust param.", static_cast<int32_t>(arch_version));
    aipp_with_first_conv_type_ = AIPPFirstConvType::NO_NEED_ADJUST_TYPE;
    return SUCCESS;
  }
  bool equal = false;
  if (CheckAippVarChn(pre_node, equal) != SUCCESS) {
    return FAILED;
  }
  if (!equal) {
    return SUCCESS;
  }
  aipp_node = pre_node;
  (void)ge::AttrUtils::SetBool(quant_node->GetOpDesc(), kAippQuantNeedAdjust, true);
  FE_LOGD("Check is Aipp With First Conv.");
  aipp_with_first_conv_type_ = AIPPFirstConvType::NEED_ADJUST_TYPE;
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::QuantParamRevise(const ge::NodePtr &quant_node) {
  FE_CHECK_NOTNULL(dequant_node_);
  float q_scale = 0;
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), ATTR_SCALE, q_scale);
  if (FloatEqual(q_scale, 0)) {
    REPORT_FE_ERROR("[GraphOpt][QntParamRevise]Quant[%s] scale is 0.", quant_node->GetName().c_str());
    return FAILED;
  }
  float new_scale = FloatEqual(aipp_chn_info_.var_reci_chn_vec[0], 0) ? 0 : (1 / aipp_chn_info_.var_reci_chn_vec[0]);
  (void)ge::AttrUtils::SetFloat(quant_node->GetOpDesc(), ATTR_SCALE, new_scale);
  float new_offset = 0.0;
  size_t i = 0;
  for (i = 0; i < aipp_chn_info_.mean_chn_vec.size(); ++i) {
    new_offset += (aipp_chn_info_.mean_chn_vec[i] + aipp_chn_info_.min_chn_vec[i]);
  }
  if (i > 0) {
    new_offset /= i;
  }
  mean_aipp_ = new_offset;
  new_offset = new_offset - kBaseOffset;
  (void)ge::AttrUtils::SetFloat(quant_node->GetOpDesc(), ATTR_OFFSET, new_offset);
  FE_LOGD("Set Quant[%s] scale form %f to %f, and offset %f.", quant_node->GetName().c_str(), q_scale, new_scale,
          new_offset);
  float scale_rate = new_scale / q_scale;
  (void)ge::AttrUtils::SetFloat(dequant_node_->GetOpDesc(), kQuantScaleRate, scale_rate);
  scale_rate_ = scale_rate;
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::GetQuantProcessMode(ge::NodePtr &quant_node, ge::NodePtr &cube_node,
                                                         QuantProcessMode &quant_process_mode) {
  if (!IsCubeNodeSupported(cube_node)) {
    quant_process_mode = QuantProcessMode::QUANT_ROLLBACK;
    return SUCCESS;
  }
  int32_t index_c;
  ge::OpDescPtr op_desc_ptr = quant_node->GetOpDesc();
  const auto &in_tensor = op_desc_ptr->MutableInputDesc(0);
  FE_CHECK_NOTNULL(in_tensor);
  auto input_shape = in_tensor->MutableShape();
  ge::Format input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(op_desc_ptr->GetInputDescPtr(0)->GetFormat()));
  index_c = GetAxisIndexByFormat(input_format, "C");
  if (index_c < 0) {
    REPORT_FE_ERROR("[GraphOpt][GetQntPcsMode] Can not get C index of format [%s]",
                    ge::TypeUtils::FormatToSerialString(input_format).c_str());
    return FAILED;
  }
  if (UnknownShapeUtils::IsUnknownShapeValue(input_shape.GetDim(index_c))) {
    FE_LOGD("Conv2d Bias optimize cannot be applied for unknown shape.");
    quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
    return SUCCESS;
  }
  ge::NodePtr aipp_node = nullptr;
  Status ret = IsAippWithFirstConv(quant_node, aipp_node);
  if (ret != SUCCESS) {
    return ret;
  }
  /*
   * if channel > 16 or IS AIPPFirstConvType; do bias optimize
   * if channel <= 16; do quant rollback
   */
  int64_t fp16_c0_val = GetC0ValByDataType(ge::DT_FLOAT16);
  bool is_cube_support_float16 = IsCubeSupportDtype(cube_node, ge::DT_FLOAT16);
  if (input_shape.GetDim(index_c) > fp16_c0_val || !is_cube_support_float16 ||
      (aipp_with_first_conv_type_ != AIPPFirstConvType::NONE_TYPE)) {
    quant_process_mode = QuantProcessMode::BIAS_OPTIMIZE;
    if (aipp_with_first_conv_type_ == AIPPFirstConvType::NEED_ADJUST_TYPE) {
      quant_node_ = quant_node;
      aipp_node_ = aipp_node;
      return QuantParamRevise(quant_node);
    }
  } else {
    quant_process_mode = QuantProcessMode::QUANT_ROLLBACK;
  }
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::PostProcAfterOptimize(vector<ge::NodePtr> &fusion_nodes) {
  if (aipp_with_first_conv_type_ != AIPPFirstConvType::NEED_ADJUST_TYPE) {
    return SUCCESS;
  }
  FE_CHECK_NOTNULL(aipp_node_);
  int64_t mean_tmp = 0;
  std::vector<int64_t> aipp_mean_vec;
  for (size_t i = 0; i < aipp_chn_info_.mean_chn_vec.size(); ++i) {
    mean_tmp = round((aipp_chn_info_.mean_chn_vec[i] + aipp_chn_info_.min_chn_vec[i]) - mean_aipp_) + kBaseOffset;
    aipp_mean_vec.emplace_back(mean_tmp);
  }
  if (!ge::AttrUtils::SetListInt(aipp_node_->GetOpDesc(), kAippQuantMeanVec, aipp_mean_vec)) {
    REPORT_FE_ERROR("[GraphOpt][AvgPolQntPcsFus][PostProc]Aipp[%s] set mean attr aipp failed.",
                    aipp_node_->GetName().c_str());
    return FAILED;
  }
  for (const auto node : fusion_nodes) {
    if (node->GetType() != QUANT_BIAS_OPTIMIZATION) {
      continue;
    }
    (void)ge::AttrUtils::SetFloat(node->GetOpDesc(), kQuantScaleRate, scale_rate_);
    FE_LOGD("Set bias host cpu op scale_rate:%f.", scale_rate_);
    break;
  }
  return SUCCESS;
}

Status Conv2DQuantProcessFusionPass::Fusion(ge::ComputeGraph &graph, fe::PatternFusionBasePass::Mapping &mapping,
                                            vector<ge::NodePtr> &fusion_nodes) {
  aipp_with_first_conv_type_ = AIPPFirstConvType::NONE_TYPE;
  mean_aipp_ = 0.0;
  scale_rate_ = 0.0;
  quant_node_ = nullptr;
  aipp_node_ = nullptr;
  aipp_chn_info_.mean_chn_vec.clear();
  aipp_chn_info_.min_chn_vec.clear();
  aipp_chn_info_.var_reci_chn_vec.clear();
  dequant_node_ = GetNodeFromMapping(PATTERN_DEQUANT, mapping);
  FE_CHECK(dequant_node_ == nullptr,
           REPORT_FE_ERROR("[GraphOpt][Conv2dQuant][Fus]DequantNode is null, fusion failed."),
           return PARAM_INVALID);
  ge::NodePtr cube_node = GetNodeFromMapping(PATTERN_CUBE, mapping);
  FE_CHECK(cube_node == nullptr,
           REPORT_FE_ERROR("[GraphOpt][Conv2dQuant][Fus]Cube_node is null, fusion failed."),
           return PARAM_INVALID);
  FE_LOGD("Conv2d[%s] quant pass proc begin.", cube_node->GetName().c_str());
  Status ret = BiasOptimizeQuantRollbackBase::Fusion(graph, mapping, fusion_nodes);
  if (ret != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv2dQuantProc][Fusion]Bias optimize fusion failed.");
    return ret;
  }
  return PostProcAfterOptimize(fusion_nodes);
}
REG_PASS("Conv2DQuantProcessFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         Conv2DQuantProcessFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

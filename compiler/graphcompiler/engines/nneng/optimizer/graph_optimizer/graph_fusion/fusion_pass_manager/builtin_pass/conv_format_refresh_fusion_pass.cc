/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/conv_format_refresh_fusion_pass.h"
#include "common/fe_log.h"
#include "common/util/op_info_util.h"
#include "common/fe_utils.h"
#include "common/string_utils.h"
#include "common/op_info_common.h"
#include "ops_store/ops_kernel_manager.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
namespace {
const string kPatternConv = "conv_pattern";
const std::vector<ge::Format> kConvValidInputFormatVec = {
        ge::FORMAT_NCHW,  ge::FORMAT_NHWC,  ge::FORMAT_HWCN,  ge::FORMAT_CHWN, ge::FORMAT_NC1HWC0};
}
vector<FusionPattern *> ConvFormatRefreshFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;

  FusionPattern *pattern = new (std::nothrow) FusionPattern("ConvFormatRefreshFusionPattern");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][ConvFormatRefsh] Fail to new an object."), return patterns);

  pattern->AddOpDesc(kPatternConv, {CONV2D}).SetOutput(kPatternConv);
  patterns.push_back(pattern);

  return patterns;
}

Status ConvFormatRefreshFusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                           vector<ge::NodePtr> &fusion_nodes) {
  (void)graph;
  (void)fusion_nodes;
  ge::NodePtr conv_node = GetNodeFromMapping(kPatternConv, mapping);
  FE_CHECK(conv_node == nullptr, REPORT_FE_ERROR("[GraphOpt][ConvFormatRefsh][Fusion] Conv node is nullptr."),
           return FAILED);
  ge::OpDescPtr op_desc = conv_node->GetOpDesc();
  FE_LOGD("Begin to try to refresh the format of conv node[%s, %s].",
          conv_node->GetName().c_str(), conv_node->GetType().c_str());
  // 1. check whether to refresh format
  ge::Format target_format = ge::FORMAT_RESERVED;
  ge::GeShape target_shape;
  if (!IsNeedFreshFormat(conv_node, target_format, target_shape)) {
    FE_LOGD("No need to refresh the format of conv node[%s, %s].",
            conv_node->GetName().c_str(), conv_node->GetType().c_str());
    return NOT_CHANGED;
  }
  FE_LOGD("The target format for node[%s, %s]'s first input is [%s] and target shape is [%s].",
          conv_node->GetName().c_str(), conv_node->GetType().c_str(), FormatToStr(target_format).c_str(),
          StringUtils::IntegerVecToString(target_shape.GetDims()).c_str());

  // 2. update format and shape
  ge::GeTensorDescPtr input_tensor_desc = op_desc->MutableInputDesc(0);
  if (input_tensor_desc == nullptr) {
    FE_LOGW("The input desc is null.");
    return NOT_CHANGED;
  }
  ge::GeShape input_shape = input_tensor_desc->GetShape();
  ge::Format input_format = input_tensor_desc->GetFormat();

  input_tensor_desc->SetShape(target_shape);
  input_tensor_desc->SetFormat(target_format);
  // 3. check accuracy support
  if (!CheckAccuracySupported(conv_node)) {
    FE_LOGD("Op[%s, %s] is not supported if set format of first input to [%s].",
            FormatToStr(target_format).c_str(), conv_node->GetName().c_str(), conv_node->GetType().c_str());
    input_tensor_desc->SetShape(input_shape);
    input_tensor_desc->SetFormat(input_format);
    return NOT_CHANGED;
  }

  FE_LOGI("The first input's format of op[%s, %s] has been set to [%s] and shape has been set to [%s].",
          conv_node->GetName().c_str(), conv_node->GetType().c_str(), FormatToStr(target_format).c_str(),
          StringUtils::IntegerVecToString(target_shape.GetDims()).c_str());
  return SUCCESS;
}

bool ConvFormatRefreshFusionPass::IsNeedFreshFormat(const ge::NodePtr &conv_node, ge::Format &target_format,
                                                    ge::GeShape &target_shape) {
  ge::ConstGeTensorDescPtr input_tensor_ptr = conv_node->GetOpDesc()->GetInputDescPtr(0);
  if (input_tensor_ptr == nullptr) {
    FE_LOGD("The first input tensor of node[%s, %s] is null.",
            conv_node->GetName().c_str(), conv_node->GetType().c_str());
    return false;
  }
  ge::Format input_format = input_tensor_ptr->GetFormat();
  ge::Format input_primary_format = static_cast<ge::Format>(ge::GetPrimaryFormat(input_format));
  FE_LOGD("Format of first input tensor of node[%s, %s] is [%s].",
          conv_node->GetName().c_str(), conv_node->GetType().c_str(), FormatToStr(input_format).c_str());

  if (conv_node->GetInDataAnchor(0) == nullptr ||
      conv_node->GetInDataAnchor(0)->GetPeerOutAnchor() == nullptr ||
      conv_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode() == nullptr) {
    return false;
  }
  ge::OutDataAnchorPtr peer_out_anchor = conv_node->GetInDataAnchor(0)->GetPeerOutAnchor();
  ge::NodePtr peer_out_node = peer_out_anchor->GetOwnerNode();
  ge::ConstGeTensorDescPtr output_tensor_ptr =
          peer_out_node->GetOpDesc()->GetOutputDescPtr(static_cast<uint32_t>(peer_out_anchor->GetIdx()));
  if (output_tensor_ptr == nullptr) {
    FE_LOGD("The output tensor[%d] of node[%s, %s] is null.", peer_out_anchor->GetIdx(),
            peer_out_node->GetName().c_str(), peer_out_node->GetType().c_str());
    return false;
  }

  if (input_tensor_ptr->GetOriginFormat() != output_tensor_ptr->GetOriginFormat() ||
      input_tensor_ptr->GetOriginShape().GetDims() != output_tensor_ptr->GetOriginShape().GetDims()) {
    FE_LOGD("The origin format and shape is not same with the peer output tensor.");
    return false;
  }

  ge::Format peer_out_format = output_tensor_ptr->GetFormat();
  FE_LOGD("Format of output tensor[%d] of node[%s, %s] is [%s].", peer_out_anchor->GetIdx(),
          peer_out_node->GetName().c_str(), peer_out_node->GetType().c_str(),
          FormatToStr(peer_out_format).c_str());

  ge::Format peer_out_primary_format = static_cast<ge::Format>(ge::GetPrimaryFormat(peer_out_format));
  if (peer_out_primary_format == ge::FORMAT_NC1HWC0 && ge::HasC0Format(peer_out_format)) {
    int64_t peer_out_format_c0 = ge::GetC0Value(peer_out_format);
    int64_t conv_c0 = GetC0ValByOpDescAndDtype(conv_node->GetOpDesc(), input_tensor_ptr->GetDataType());
    if (conv_c0 != peer_out_format_c0) {
      FE_LOGD("The c0 value[%ld] of op[%s, %s] is not same with the c0[%ld] of peer out tensor.",
              conv_c0, conv_node->GetName().c_str(), conv_node->GetType().c_str(), peer_out_format_c0);
      return false;
    }
  }
  bool is_peer_out_format_valid =
          std::find(kConvValidInputFormatVec.begin(), kConvValidInputFormatVec.end(), peer_out_primary_format)
          != kConvValidInputFormatVec.end();
  if (is_peer_out_format_valid && input_primary_format != peer_out_primary_format) {
    target_format = peer_out_format;
    target_shape = output_tensor_ptr->GetShape();
    return true;
  }

  return false;
}

REG_PASS("ConvFormatRefreshFusionPass", BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS,
         ConvFormatRefreshFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}

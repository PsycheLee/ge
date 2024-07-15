/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/node_optimizer/concat_n_optimizer.h"
#include <memory>
#include <vector>
#include "common/aicore_util_attr_define.h"
#include "common/fe_inner_attr_define.h"
#include "common/fe_type_utils.h"
#include "common/fe_graph_common.h"
#include "common/platform_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"

using namespace ge;
namespace fe {
const int kInputShapeLimit1 = 2;
const int kRealDimNchwToHwcn = 3;
const int kDeepth = 100;
const std::string kATTR_CAN_REUSED_FOR_CONCAT_OPTIMIZE = "can_reused_for_concat_optimize";
const std::string kLxSlice = "lxslice";

bool ConcatNOptimizer::CheckConcatInputAligned(const ge::OpDescPtr &op_desc_ptr) const {
  for (size_t i = 0; i < op_desc_ptr->GetAllInputsSize(); i++) {
    auto input_desc = op_desc_ptr->MutableInputDesc(i);
    if (input_desc->MutableShape().GetDimNum() != kInputShapeLimit1) {
      return false;
    }
    int64_t c0_val = GetC0ValByDataType(input_desc->GetDataType());
    if (input_desc->MutableShape().GetDim(1) % c0_val != 0) {
      FE_LOGD("Concat node[%s] has input is not aligned.", op_desc_ptr->GetName().c_str());
      return false;
    }
  }
  return true;
}

void ConcatNOptimizer::GetRealConcatDimFromOriginalFormatToFormat(const ge::OpDescPtr &op_desc,
                                                                 int64_t &concat_dim) const {
  (void)ge::AttrUtils::GetInt(op_desc, CONCAT_DIM, concat_dim);
  ge::GeTensorDesc input_tensor = op_desc->GetInputDesc(0);
  auto input_format = ge::GetPrimaryFormat(input_tensor.GetFormat());
  ge::Format input_orinal_format = input_tensor.GetOriginFormat();
  ge::GeShape input_orinal_shape_shape = input_tensor.GetOriginShape();

  if (concat_dim < 0) {
    FE_LOGD("Concat_dim[%ld] is nagtive number, change it to positive.", concat_dim);
    concat_dim = static_cast<int64_t>(input_orinal_shape_shape.GetDimNum()) + concat_dim;
  }
  FE_LOGD("GetRealConcatDim start node: %s, positive concat dim: %ld, input original shape size: %zu.",
          op_desc->GetName().c_str(), concat_dim, input_orinal_shape_shape.GetDimNum());

  bool condition_nd_fractalz = input_format == FORMAT_FRACTAL_NZ;
  if (condition_nd_fractalz) {
    FE_LOGD("GetRealConcatDimFromOriginalFormatToFormat condition_nd_fractalz: %d.", condition_nd_fractalz);
    if (input_orinal_shape_shape.GetDimNum() == kInputShapeLimit1) {
      if (concat_dim == 0) {
        concat_dim = 1;
      } else if (concat_dim == 1 && CheckConcatInputAligned(op_desc)) {
        concat_dim = 0;
      }
    }
    FE_LOGD("meet condition_nd_fractalz: %d, change concat_dim to %ld.", condition_nd_fractalz, concat_dim);
  }
  bool condition_nchw_hwcn = input_orinal_format == FORMAT_NCHW && input_format == FORMAT_HWCN;
  if (condition_nchw_hwcn) {
    FE_LOGD("meet condition_nchw_to_hwcn: %d, change concat_dim to %d.", condition_nchw_hwcn, kRealDimNchwToHwcn);
    concat_dim = kRealDimNchwToHwcn;
  }
  FE_LOGD("GetRealConcatDim end node:%s, concatdim: %ld.", op_desc->GetName().c_str(), concat_dim);
}

Status ConcatNOptimizer::CalcTensorSize(ge::GeTensorDesc &tensor_desc, int64_t &tensor_size,
                                       int32_t &output_real_calc_flag) const {
  // verify the tensor
  if (TensorComputeUtil::VerifyTensor(tensor_desc) != SUCCESS) {
    FE_LOGD("Fail to verify this tensor.");
    return FAILED;
  }

  int64_t element_cnt;
  if (TensorComputeUtil::GetElementCountByMultiply(tensor_desc, element_cnt) != SUCCESS) {
    FE_LOGD("Fail to calculate tensor size.");
    return FAILED;
  }
  ge::DataType data_type = tensor_desc.GetDataType();
  if (TensorComputeUtil::GetTensorSizeByDataType(element_cnt, data_type, tensor_size, output_real_calc_flag) !=
      SUCCESS) {
    FE_LOGD("Fail to get tensor size by element count and datatype.");
    return FAILED;
  }
  return SUCCESS;
}

bool ConcatNOptimizer::Check32Align(ge::NodePtr concat_node) const {
  for (size_t i = 0; i < concat_node->GetAllInDataAnchors().size(); i++) {
    int64_t tensor_size = 0;
    int32_t flag = 1;
    ge::GeTensorDesc tensor_desc = concat_node->GetOpDesc()->GetInputDesc(i);
    if (CalcTensorSize(tensor_desc, tensor_size, flag) != SUCCESS) {
      return false;
    }
    if (tensor_size % 32 != 0) {
      return false;
    }
  }
  return true;
}

void ConcatNOptimizer::GetFirstOutAnchorNotInDeleteList(const ge::InDataAnchorPtr &input_anchor,
                                                       ge::OutDataAnchorPtr &src_anchor,
                                                       int current_deep) const {
  if (current_deep >= kDeepth) {
    return;
  }
  auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
  if (peer_out_anchor == nullptr) {
      return;
  }
  auto peer_node = peer_out_anchor->GetOwnerNode();
  if (peer_node == nullptr) {
      return;
  }
  if (kGeDeleteOpType.count(peer_node->GetType()) != 0) {
    auto in_anchor = peer_node->GetInDataAnchor(0);
    if (in_anchor == nullptr) {
      FE_LOGD("node:%s in data anchor of %d is nullptr.", peer_node->GetName().c_str(), 0);
      return;
    }
    GetFirstOutAnchorNotInDeleteList(in_anchor, src_anchor, current_deep + 1);
  } else {
    src_anchor = peer_out_anchor;
  }
  return;
}

bool ConcatNOptimizer::HasSameSrc(const ge::NodePtr &concat_node) const {
  set<ge::OutDataAnchorPtr> src_anchors;
  for (const ge::InDataAnchorPtr &input_anchor : concat_node->GetAllInDataAnchors()) {
    ge::OutDataAnchorPtr src_anchor = nullptr;
    GetFirstOutAnchorNotInDeleteList(input_anchor, src_anchor, 0);
    src_anchors.insert(src_anchor);
  }
  return src_anchors.size() != concat_node->GetAllInDataAnchors().size();
}

bool ConcatNOptimizer::IsAiCoreOp(const ge::NodePtr &node) {
  ge::OpDescPtr op_desc = node->GetOpDesc();
  OpImplType op_impl_type;
  int64_t imply_value = 0;
  (void)ge::AttrUtils::GetInt(op_desc, FE_IMPLY_TYPE, imply_value);
  op_impl_type = GetMainImplType<OpImplType>(imply_value);
  bool is_aicore_op = false;
  is_aicore_op = op_impl_type == EN_IMPL_CUSTOM_TIK || op_impl_type == EN_IMPL_CUSTOM_TBE ||
                 op_impl_type == EN_IMPL_HW_TIK || op_impl_type == EN_IMPL_HW_TBE;
  return is_aicore_op;
}

bool ConcatNOptimizer::IsLxFusionOp(const ge::NodePtr &node) const {
  std::string op_name = node->GetName();
  size_t pos = op_name.find(kLxSlice);
  if (pos != std::string::npos) {
    return true;
  }
  return false;
}

bool ConcatNOptimizer::ValidInputNode(ge::NodePtr concat_node) const {
  for (auto in_node : concat_node->GetInDataNodes()) {
    if (!IsAiCoreOp(in_node)) {
      return false;
    }
    std::string op_type = in_node->GetType();
    auto input_nodes = in_node->GetInDataNodes();
    if ((op_type == RESHAPE) && (!input_nodes.empty())) {
      op_type = input_nodes.at(0)->GetType();
    }
    std::vector<std::string> NOT_SUPPORT_TYPE = {DATA,
                                                 REFDATA,
                                                 VARIABLE,
                                                 CONSTANTOP,
                                                 CONSTANT,
                                                 "HcomBroadcast",
                                                 "HcomAllGather",
                                                 "HcomAllReduce",
                                                 "HcomReduceScatter",
                                                 "HcomReduce"};
    bool not_support = false;
    not_support = std::find(NOT_SUPPORT_TYPE.begin(), NOT_SUPPORT_TYPE.end(), op_type) != NOT_SUPPORT_TYPE.end();
    if (not_support) {
      FE_LOGD("In node %s type is not support, %s can not optimize.", in_node->GetName().c_str(),
              concat_node->GetName().c_str());
      return false;
    }
  }
  return true;
}

bool ConcatNOptimizer::InputCheck(ge::NodePtr concat_node) const {
  string node_name = concat_node->GetName();
  bool check32_align = Check32Align(concat_node) || concat_node->GetAllInDataAnchorsSize() == 1;
  bool has_same_src = HasSameSrc(concat_node);
  bool valid_input_node = ValidInputNode(concat_node);
  if (!check32_align) {
    FE_LOGD("Input tensor size of concat can not be divided by 32, %s can not optimize.", node_name.c_str());
  }
  if (has_same_src) {
    FE_LOGD("Concat has same input, %s can not optimize.", node_name.c_str());
  }
  if (!valid_input_node) {
    FE_LOGD("Concat node[%s] has place holder input, and it's parent op is Data.", node_name.c_str());
  }
  return check32_align && !has_same_src && valid_input_node;
}

bool ConcatNOptimizer::OutputCheck(ge::NodePtr concat_node) const {
  for (auto output_anchor : concat_node->GetAllOutDataAnchors()) {
    for (size_t i = 0; i < output_anchor->GetPeerInDataAnchors().size(); i++) {
      auto peerAnchor = output_anchor->GetPeerInDataAnchors().at(i);
      FE_CHECK(peerAnchor == nullptr, FE_LOGD("Node %s in anchor is null", concat_node->GetName().c_str()),
               return false);
      auto next_node = peerAnchor->GetOwnerNode();
      auto output_nodes = next_node->GetOutDataNodes();
      if ((next_node->GetType() == RESHAPE) && (!output_nodes.empty())) {
        next_node = output_nodes.at(0);
      }
      ge::OpDescPtr next_node_desc = next_node->GetOpDesc();
      string next_node_name = next_node_desc->GetName();
      bool is_virtual_op = false;
      bool no_task = false;
      bool output_reuse_input = false;
      bool no_padding_continuous_input = false;
      (void)ge::AttrUtils::GetBool(next_node_desc, ge::ATTR_NAME_NOTASK, no_task);
      (void)ge::AttrUtils::GetBool(next_node_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, output_reuse_input);
      (void)ge::AttrUtils::GetBool(next_node_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT,
                                   no_padding_continuous_input);
      is_virtual_op = no_task || output_reuse_input || no_padding_continuous_input;
      if (is_virtual_op) {
        FE_LOGD("Next node %s has _no_task attribute, %s can't optimize.", next_node_name.c_str(),
                concat_node->GetName().c_str());
        return false;
      }
    }
  }
  return true;
}

// judge concat_node peer node output whether can be reused
bool ConcatNOptimizer::IsPeerOutputCanReUsed(const ge::NodePtr &concat_node) const {
  std::string node_name = concat_node->GetName();
  auto input_size = concat_node->GetAllInDataAnchorsSize();
  for (uint32_t index = 0; index < input_size; ++index) {
    auto input_anchor = concat_node->GetInDataAnchor(index);
    if (input_anchor == nullptr) {
      continue;
    }
    auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }
    auto peer_node = peer_out_anchor->GetOwnerNode();
    auto outupt_idx = peer_out_anchor->GetIdx();
    auto output_tensor_desc = peer_node->GetOpDesc()->MutableOutputDesc(outupt_idx);
    if (output_tensor_desc == nullptr) {
      FE_LOGW("Concat [%s] peer input node [%s], get output desc[%d] failed.",
              node_name.c_str(), peer_node->GetName().c_str(), outupt_idx);
      return false;
    }
    bool can_reused = true;
    (void)ge::AttrUtils::GetBool(output_tensor_desc, kATTR_CAN_REUSED_FOR_CONCAT_OPTIMIZE, can_reused);
    if (!can_reused) {
      FE_LOGD("Concat [%s] peer node [%s] output [%d] cannot reused, can not set no task flag.",
              node_name.c_str(), peer_node->GetName().c_str(), outupt_idx);
      return false;
    }
  }
  return true;
}

void ConcatNOptimizer::SetPeerOutputWhetherCanReUsed(const ge::NodePtr &concat_node) const {
  std::string node_name = concat_node->GetName();
  auto input_size = concat_node->GetAllInDataAnchorsSize();
  for (uint32_t index = 0; index < input_size; ++index) {
    auto input_anchor = concat_node->GetInDataAnchor(index);
    if (input_anchor == nullptr) {
      continue;
    }
    auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }
    auto outupt_idx = peer_out_anchor->GetIdx();
    auto peer_node = peer_out_anchor->GetOwnerNode();
    auto output_tensor_desc = peer_node->GetOpDesc()->MutableOutputDesc(outupt_idx);
    if (output_tensor_desc == nullptr) {
      FE_LOGI("Concat [%s] peer input node [%s], get output desc[%d] not success.",
              node_name.c_str(), peer_node->GetName().c_str(), outupt_idx);
      continue;
    }
    ge::AttrUtils::SetBool(output_tensor_desc, kATTR_CAN_REUSED_FOR_CONCAT_OPTIMIZE, false);
  }
}

bool ConcatNOptimizer::NeedSkip(const ge::NodePtr &node, const ge::OpDescPtr &op_desc) const {
  bool is_not_concat = op_desc->GetType() != fe::CONCATD && op_desc->GetType() != fe::CONCATV2D;
  string node_name = op_desc->GetName();
  if (is_not_concat) {
    return true;
  }
  int64_t concat_dim = -1;
  (void)GetRealConcatDimFromOriginalFormatToFormat(op_desc, concat_dim);
  if (concat_dim != 0) {
    FE_LOGD("concat_dim is not 0, %s can not optimize.", node_name.c_str());
    return true;
  }

  if (UnknownShapeUtils::IsUnknownShapeOp(*node->GetOpDesc())) {
    FE_LOGD("Concat op[%s] is unknown shape op, can not optimize.", node_name.c_str());
    return true;
  }

  if (!InputCheck(node)) {
    FE_LOGD("Concat input check failed, %s can not optimize.", node_name.c_str());
    return true;
  }

  if (!OutputCheck(node)) {
    return true;
  }

  if (InvalidMemType(op_desc)) {
    FE_LOGD("Concat mem type check failed, %s can not optimize.", node_name.c_str());
    return true;
  }

  if (!IsPeerOutputCanReUsed(node)) {
    return true;
  }

  if (FeGraphCommon::IsNodeOfUnknownGraph(*node)) {
    FE_LOGD("Onwer graph is dynamic graph, %s can not optimize.", node_name.c_str());
    return true;
  }

  if (IsLxFusionOp(node)) {
    FE_LOGD("Concat op[%s] is lxfusion op, can not optimize.", node_name.c_str());
    return true;
  }
  return false;
}

bool ConcatNOptimizer::IsPreNodeAttrValid(const ge::OpDescPtr &pre_node_desc, bool &fusion_virtual_op_flag,
                                         const string &node_name) const {
  string pre_node_name = pre_node_desc->GetName();
  bool is_continous_input = false;
  bool is_continous_output = false;
  bool is_ref = false;
  bool no_task = false;
  bool output_reuse_input = false;
  bool no_padding_continuous_input = false;
  vector<int64_t> output_index;
  (void)ge::AttrUtils::GetBool(pre_node_desc, ge::ATTR_NAME_CONTINUOUS_INPUT, is_continous_input);
  (void)ge::AttrUtils::GetBool(pre_node_desc, ge::ATTR_NAME_CONTINUOUS_OUTPUT, is_continous_output);
  (void)ge::AttrUtils::GetBool(pre_node_desc, ge::ATTR_NAME_REFERENCE, is_ref);
  (void)ge::AttrUtils::GetListInt(pre_node_desc, ge::ATOMIC_ATTR_OUTPUT_INDEX, output_index);
  (void)ge::AttrUtils::GetBool(pre_node_desc, ge::ATTR_NAME_NOTASK, no_task);
  (void)ge::AttrUtils::GetBool(pre_node_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, output_reuse_input);
  (void)ge::AttrUtils::GetBool(pre_node_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, no_padding_continuous_input);
  if (is_continous_input) {
    FE_LOGD("Previous node %s has continuous_input attribute, %s can't optimize.", pre_node_name.c_str(),
            node_name.c_str());
    fusion_virtual_op_flag = false;
    return false;
  }
  if (is_continous_output) {
    FE_LOGD("Previous node %s has continuous_output attribute, %s can't optimize.", pre_node_name.c_str(),
            node_name.c_str());
    fusion_virtual_op_flag = false;
    return false;
  }
  if (is_ref) {
    FE_LOGD("Previous node %s has reference attribute, %s can't optimize.", pre_node_name.c_str(), node_name.c_str());
    fusion_virtual_op_flag = false;
    return false;
  }
  bool is_virtual_op = no_task || output_reuse_input || no_padding_continuous_input;
  if (is_virtual_op) {
    FE_LOGD("Previous node %s has _no_task attribute, %s can't optimize.", pre_node_name.c_str(), node_name.c_str());
    fusion_virtual_op_flag = false;
    return false;
  }
  if (!output_index.empty()) {
    FE_LOGD("Previous node %s has atomic output, %s can not optimize.", pre_node_name.c_str(), node_name.c_str());
    fusion_virtual_op_flag = false;
    return false;
  }
  return true;
}

bool ConcatNOptimizer::CheckValidMultiRef(const ge::InDataAnchorPtr &input_anchor) const {
  auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
  if (peer_out_anchor == nullptr) {
    return false;
  }
  auto in_anchors = peer_out_anchor->GetPeerInDataAnchors();
  if (in_anchors.size() == 1) {
    return true;
  }

  for (const auto &anchor : in_anchors) {
    if (anchor->GetOwnerNode()->GetType() == NETOUTPUT) {
      return false;
    }
  }
  return true;
}

Status ConcatNOptimizer::SetFusionVirtualOp(const ge::ComputeGraph &graph) const {
  FE_LOGD("start to do ConcatNOptimizer");
  ge::ComputeGraph::Vistor<ge::NodePtr> nodes = graph.GetDirectNode();
  for (auto &node : nodes) {
    ge::OpDescPtr op_desc = node->GetOpDesc();
    string node_name = op_desc->GetName();
    if (NeedSkip(node, op_desc)) {
      FE_LOGD("node:[%s] need to skip.", node_name.c_str());
      continue;
    }

    bool fusion_virtual_op_flag = true;
    for (auto input_anchor : node->GetAllInDataAnchors()) {
      if (!CheckValidMultiRef(input_anchor)) {
        fusion_virtual_op_flag = false;
        FE_LOGD("Node[%s] has invalid input[multiRef to NetOutput], need to skip.", node_name.c_str());
        break;
      }
      ge::OutDataAnchorPtr pre_out_anchor = nullptr;
      GetFirstOutAnchorNotInDeleteList(input_anchor, pre_out_anchor, 0);
      if (pre_out_anchor == nullptr) {
        continue;
      }
      ge::OpDescPtr pre_node_desc = pre_out_anchor->GetOwnerNode()->GetOpDesc();
      FE_CHECK_NOTNULL(pre_node_desc);
      if (!IsPreNodeAttrValid(pre_node_desc, fusion_virtual_op_flag, node_name)) {
        break;
      }
    }

    if (fusion_virtual_op_flag) {
      FE_LOGD("node[%s] start to set concat attribute", node->GetName().c_str());
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOTASK, true);
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
      (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, true);
      (void)ge::AttrUtils::SetInt(op_desc, ge::ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, 0);
      SetPeerOutputWhetherCanReUsed(node);
    }
  }
  FE_LOGD("end to do ConcatNOptimizer.");
  return fe::SUCCESS;
}
}  // namespace fe

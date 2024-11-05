/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cube_trans_fixpipe_fusion_pass.h"
#include "common/configuration.h"
#include "common/util/op_info_util.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"

namespace fe {
static const string kPatternCube = "cube";
static const string kPatternTrans = "transdata";
std::vector<FusionPattern *> CubeTransFixpipeFusionPass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("cube_trans_fixpipe");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][pattern][DefPtn] new an object failed."), return patterns);
  pattern->AddOpDesc(kPatternCube, kSupportFixpipeCubeTypeVec)
         .AddOpDesc(kPatternTrans, {TRANSDATA})
         .SetInputs(kPatternTrans, {kPatternCube})
         .SetOutput(kPatternTrans);
  patterns.push_back(pattern);
  return patterns;
}

Status CubeTransFixpipeFusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                          std::vector<ge::NodePtr> &new_nodes) {
  (void)new_nodes;
  ClearPasses();

  ge::NodePtr cube_node = GetNodeFromMapping(kPatternCube, mapping);
  ge::NodePtr trans_node = GetNodeFromMapping(kPatternTrans, mapping);
  FE_CHECK(cube_node == nullptr, REPORT_FE_ERROR("[GraphOpt][FixpipePss][Fusion] cube node is nullptr."),
           return FAILED);
  FE_CHECK(trans_node == nullptr, REPORT_FE_ERROR("[GraphOpt][FixpipePss][Fusion] transdata node is nullptr."),
           return FAILED);
  if (cube_node->GetOutDataNodesSize() > 1) {
    return NOT_CHANGED;
  }
  if (!trans_node->GetInControlNodes().empty() || !trans_node->GetOutControlNodes().empty()) {
    return NOT_CHANGED;
  }
  auto cube_desc = cube_node->GetOpDesc();
  if (cube_desc->MutableInputDesc(0)->GetDataType() != ge::DT_FLOAT) {
    return NOT_CHANGED;
  }
  if (UnknownShapeUtils::IsUnknownShapeOp(*cube_desc)) {
    return NOT_CHANGED;
  }
  if (!ReadConfig(true)) {
    return NOT_CHANGED;
  }
  ge::AttrUtils::SetBool(trans_node->GetOpDesc(), kAttrFakeCubeNode, true);
  FixPipeNodeInfo cur_head_info(trans_node, trans_node);
  cur_head_info.SetIsHeadNode(true);
  cycle_detector_ = ge::GraphUtils::CreateCycleDetector(trans_node->GetOwnerComputeGraph());
  FE_CHECK(cycle_detector_ == nullptr, REPORT_FE_ERROR("[GraphOpt][FixpipePss][Fusion] cycle_detector_ is nullptr."),
           return FAILED);
  GenerateMatchedPasses(cur_head_info);
  ModfiyMatchedPasses();
  for (auto &pass : m_matchpasses_) {
    FE_LOGD("Fusion matched_pass pass_id = %d", pass.pass_index);
    for (auto &node : pass.m_opnodes) {
      FE_LOGD("Fusion node_name = %s type = %s", node.GetNode()->GetName().c_str(),
              node.GetNode()->GetType().c_str());
    }
  }
  trans_node->GetOpDesc()->DelAttr(kAttrFakeCubeNode);
  // relink && modify shape
  for (auto &fixpipe_pass : m_matchpasses_) {
    if (RelinkAndChangeShape(graph, cube_node, fixpipe_pass) != SUCCESS) {
      return FAILED;
    }
  }
  if (trans_node->GetOutDataNodesSize() == 0) {
    graph.RemoveNode(trans_node);
  }
  return SUCCESS;
}

bool CubeTransFixpipeFusionPass::CheckInOtherPass(const ge::NodePtr &node, const uint32_t &pass_index) const {
  for (auto &pass : m_matchpasses_) {
    if (pass.pass_index == pass_index) {
      continue;
    }
    for (auto &node_ptr : pass.m_opnodes) {
      if (node == node_ptr.GetNode()) {
        return true;
      }
    }
  }
  return false;
}

Status CubeTransFixpipeFusionPass::RelinkAndChangeShape(ge::ComputeGraph &graph, const ge::NodePtr &cube_node,
                                                        const FixPipePassInfo &fixpipe_pass) const {
  if (fixpipe_pass.m_opnodes.size() < kPassMinSize) {
    return SUCCESS;
  }
  ge::NodePtr cast_node = nullptr;
  ge::NodePtr final_trans = nullptr;
  std::vector<ge::NodePtr> fixpipe_nodes;
  for (auto &node : fixpipe_pass.m_opnodes) {
    if (node.GetNode()->GetType() == CAST) {
      cast_node = node.GetNode();
      continue;
    }
    if (node.GetNode()->GetType() != TRANSDATA) {
      fixpipe_nodes.emplace_back(node.GetNode());
    }
  }
  auto trans_node = fixpipe_pass.m_opnodes.front().GetNode();
  auto next_node = fixpipe_pass.m_opnodes[1].GetNode();
  auto last_node = fixpipe_pass.m_opnodes.back().GetNode();
  // Relink
  if (trans_node->GetOutDataNodesSize() == 0) {
    auto trans_in_anchor = trans_node->GetInDataAnchor(0);
    ge::GraphUtils::RemoveEdge(trans_node->GetInDataAnchor(0)->GetPeerOutAnchor(), trans_in_anchor);
    RelinkTransNode(last_node, trans_node, fixpipe_pass.unit_index);
    final_trans = trans_node;
  } else {
    auto trans_opdesc = trans_node->GetOpDesc();
    auto trans_opdesc_bak = ge::AttrUtils::CopyOpDesc(trans_opdesc);
    trans_opdesc_bak->SetName("trans_TransData_fixpipe_" + std::to_string(GetAtomicId()));
    ge::NodePtr new_trans = graph.AddNode(trans_opdesc_bak);
    auto trans_peer_in_anchor = next_node->GetInDataAnchor(0);
    ge::GraphUtils::RemoveEdge(trans_node->GetOutDataAnchor(0), trans_peer_in_anchor);
    ge::GraphUtils::AddEdge(trans_node->GetInDataAnchor(0)->GetPeerOutAnchor(), trans_peer_in_anchor);
    RelinkTransNode(last_node, new_trans, fixpipe_pass.unit_index);
    final_trans = new_trans;
  }
  // Shape trans
  auto cube_output_desc = cube_node->GetOpDesc()->MutableOutputDesc(0);
  ge::GeShape cube_out_shape = cube_output_desc->GetShape();
  ge::Format cube_out_format = cube_output_desc->GetFormat();
  ge::GeShape new_shape = cube_out_shape;
  ge::Format new_format = cube_out_format;
  if (cast_node != nullptr) {
    // modify transdata dtype&shape
    auto cast_input_desc = cast_node->GetOpDesc()->MutableInputDesc(0);
    auto cast_output_desc = cast_node->GetOpDesc()->MutableOutputDesc(0);
    new_format = static_cast<ge::Format>(ge::GetPrimaryFormat(cube_out_format));
    bool modify_shape = false;
    if (ge::AttrUtils::GetBool(cast_node->GetOpDesc(), "_fixpipe_modifyed_shape", modify_shape) && modify_shape) {
      new_shape = cast_output_desc->GetShape();
    } else {
      ShapeAndFormat shape_and_format_info = {cast_output_desc->GetOriginShape(), new_shape,
                                              cast_output_desc->GetOriginFormat(), new_format,
                                              cast_output_desc->GetDataType()};
      Status ret = GetShapeAccordingToFormat(shape_and_format_info);
      if (ret != SUCCESS) {
        REPORT_FE_ERROR("[GraphOpt][CubeTransFixpipePss][RelinkAndChangeShape] calc shape failed, cube node: %s.",
                        cube_node->GetName().c_str());
        return FAILED;
      }
      cast_input_desc->SetShape(cube_out_shape);
      cast_input_desc->SetFormat(new_format);
      cast_output_desc->SetShape(new_shape);
      cast_output_desc->SetFormat(new_format);
      ge::AttrUtils::SetBool(cast_node->GetOpDesc(), "_fixpipe_modifyed_shape", true);
    }
    final_trans->GetOpDesc()->MutableInputDesc(0)->SetShape(new_shape);
    final_trans->GetOpDesc()->MutableInputDesc(0)->SetDataType(cast_output_desc->GetDataType());
    final_trans->GetOpDesc()->MutableOutputDesc(0)->SetDataType(cast_output_desc->GetDataType());
  }
  if (ChangeShape(graph, new_shape, new_format, fixpipe_nodes) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][CubeTransFixpipePss][RelinkAndChangeShape] ChangeShape failed, cube node: %s.",
                    cube_node->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

void CubeTransFixpipeFusionPass::RelinkTransNode(const ge::NodePtr &last_node, const ge::NodePtr &trans_node,
                                                 const uint32_t &pass_index) const {
  auto in_anchors = last_node->GetOutDataAnchor(0)->GetPeerInDataAnchors();
  for (auto in_anchor : in_anchors) {
    ge::NodePtr peer_node = in_anchor->GetOwnerNode();
    if (peer_node == nullptr) {
      continue;
    }
    if (CheckInOtherPass(peer_node, pass_index)) {
      continue;
    }
    ge::GraphUtils::RemoveEdge(last_node->GetOutDataAnchor(0), in_anchor);
    ge::GraphUtils::AddEdge(trans_node->GetOutDataAnchor(0), in_anchor);
  }
  ge::GraphUtils::AddEdge(last_node->GetOutDataAnchor(0), trans_node->GetInDataAnchor(0));
}

Status CubeTransFixpipeFusionPass::ChangeShape(ge::ComputeGraph &graph, const ge::GeShape &new_shape,
                                               const ge::Format &new_format,
                                               const std::vector<ge::NodePtr> &fixpipe_nodes) const {
  for (auto &node : fixpipe_nodes) {
    bool modify_shape = false;
    if (ge::AttrUtils::GetBool(node->GetOpDesc(), "_fixpipe_modifyed_shape", modify_shape) && modify_shape) {
      continue;
    }
    node->GetOpDesc()->MutableInputDesc(0)->SetShape(new_shape);
    node->GetOpDesc()->MutableInputDesc(0)->SetFormat(new_format);
    node->GetOpDesc()->MutableOutputDesc(0)->SetShape(new_shape);
    node->GetOpDesc()->MutableOutputDesc(0)->SetFormat(new_format);
    // Add && Prelu
    if (node->GetAllInDataAnchorsSize() > 1) {
      auto input_desc = node->GetOpDesc()->MutableInputDesc(1);
      if (IsScalarShape(input_desc->GetOriginShape())) {
        continue;
      }
      ge::GeShape origin_shape_after_pad;
      bool insert_squeezeV2 = false;
      // prelu only support scalar, 1-D or 4D input_1
      // add node's inputs must be equal
      if (input_desc->GetOriginShape().GetDimNum() == 1) {
        insert_squeezeV2 = true;
        ExpandDimension(input_desc->GetOriginFormat(), static_cast<ge::Format>(ge::GetPrimaryFormat(new_format)),
                        "", input_desc->GetOriginShape(), origin_shape_after_pad);
      } else {
        origin_shape_after_pad = input_desc->GetOriginShape();
      }

      ge::GeShape tmp_shape;
      ShapeAndFormat shape_and_format_info = {origin_shape_after_pad, tmp_shape,
                                              input_desc->GetOriginFormat(),
                                              new_format,
                                              input_desc->GetDataType()};
      Status ret = GetShapeAccordingToFormat(shape_and_format_info);
      if (ret != SUCCESS) {
        return FAILED;
      }
      input_desc->SetShape(tmp_shape);
      input_desc->SetFormat(new_format);
      InsertTransNode(graph, node, insert_squeezeV2, origin_shape_after_pad);
    }
    ge::AttrUtils::SetBool(node->GetOpDesc(), "_fixpipe_modifyed_shape", true);
  }
  return SUCCESS;
}

void CubeTransFixpipeFusionPass::InsertTransNode(ge::ComputeGraph &graph, const ge::NodePtr &dst_node,
                                                 const bool &insert_squeezeV2,
                                                 const ge::GeShape &shape_after_pad) const {
  ge::OpDescPtr trans_data_desc = nullptr;
  FE_MAKE_SHARED(trans_data_desc =
      std::make_shared<ge::OpDesc>("trans_TransData_fixpipe_" + std::to_string(GetAtomicId()), TRANSDATA), return);
  ge::GeTensorDesc input_desc;
  ge::GeTensorDesc output_desc = *dst_node->GetOpDesc()->MutableInputDesc(1);
  input_desc.SetShape(shape_after_pad);
  input_desc.SetOriginShape(dst_node->GetOpDesc()->MutableInputDesc(1)->GetOriginShape());
  input_desc.SetFormat(dst_node->GetOpDesc()->MutableInputDesc(1)->GetOriginFormat());
  input_desc.SetOriginFormat(dst_node->GetOpDesc()->MutableInputDesc(1)->GetOriginFormat());
  input_desc.SetDataType(dst_node->GetOpDesc()->MutableInputDesc(1)->GetDataType());
  trans_data_desc->AddInputDesc(TRANSDATA_INPUT_NAME, input_desc);
  trans_data_desc->AddOutputDesc(TRANSDATA_OUTPUT_NAME, output_desc);
  std::string src_format = ge::TypeUtils::FormatToSerialString(
      static_cast<ge::Format>(trans_data_desc->MutableInputDesc(0)->GetFormat()));
  std::string dst_format = ge::TypeUtils::FormatToSerialString(
      static_cast<ge::Format>(trans_data_desc->MutableOutputDesc(0)->GetFormat()));
  ge::AttrUtils::SetStr(trans_data_desc, ATTR_NAME_SRC_FORMAT, src_format);
  ge::AttrUtils::SetStr(trans_data_desc, ATTR_NAME_DST_FORMAT, dst_format);
  ge::NodePtr trans_node = graph.AddNode(trans_data_desc);
  auto in_anchor = trans_node->GetInDataAnchor(0);
  auto out_anchor = trans_node->GetOutDataAnchor(0);
  if (insert_squeezeV2) {
    ge::OpDescPtr squeeze_desc = nullptr;
    FE_MAKE_SHARED(squeeze_desc =
        std::make_shared<ge::OpDesc>("trans_UnsqueezeV2_fixpipe_" + std::to_string(GetAtomicId()),
                                     UNSQUEEZE_V2), return);
    auto dst_peer_node = dst_node->GetInDataNodes().at(1);
    auto out_desc = dst_peer_node->GetOpDesc()->MutableOutputDesc(0);
    squeeze_desc->AddInputDesc(UNSQUEEZE_V2_INPUT_NAME, *out_desc);
    squeeze_desc->AddOutputDesc(UNSQUEEZE_V2_OUTPUT_NAME, *out_desc);
    squeeze_desc->MutableOutputDesc(0)->SetShape(shape_after_pad);
    std::vector<int32_t> axis;
    auto dim_vec = shape_after_pad.GetDims();
    for (int32_t i = 0; i < static_cast<int32_t>(dim_vec.size()); i++) {
      if (dim_vec[i] == 1) {
        axis.emplace_back(i);
      }
    }
    ge::AttrUtils::SetListInt(squeeze_desc, AXIS_ATTR_NAME, axis);
    ge::NodePtr squeeze_node = graph.AddNode(squeeze_desc);
    in_anchor = squeeze_node->GetInDataAnchor(0);
    ge::GraphUtils::AddEdge(squeeze_node->GetOutDataAnchor(0), trans_node->GetInDataAnchor(0));
  }
  auto peer_anchor = dst_node->GetInDataAnchor(1)->GetPeerOutAnchor();
  ge::GraphUtils::RemoveEdge(peer_anchor, dst_node->GetInDataAnchor(1));
  ge::GraphUtils::AddEdge(peer_anchor, in_anchor);
  ge::GraphUtils::AddEdge(out_anchor, dst_node->GetInDataAnchor(1));
}

REG_PASS("CubeTransFixpipeFusionPass", SECOND_ROUND_BUILT_IN_GRAPH_PASS,
         CubeTransFixpipeFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

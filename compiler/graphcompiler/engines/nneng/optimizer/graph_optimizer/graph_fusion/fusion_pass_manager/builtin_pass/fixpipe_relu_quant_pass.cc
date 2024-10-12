/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fixpipe_relu_quant_pass.h"
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "common/aicore_util_constants.h"
#include "common/configuration.h"
#include "common/math_util.h"
#include "common/op_info_common.h"
#include "platform/platform_info.h"
#include "fixpipe_common.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/node_optimize/checker/node_optimize_checker_base.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
static const string FIXPIPE_RELU_QUANT_PASS_NAME = "FIXPIPEARELUQUANTFUSIONPASS";
std::vector<FusionPattern *> FixPipeReluQuantPass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("fixpipereluquant");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][pattern][DefPtn] new an object failed."), return patterns);
  pattern->AddOpDesc(kPatternConv, kSupportFixpipeCubeTypeVec)
          .AddOpDesc(kPatternRelu, {"Relu", "PRelu", "LeakyRelu", "Relu6"})
          .AddOpDesc(kPatternQuant, {"AscendQuant"})
          .SetInputs(kPatternRelu, {kPatternConv})
          .SetInputs(kPatternQuant, {kPatternRelu})
          .SetOutput(kPatternQuant);
  patterns.push_back(pattern);
  return patterns;
}

Status FixPipeReluQuantPass::JudgeQuantReluValue(const ge::NodePtr &relu_node, const ge::NodePtr &quant_node) const {
  float quant_scale = 0.0;
  float offset = 0;
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), ATTR_SCALE, quant_scale);
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), ATTR_OFFSET, offset);
  if (quant_scale < 0) {
    return FAILED;
  }
  if (relu_node->GetType() == LEAKY_RELU) {
    float attr_negative_slope_a = 0.0;
    (void)ge::AttrUtils::GetFloat(relu_node->GetOpDesc(), ATTR_NEGATIVE_SLOPE, attr_negative_slope_a);
    if (attr_negative_slope_a < 0) {
      return FAILED;
    }
  }
  if (relu_node->GetType() == kPRelu) {
    if (!FixpipeComm::CheckConstValueData(relu_node)) {
      return FAILED;
    }
  }
  if (relu_node->GetType() == RELU6) {
    if (quant_scale * kRelu6Value + offset < 0) {
      return FAILED;
    }
  }
  return SUCCESS;
}

ge::OutDataAnchorPtr FixPipeReluQuantPass::FindQuantOutAnchor(const ge::NodePtr &quant_node,
    const std::unordered_map<ge::NodePtr, ge::OutDataAnchorPtr> &anchor_map) const {
  float ori_scale = 1;
  float scale = 1;
  float ori_offset = 0;
  float offset = 0;
  bool ori_sqrt_mode = false;
  bool sqrt_mode = false;
  ge::DataType ori_data_type = quant_node->GetOpDesc()->GetOutputDesc(0).GetDataType();
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), "scale", ori_scale);
  (void)ge::AttrUtils::GetFloat(quant_node->GetOpDesc(), "offset", ori_offset);
  (void)ge::AttrUtils::GetBool(quant_node->GetOpDesc(), "sqrt_mode", ori_sqrt_mode);
  for (auto &item : anchor_map) {
    ge::DataType data_type = item.first->GetOpDesc()->GetOutputDesc(0).GetDataType();
    (void)ge::AttrUtils::GetFloat(item.first->GetOpDesc(), "scale", scale);
    (void)ge::AttrUtils::GetFloat(item.first->GetOpDesc(), "offset", offset);
    (void)ge::AttrUtils::GetBool(item.first->GetOpDesc(), "sqrt_mode", sqrt_mode);
    if (FloatEqual(ori_scale, scale) &&
        FloatEqual(ori_offset, offset) &&
        (ori_sqrt_mode == sqrt_mode) &&
        (ori_data_type ==  data_type)) {
      return item.second;
    }
  }
  return nullptr;
}

Status FixPipeReluQuantPass::RelinkEdge(const ge::NodePtr &cube_node, const ge::NodePtr &relu_node,
                                        const ge::NodePtr &quant_node, const ge::NodePtr &new_relu_node,
                                        std::unordered_map<ge::NodePtr, ge::OutDataAnchorPtr> &anchor_map) const {
  if (ge::GraphUtils::RemoveEdge(relu_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0)) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphFusion][FixpipeFusion][RelinkEdge] RemoveEdge between [%s] and [%s] failed.",
                    relu_node->GetName().c_str(), quant_node->GetName().c_str());
    return FAILED;
  }
  if (ge::GraphUtils::AddEdge(cube_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0)) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphFusion][FixpipeFusion][RelinkEdge] AddEdge between [%s] and [%s] failed.",
                    cube_node->GetName().c_str(), quant_node->GetName().c_str());
    return FAILED;
  }
  for (auto &peer_in_anchor : quant_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
    (void)ge::GraphUtils::RemoveEdge(quant_node->GetOutDataAnchor(0), peer_in_anchor);
    (void)ge::GraphUtils::AddEdge(new_relu_node->GetOutDataAnchor(0), peer_in_anchor);
  }
  if (ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0),
                              new_relu_node->GetInDataAnchor(0)) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphFusion][FixpipeFusion][RelinkEdge] AddEdge between [%s] and [%s] failed.",
                    quant_node->GetName().c_str(), new_relu_node->GetName().c_str());
    return FAILED;
  }
  anchor_map.insert(std::make_pair(quant_node, new_relu_node->GetOutDataAnchor(0)));
  if (relu_node->GetType() == kPRelu) {
    if (relu_node->GetAllInDataAnchorsSize() < 2 || new_relu_node->GetAllInDataAnchorsSize() < 2) {
      REPORT_FE_ERROR("[GraphFusion][FixpipeFusion][RelinkEdge] PRelu node[%s] input size is less than 2.",
                      relu_node->GetName().c_str());
      return FAILED;
    }
    (void)ge::GraphUtils::AddEdge(relu_node->GetInDataAnchor(1)->GetPeerOutAnchor(), new_relu_node->GetInDataAnchor(1));
  }
  return SUCCESS;
}

ge::NodePtr FixPipeReluQuantPass::CreateReluNode(ge::ComputeGraph &graph,
                                                 const ge::NodePtr &relu_node,
                                                 const ge::NodePtr &quant_node,
                                                 std::vector<ge::NodePtr> &new_nodes) const {
    bool need_judge = true;
    ge::OpDescPtr relu_op = ge::AttrUtils::CopyOpDesc(relu_node->GetOpDesc());
    if (relu_op == nullptr) {
      return nullptr;
    }
    std::string relu_name = relu_op->GetName() + "_fixpipe_" + std::to_string(GetAtomicId());
    if (relu_name.size() > kMaxOpNmaLen) {
      relu_name = relu_op->GetType() + "_fixpipe_" + std::to_string(GetAtomicId());
    }
    relu_op->SetName(relu_name);
    (void)ge::AttrUtils::SetBool(relu_op, kAttrNeedJudgeDtype, need_judge);
    auto quant_out_desc = quant_node->GetOpDesc()->MutableOutputDesc(0);
    auto relu_input_desc = relu_op->MutableInputDesc(0);
    auto relu_output_desc = relu_op->MutableOutputDesc(0);
    if (quant_out_desc == nullptr || relu_input_desc == nullptr || relu_output_desc == nullptr) {
      return nullptr;
    }
    relu_input_desc->SetDataType(quant_out_desc->GetDataType());
    relu_input_desc->SetOriginDataType(quant_out_desc->GetOriginDataType());
    relu_input_desc->SetShape(quant_out_desc->GetShape());
    relu_input_desc->SetOriginShape(quant_out_desc->GetOriginShape());
    relu_output_desc->SetDataType(quant_out_desc->GetDataType());
    relu_output_desc->SetOriginDataType(quant_out_desc->GetOriginDataType());
    relu_output_desc->SetShape(quant_out_desc->GetShape());
    relu_output_desc->SetOriginShape(quant_out_desc->GetOriginShape());
    ge::NodePtr new_relu_node = graph.AddNode(relu_op);
    new_nodes.push_back(new_relu_node);
    return new_relu_node;
}

Status FixPipeReluQuantPass::DeleteQuantNode(ge::ComputeGraph &graph,
                                             const ge::NodePtr &node,
                                             ge::OutDataAnchorPtr &quant_out_anchor) const {
  auto out_anchor = node->GetOutDataAnchor(0);
  auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
  for (auto &peer_in_anchor : peer_in_anchors) {
    ge::GraphUtils::RemoveEdge(out_anchor, peer_in_anchor);
    ge::GraphUtils::AddEdge(quant_out_anchor, peer_in_anchor);
  }
  if (graph.RemoveNode(node) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphFusion][FixpipeFusion][RemoveNode] Remove node[%s] failed.", node->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status FixPipeReluQuantPass::FusionImpl(ge::ComputeGraph &graph,
                                        const ge::NodePtr &cube_node,
                                        const ge::NodePtr &relu_node,
                                        std::vector<ge::NodePtr> &new_nodes) const {
  std::unordered_map<ge::NodePtr, ge::OutDataAnchorPtr> anchor_map;
  auto relu_out = relu_node->GetOutDataNodes();
  for (const auto &node : relu_out) {
    if (node == nullptr || node->GetType() != ASCEND_QUANT ||
        JudgeQuantReluValue(relu_node, node) != SUCCESS) {
      continue;
    }
    auto quant_out_anchor = FindQuantOutAnchor(node, anchor_map);
    if (quant_out_anchor != nullptr) {
      if (DeleteQuantNode(graph, node, quant_out_anchor) != SUCCESS) {
        return FAILED;
      }
    } else {
      // Create Quant op and relu op, add edge
      auto new_relu_node = CreateReluNode(graph, relu_node, node, new_nodes);
      if (new_relu_node == nullptr ||
          RelinkEdge(cube_node, relu_node, node, new_relu_node, anchor_map) != SUCCESS) {
        return FAILED;
      }
      if (relu_node->GetOutDataNodes().empty()) {
        (void)graph.RemoveNode(relu_node);
      }
    }
  }
  return SUCCESS;
}

Status FixPipeReluQuantPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping, std::vector<ge::NodePtr> &new_nodes) {
  if (!ReadConfig()) {
    return NOT_CHANGED;
  }
  ge::NodePtr cube_node = GetNodeFromMapping(kPatternConv, mapping);
  ge::NodePtr relu_node = GetNodeFromMapping(kPatternRelu, mapping);
  FE_CHECK_NOTNULL(cube_node);
  FE_CHECK_NOTNULL(relu_node);
  if (cube_node->GetOutDataNodesSize() > 1 && relu_node->GetOutDataNodesSize() > 1) {
    return NOT_CHANGED;
  }
  if (config_relus_.count(relu_node->GetType()) ==0) {
    return NOT_CHANGED;
  }
  if ((cube_node->GetOutDataNodesSize() > 1 || relu_node->GetOutDataNodesSize() > 1) &&
      !FixpipeComm::CheckFixpipeAbilityAttr(cube_node->GetOpDesc(), FixpipeAbilityType::SupportMultipleOutput)) {
    FE_LOGD("Node[%s, %s] does not support fixpipe multiple output.", cube_node->GetNamePtr(), cube_node->GetTypePtr());
    return NOT_CHANGED;
  }
  std::shared_ptr<fe::FusionCycleDetector> cycle_detector = nullptr;
  FE_MAKE_SHARED(cycle_detector = std::make_shared<FusionCycleDetector>(), return FAILED);
  cycle_detector->Initialize(graph);
  if (FixpipeComm::CheckEltwiseCycleExist(cube_node, cycle_detector) ||
      FixpipeComm::CheckEltwiseCycleExist(relu_node, cycle_detector)) {
    return NOT_CHANGED;
  }
  return FusionImpl(graph, cube_node, relu_node, new_nodes);
}

REG_PASS(FIXPIPE_RELU_QUANT_PASS_NAME, SECOND_ROUND_BUILT_IN_GRAPH_PASS,
         FixPipeReluQuantPass, FE_PASS);
}  // namespace fe

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph_optimizer/ub_fusion/tbe_pass/tbe_fixpipe_fusion_pass.h"
#include <algorithm>
#include <unordered_set>
#include "common/fe_log.h"
#include "common/platform_utils.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {
namespace {
const std::string kPatternCube = "cube";
const std::string kPatternFixpipe = "fixpipe";
const std::string kFixPipe = "FixPipe";
const std::string kFusionOpBuildOptions = "fusion_op_build_options";
const std::string kFixPipeOpt = "{\"fixpipe_fusion\":true}";
const std::unordered_set<std::string> kConvBackPropInputs = {"Conv2DBackpropInput", "Conv2DBackpropInputD",
                                                             "Conv2DTransposeD", "Conv2DTranspose", "Deconvolution"};

}

vector<BufferFusionPattern *> TbeFixPipeFusionPass::DefinePatterns() {
  vector<BufferFusionPattern *> patterns;
  string pass_name = "TbeFixPipeFusionPass";
  BufferFusionPattern *pattern = new (std::nothrow) BufferFusionPattern(pass_name);
  FE_CHECK((pattern == nullptr), REPORT_FE_ERROR("[SubGraphOpt][FixPipeRules][DefPtn] New an object failed."),
           return patterns);
  FE_LOGD("Start to define %s pass pattern.", pass_name.c_str());
  // define pattern rules
  pattern
      ->AddOpDesc(kPatternCube, {OP_PATTERN_CONV, OP_PATTERN_GEMM, OP_PATTERN_CONV_BACKPROP_INPUT, OP_PATTERN_MATMUL,
                                 OP_PATTERN_BATCH_MATMUL, OP_PATTERN_CONV_BACKPROP_FILTER, OP_PATTERN_CONV3D},
                  TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_GROUPID_INVALID, IGNORE_SHAPE_TYPE)
      .AddOpDesc(kPatternFixpipe, {OP_PATTERN_FIXPIPE}, TBE_PATTERN_NUM_DEFAULT, TBE_PATTERN_NUM_DEFAULT,
                 TBE_PATTERN_GROUPID_INVALID, IGNORE_SHAPE_TYPE)
      .SetHead({kPatternCube})
      .SetOutputs(kPatternCube, {kPatternFixpipe}, TBE_OUTPUT_BRANCH_SINGLE, true, true, -1)
      .SetOutputs(kPatternFixpipe, {}, TBE_OUTPUT_BRANCH_SINGLE, true);
  patterns.push_back(pattern);
  FE_LOGD("End to define %s pass pattern.", pass_name.c_str());
  return patterns;
}

void TbeFixPipeFusionPass::CheckFixPipeNode(const ge::NodePtr &cube_node, vector<ge::NodePtr> &fusion_nodes) const {
  FE_LOGD("Begin to CheckFixPipeNode");
  for (const auto &out_anchor : cube_node->GetAllOutDataAnchors()) {
    if (out_anchor == nullptr) {
      FE_LOGD("out_anchor null");
      continue;
    }
    auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
    for (const auto &peer_in_anchor : peer_in_anchors) {
      if (peer_in_anchor == nullptr || peer_in_anchor->GetOwnerNode() == nullptr) {
        FE_LOGD("peer_in_anchor null");
        continue;
      }
      auto peer_node = peer_in_anchor->GetOwnerNode();
      auto peer_anchor_index = peer_in_anchor->GetIdx();
      FE_LOGD("Peer node[%s, %s], anchor idx[%u]", peer_node->GetNamePtr(), peer_node->GetTypePtr(), peer_anchor_index);
      if (peer_node->GetType() != kFixPipe) {
        continue;
      }
      const auto iter = std::find(fusion_nodes.cbegin(), fusion_nodes.cend(), peer_node);
      if (iter == fusion_nodes.cend() && peer_anchor_index == 0) {
        FE_LOGD("another fixpipe with inputanchor0 need add to fusionnodes");
        fusion_nodes.emplace_back(peer_node);
      }
      if (iter != fusion_nodes.cend() && peer_anchor_index != 0) {
        FE_LOGD("fixpipe with inputanchor1 need delete from fusionnodes");
        fusion_nodes.erase(iter);
      }
    }
  }
  bool check_fixpipe = false;
  for (const auto &node : fusion_nodes) {
    if (node == nullptr) {
      continue;
    }
    FE_LOGD("fusionnode name = %s type = %s", node->GetName().c_str(), node->GetType().c_str());
    if (node->GetType() == kFixPipe) {
      FE_LOGD("find valid fixpipe node after check");
      check_fixpipe = true;
      break;
    }
  }
  if (!check_fixpipe) {
    fusion_nodes.clear();
    FE_LOGD("after check there is no valid fixpipenodes so clear fusionnodes, this pass will do nothing");
  }
}

void TbeFixPipeFusionPass::ChangeFusionOpType(vector<ge::NodePtr> &fusion_nodes, const ge::NodePtr &cube_node) const {
  FE_LOGD("Change fusion type to cube_node_type:%s", cube_node->GetType().c_str());
  for (const auto &node : fusion_nodes) {
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), UB_FUSION_OP_TYPE, cube_node->GetType());
  }
  return;
}
/*
 * @brief: parse nodes matched in mapping and call DoFusion
 * @param [in] graph: original graph
 * @param [out] mapping: nodes matched by pattern
 * @return bool: fusion status ok or not.
 */
Status TbeFixPipeFusionPass::GetFusionNodes(const BufferFusionMapping &mapping, vector<ge::NodePtr> &fusion_nodes) {
  FE_LOGD("Begin to do TbeFixPipeFusionPass!");
  if (!PlatformUtils::Instance().IsSupportFixpipe()) {
    fusion_nodes.clear();
    return SUCCESS;
  }
  vector<ge::NodePtr> cube_nodes = GetMatchedNodesByDescName(kPatternCube, mapping);
  vector<ge::NodePtr> fixpipe_nodes = GetMatchedNodesByDescName(kPatternFixpipe, mapping);
  fusion_nodes = GetMatchedNodes(mapping);
  FE_LOGD("cube name = %s type = %s fixpipe_node = %s type = %s",
          cube_nodes[0]->GetName().c_str(), cube_nodes[0]->GetType().c_str(),
          fixpipe_nodes[0]->GetName().c_str(), fixpipe_nodes[0]->GetType().c_str());
  for (const auto &node : fusion_nodes) {
    FE_LOGD("before modify fusion node name = %s type = %s", node->GetName().c_str(), node->GetType().c_str());
  }
  // check fixpipe node should be final action
  CheckFixPipeNode(cube_nodes[0], fusion_nodes);
  if (fusion_nodes.empty()) {
    FE_LOGD("fusion_node clear return");
    return SUCCESS;
  }
  ChangeFusionOpType(fusion_nodes, cube_nodes[0]);
  bool has_conv2d_backprop_input = false;
  for (const auto &node : cube_nodes) {
    if (kConvBackPropInputs.count(node->GetType()) != 0) {
      has_conv2d_backprop_input = true;
      break;
    }
  }
  if (!has_conv2d_backprop_input) {
    return SUCCESS;
  }
  FE_LOGD("Set the fixpipe_fusion attr");
  for (const auto &node : fusion_nodes) {
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kFusionOpBuildOptions, kFixPipeOpt);
    FE_LOGD("Set the fixpipe_fusion attr to Conv2dBackPropInputs UB fusion node %s", node->GetName().c_str());
  }
  return SUCCESS;
}

REG_BUFFER_FUSION_PASS("TbeFixPipeFusionPass", BUILT_IN_AI_CORE_BUFFER_FUSION_PASS,
                       TbeFixPipeFusionPass, FE_PASS | FORBIDDEN_CLOSE);
}  // namespace fe

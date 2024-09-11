/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "fixpipe_ability_process_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "platform/platform_info.h"
#include "common/platform_utils.h"
namespace fe {
std::vector<FusionPattern *> FixPipeAbilityProcessPass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("FixPipeAbilityProcessPass");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][FixAbtPrcs][DefPtn] Fail to new an object."),
           return patterns);
  pattern->AddOpDesc(kPatternConv, kSupportFixpipeCubeTypeVec).SetOutput(kPatternConv);
  patterns.push_back(pattern);
  return patterns;
}

bool FixPipeAbilityProcessPass::CheckMatmulNode(const ge::NodePtr &cube_node) {
  if (kMatMulSet.count(cube_node->GetType()) == 0) {
    return true;
  }
  auto output_desc = cube_node->GetOpDesc()->MutableOutputDesc(0);
  if (output_desc == nullptr) {
    return false;
  }
  // matmul itself used fixpipe,dont need to do fixpipe if output has one of 'NHWC','NCHW','HWCN','NCDHW','ND'
  if (kMatmulNotSupportFixpipeFormatSet.count(output_desc->GetFormat()) != 0) {
    return false;
  }
  const ge::GeShape &out_shape = output_desc->GetShape();
  // matmul fp32&c0=16 not support fixpipe fusion
  bool not_support_fixpipe = output_desc->GetDataType() == ge::DT_FLOAT &&
                             ge::GetPrimaryFormat(output_desc->GetFormat()) == ge::FORMAT_FRACTAL_NZ &&
                             out_shape.GetDimNum() > 0 &&
                             out_shape.GetDims().back() == SHAPE_NUMBER_16;
  if (not_support_fixpipe) {
    return false;
  }
  auto input_desc0 = cube_node->GetOpDesc()->MutableInputDesc(0);
  auto input_desc1 = cube_node->GetOpDesc()->MutableInputDesc(1);
  if (input_desc0 == nullptr || input_desc1 == nullptr) {
    return false;
  }
  // matmul int32 in int32 out not support fixpipe fusion
  not_support_fixpipe = input_desc0->GetDataType() == ge::DT_INT32 &&
                        input_desc1->GetDataType() == ge::DT_INT32 &&
                        output_desc->GetDataType() == ge::DT_INT32;
  if (not_support_fixpipe) {
    return false;
  }
  not_support_fixpipe = (ge::GetPrimaryFormat(input_desc0->GetFormat()) == ge::FORMAT_ND) ||
                        (ge::GetPrimaryFormat(input_desc1->GetFormat()) == ge::FORMAT_ND);
  if (not_support_fixpipe) {
    return false;
  }
  return true;
}

bool FixPipeAbilityProcessPass::CheckConv3DNode(const ge::NodePtr &cube_node) {
  if (cube_node->GetType() != kConv3D) {
    return true;
  }
  auto input_desc = cube_node->GetOpDesc()->MutableInputDesc(0);
  if (input_desc == nullptr) {
    return false;
  }

  if (input_desc->GetDataType() == ge::DT_FLOAT) {
    return false;
  }
  return true;
}

Status FixPipeAbilityProcessPass::CheckCubeNode(ge::NodePtr &cube_node) {
  FE_CHECK(cube_node == nullptr, REPORT_FE_ERROR("[GraphOpt][FixpipeAbltPrcsPss][Fusion] Cube node is nullptr."),
           return FAILED);
  if (UnknownShapeUtils::IsUnknownShapeOp(*cube_node->GetOpDesc())) {
    return NOT_CHANGED;
  }
  if (!CheckMatmulNode(cube_node)) {
    return NOT_CHANGED;
  }
  if (!CheckConv3DNode(cube_node)) {
    return NOT_CHANGED;
  }
  return SUCCESS;
}

Status FixPipeAbilityProcessPass::SetConvFixpipeAbilityAttr(ge::NodePtr &cube_node) {
  if (kAtomicWriteCubeSet.count(cube_node->GetType()) != 0) {
    FixpipeComm::SetFixpipeAbilityAttr(cube_node->GetOpDesc(), FixpipeAbilityType::UseGmAtomicAdd);
  }
  if (!PlatformUtils::Instance().IsFixpipeSupportMultiOutput()) {
    FixpipeComm::UnSetFixpipeAbilityAttr(cube_node->GetOpDesc(), FixpipeAbilityType::SupportMultipleOutput);
    return SUCCESS;
  }
  if (kSupportMultipleOutputCubeSet.count(cube_node->GetType()) != 0) {
    FixpipeComm::SetFixpipeAbilityAttr(cube_node->GetOpDesc(), FixpipeAbilityType::SupportMultipleOutput);
    ge::NodePtr merge_node = FixpipeComm::GetMergeNodeByCube(cube_node);
    if (merge_node != nullptr) {
      ge::OpDescPtr merge_desc = merge_node->GetOpDesc();
      FE_CHECK_NOTNULL(merge_desc);
      FixpipeComm::SetFixpipeAbilityAttr(merge_desc, FixpipeAbilityType::SupportMultipleOutput);
    }
  }
  return SUCCESS;
}

Status FixPipeAbilityProcessPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                         std::vector<ge::NodePtr> &new_nodes) {
  (void)graph;
  (void)new_nodes;
  ge::NodePtr cube_node = GetNodeFromMapping(kPatternConv, mapping);
  FE_CHECK_NOTNULL(cube_node);
  ge::OpDescPtr cube_desc = cube_node->GetOpDesc();
  FE_CHECK_NOTNULL(cube_desc);
  if (CheckCubeNode(cube_node) != SUCCESS) {
    FixpipeComm::SetFixpipeAbilityAttr(cube_desc, FixpipeAbilityType::NodeCantAccess);
    return SUCCESS;
  }
  SetConvFixpipeAbilityAttr(cube_node);
  return SUCCESS;
}

REG_PASS("FixPipeAbilityProcessPass", SECOND_ROUND_BUILT_IN_GRAPH_PASS,
         FixPipeAbilityProcessPass, NEED_SORT | SINGLE_SCENE_OPEN | FE_PASS | FORBIDDEN_CLOSE);
}  // namespace fe

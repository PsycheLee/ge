/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "conv3d_quant_process_fusion_pass.h"
#include "bias_optimize_quant_rollback_base.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"

namespace fe {
const std::string kConv3D = "Conv3D";
/*
 *  fusion pattern
 *           input
 *               \
 *             AscendQuant
 *                \
 *                 v
 *     weights--->Conv3D--->AscendDequant--->output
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
 *     weights--->Conv3D--->AscendDequant--->output
 *                 /           ^
 *                /           /
 *               /           /
 *             bias       deq_scale
 */
vector<FusionPattern *> Conv3DQuantProcessFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;
  FE_LOGD("Start to define Conv3D quant process fusion pattern.");
  FusionPattern *pattern = new (std::nothrow) FusionPattern("Conv3DQuantProcessFusion");
  FE_CHECK(pattern == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern->AddOpDesc(PATTERN_QUANT, {QUANT}, true)
      .AddOpDesc(PATTERN_CUBE, {kConv3D})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_QUANT})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern);

  FusionPattern *pattern1 = new (std::nothrow) FusionPattern("Conv3DQuantProcessFusion1");
  FE_CHECK(pattern1 == nullptr, FE_LOGW("new FusionPattern object failed!"), return patterns);
  pattern1->AddOpDesc(PATTERN_QUANT, {QUANT})
      .AddOpDesc(PATTERN_PAD, {PAD})
      .AddOpDesc(PATTERN_CUBE, {kConv3D})
      .AddOpDesc(PATTERN_DEQUANT, {DEQUANT})
      .SetInputs(PATTERN_PAD, {PATTERN_QUANT})
      .SetInputs(PATTERN_CUBE, {PATTERN_PAD})
      .SetInputs(PATTERN_DEQUANT, {PATTERN_CUBE})
      .SetOutput(PATTERN_DEQUANT);
  patterns.push_back(pattern1);

  return patterns;
}

Status Conv3DQuantProcessFusionPass::GetCoValue(ge::NodePtr &cube_node, int64_t &co) {
  ge::Format filter_format = static_cast<ge::Format>(ge::GetPrimaryFormat(
      cube_node->GetOpDesc()->GetInputDesc(1).GetFormat()));
  auto filter_shape = cube_node->GetOpDesc()->MutableInputDesc(1)->MutableShape();
  std::vector<int64_t> filter_dims = filter_shape.GetDims();
  if (filter_format != ge::FORMAT_ND) {
    int64_t index_co = GetAxisIndexByFormat(filter_format, "N");
    if (index_co < 0) {
      REPORT_FE_ERROR("[GraphOpt][Conv3DQntPcsFus][GetCoVal] Node[%s] index_co is negative, Check filter_format.",
                      cube_node->GetName().c_str());
      return FAILED;
    }
    if (index_co >= static_cast<int64_t>(filter_dims.size())) {
      REPORT_FE_ERROR("[GraphOpt][Conv3DQntPcsFus][GetCoVal] Node[%s] index_co is larger than the size of filter dims.",
                      cube_node->GetName().c_str());
      return FAILED;
    }
    co = filter_dims[index_co];
  }
  return SUCCESS;
}

/*
 * Conv3D may have Pad node before
 * so we need to refresh Pad node dtype
 */
Status Conv3DQuantProcessFusionPass::SetPadNodeDataType(const ge::NodePtr &pad_node) const {
  ge::OpDescPtr pad_op_desc = pad_node->GetOpDesc();
  ge::GeTensorDescPtr pad_input_desc = pad_op_desc->MutableInputDesc(0);
  FE_CHECK(pad_input_desc == nullptr, FE_LOGW("pad input is nullptr"), return FAILED);
  pad_input_desc->SetDataType(ge::DT_FLOAT16);
  pad_input_desc->SetOriginDataType(ge::DT_FLOAT16);
  if (pad_op_desc->UpdateInputDesc(0, *pad_input_desc) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv3DQntPcsFus][SetPadNdDtype] Fail to update input desc of Node[%s].",
                    pad_op_desc->GetName().c_str());
    return FAILED;
  }
  ge::GeTensorDescPtr pad_output_desc = pad_op_desc->MutableOutputDesc(0);
  FE_CHECK(pad_output_desc == nullptr, FE_LOGW("pad output is nullptr"), return FAILED);
  pad_output_desc->SetDataType(ge::DT_FLOAT16);
  pad_output_desc->SetOriginDataType(ge::DT_FLOAT16);
  if (pad_op_desc->UpdateOutputDesc(0, *pad_output_desc) != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv3DQntPcsFus][SetPadNdDtype] Fail to update output desc of Node[%s].",
                    pad_op_desc->GetName().c_str());
    return FAILED;
  }
  FE_LOGD("Data type of Pad[%s] has been updated to float during quant rollback", pad_op_desc->GetName().c_str());
  return SUCCESS;
}

Status Conv3DQuantProcessFusionPass::SetDataTypeOfNodes(const ge::NodePtr &cube_node) {
  ge::DataType data_type = ge::DT_FLOAT;
  ge::DataType target_data_type = ge::DT_FLOAT16;

  if (SetCubeNodeDataType(cube_node, data_type, target_data_type) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][Conv3DQntPcsFus][SetDtype] Set cube node[%s] data type failed.",
                    cube_node->GetName().c_str());
    return FAILED;
  }
  FE_LOGD("Set cube node[%s] data type successfully.", cube_node->GetName().c_str());

  ge::NodePtr cube_input_node = cube_node->GetInAllNodes().at(0);
  if (cube_input_node->GetType() == PAD) {
    if (SetPadNodeDataType(cube_input_node) != SUCCESS) {
      REPORT_FE_ERROR("[GraphOpt][Conv3DQntPcsFus][SetDtype] Set node[%s] data type failed.",
                      cube_input_node->GetName().c_str());
      return FAILED;
    }
    FE_LOGD("Set pad node[%s] data type successfully.", cube_input_node->GetName().c_str());
  }
  return SUCCESS;
}

ge::NodePtr Conv3DQuantProcessFusionPass::GetCubeNodeInputNode(const ge::NodePtr &cube_node) const {
  ge::NodePtr node_after_quant = cube_node;
  ge::NodePtr cube_input_node = cube_node->GetInAllNodes().at(0);
  if (cube_input_node->GetType() == PAD) {
    node_after_quant = cube_input_node;
  }
  return node_after_quant;
}
REG_PASS("Conv3DQuantProcessFusionPass", BUILT_IN_QUANT_OPTIMIZATION_GRAPH_PASS,
         Conv3DQuantProcessFusionPass, SINGLE_SCENE_OPEN | FE_PASS);
}  // namespace fe

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <string>
#include <vector>
#include "common/fe_inner_attr_define.h"
#include "common/fe_utils.h"
#include "common/util/op_info_util.h"
#include "common/math_util.h"
#include "common/fe_context_utils.h"
#include "common/fe_type_utils.h"
#include "common/op_info_common.h"
#include "register/graph_optimizer/fusion_common/fusion_turbo.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "ops_store/ops_kernel_manager.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/requant_fusion_pass/split_quant_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/quant_host_cpu_op_common.h"

namespace fe {
namespace {
constexpr char const *kPatternDequant = "dequant";
constexpr char const *kPatternSplit = "split";
constexpr char const *kPatternRelu = "relu";
} // namespace

/* pattern1
 *      dequant                   dequant
 *         |                         |
 *       split       -------->     quant
 *      /  |  \                      |
 *     /   |   \                   split
 * quant quant quant
 *
 * pattern2
 *      dequant                   dequant
 *         |                         |
 *       relu                      relu
 *         |                         |
 *       split       -------->     quant
 *      /  |  \                      |
 *     /   |   \                   split
 * quant quant quant
 */
vector<FusionPattern *> SplitQuantFusionPass::DefinePatterns() {
  vector<FusionPattern *> patterns;

  FusionPattern *pattern1 = new (std::nothrow) FusionPattern("SplitQuantFusionPass");
  FE_CHECK(pattern1 == nullptr, REPORT_FE_ERROR("[GraphOpt][SplitQuatFus][DfnPtn] Fail to new an object."),
           return patterns);
  pattern1->AddOpDesc(kPatternDequant, {ASCEND_DEQUANT})
          .AddOpDesc(kPatternSplit, {SPLIT, SPLITV})
          .SetInputs(kPatternSplit, {kPatternDequant})
          .SetOutput(kPatternSplit);
  patterns.push_back(pattern1);

  FusionPattern *pattern2 = new (std::nothrow) FusionPattern("ReluSplitQuantFusionPass");
  FE_CHECK(pattern2 == nullptr, REPORT_FE_ERROR("[GraphOpt][ReluSplitQuatFus][DfnPtn] Fail to new an object."),
           return patterns);
  pattern2->AddOpDesc(kPatternDequant, {ASCEND_DEQUANT})
          .AddOpDesc(kPatternRelu, {RELU})
          .AddOpDesc(kPatternSplit, {SPLIT, SPLITV})
          .SetInputs(kPatternRelu, {kPatternDequant})
          .SetInputs(kPatternSplit, {kPatternRelu})
          .SetOutput(kPatternSplit);
  patterns.push_back(pattern2);
  return patterns;
}

Status SplitQuantFusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) {
  ge::NodePtr split_node = GetNodeFromMapping(kPatternSplit, mapping);
  FE_CHECK_NOTNULL(split_node);
  ge::NodePtr dequant_node = GetNodeFromMapping(kPatternDequant, mapping);
  FE_CHECK_NOTNULL(dequant_node);
  if (!CheckSplit(split_node)) {
    FE_LOGD("[GraphOpt][SplitQuatFus][Fusion] Check split node failed, not fusion.");
    return NOT_CHANGED;
  }

  if (!CheckDequant(dequant_node)) {
    FE_LOGD("[GraphOpt][SplitQuatFus][Fusion] Check dequant node failed, not fusion.");
    return NOT_CHANGED;
  }

  vector<float> quant_scale_vec;
  vector<float> quant_offset_vec;
  auto quant_nodes = split_node->GetOutAllNodes();
  if (quant_nodes.empty()) {
    FE_LOGD("[GraphOpt][SplitQuatFus][Fusion] Split outnodes is empty, not fusion.");
    return NOT_CHANGED;
  }
  ge::DataType dtype_ref = quant_nodes.at(0)->GetOpDesc()->GetOutputDesc(0).GetDataType();
  for (auto &quant_node : quant_nodes) {
    Status ret = IsAllQuantNode(quant_node, dtype_ref, quant_scale_vec, quant_offset_vec);
    if (ret != SUCCESS) {
      return ret;
    }
  }

  ge::NodePtr relu_node = GetNodeFromMapping(kPatternRelu, mapping);
  ge::NodePtr split_in_node = (relu_node == nullptr) ? dequant_node : relu_node;

    // delete old quant nodes and insert new quant node
  if (InsertNewQuantNode(graph, quant_nodes.at(0), split_in_node, split_node, fusion_nodes) != SUCCESS) {
    REPORT_FE_ERROR("[GraphOpt][SplitQuatFus][Fusion] failed to insert new quant node.");
    return FAILED;
  };

  if (fusion_nodes.empty()) {
    REPORT_FE_ERROR("[GraphOpt][SplitQuatFus][Fusion] fusion ndoes is empty.");
    return FAILED;
  }
  ge::NodePtr &new_quant_node = fusion_nodes.at(0);
  if (!(ge::AttrUtils::SetListFloat(new_quant_node->GetOpDesc(), QUANT_SCALE_VEC, quant_scale_vec) &&
        ge::AttrUtils::SetFloat(new_quant_node->GetOpDesc(), ATTR_SCALE, quant_scale_vec[0]))) {
    REPORT_FE_ERROR("set scale_vec attr for quant node[%s] failed!", new_quant_node->GetName().c_str());
    return FAILED;
  }

  if (!(ge::AttrUtils::SetListFloat(new_quant_node->GetOpDesc(), QUANT_OFFSET_VEC, quant_offset_vec) &&
        ge::AttrUtils::SetFloat(new_quant_node->GetOpDesc(), ATTR_OFFSET, quant_offset_vec[0]))) {
    REPORT_FE_ERROR("set offset_vec attr for quant node[%s] failed!", new_quant_node->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

bool SplitQuantFusionPass::CheckSplit(const ge::NodePtr &split_node) const {
  auto op_desc = split_node->GetOpDesc();
  int32_t split_dim_index = -1;
  ge::GeTensorDesc input_tensor = op_desc->GetInputDesc(GetInputIdx(split_node));
  ge::GeTensorDesc output_tensor = op_desc->GetOutputDesc(0);
  size_t in_shape_size = input_tensor.GetShape().GetDimNum();
  size_t out_shape_size = output_tensor.GetShape().GetDimNum();
  if (in_shape_size != out_shape_size) {
    FE_LOGD("[GraphOpt][SplitQuatFus][CheckSplit] Split node has different input and output shape sizes");
    return false;
  }
  for (size_t index = 0; index < in_shape_size; ++index) {
    if (input_tensor.GetShape().GetDim(index) != output_tensor.GetShape().GetDim(index)) {
      split_dim_index = static_cast<int32_t>(index);
      break;
    }
  }

  auto input_format = static_cast<ge::Format>(ge::GetPrimaryFormat(input_tensor.GetFormat()));
  int32_t inputCIdx = GetAxisIndexByFormat(input_format, "C");
  if (split_dim_index == inputCIdx) {
    return true;
  } else {
    FE_LOGD("[GraphOpt][SplitQuatFus][CheckSplit] do not split by dim C");
    return false;
  }
}

bool SplitQuantFusionPass::CheckDequant(const ge::NodePtr &dequant_node) const {
  bool not_requant = false;
  (void)ge::AttrUtils::GetBool(dequant_node->GetOpDesc(), ATTR_DEQUANT_NO_REQUANT, not_requant);
  if (not_requant) {
    FE_LOGD("[GraphOpt][SplitQuatFus][CheckDequant] Dequant's no requant attr is true, not fusion.");
    return false;
  }

  vector<ge::GeTensorPtr> weights = ge::OpDescUtils::MutableWeights(dequant_node);
  if (weights.size() < 1) {
    FE_LOGD("[GraphOpt][SplitQuatFus][CheckDequant] Get dequant weights failed, not fusion.");
    return false;
  }
  return true;
}

Status SplitQuantFusionPass::IsAllQuantNode(const ge::NodePtr &next_quant_node, const ge::DataType &dtype_ref,
                                            vector<float> &quant_scale_vec, vector<float> &quant_offset_vec) const {
  if (next_quant_node->GetType() != ASCEND_QUANT) {
    FE_LOGD("[GraphOpt][SplitQuatFus][IsAllQnt] Do not match quant after split.");
    return NOT_CHANGED;
  }
  float current_scale = 0.0;
  float current_offset = 0.0;
  ge::DataType current_dtype = next_quant_node->GetOpDesc()->GetOutputDesc(0).GetDataType();
  if (dtype_ref != current_dtype || current_dtype == ge::DT_INT4) {
    FE_LOGD("[GraphOpt][SplitQuatFus][IsAllQnt] quant nodes have different dtype or dtype is int4, not fusion.");
    return NOT_CHANGED;
  }
  if (!ge::AttrUtils::GetFloat(next_quant_node->GetOpDesc(), ATTR_SCALE, current_scale)) {
    REPORT_FE_ERROR("[GraphOpt][SplitQuatFus][IsAllQnt] get scale attr for quant node[%s] failed!",
                    next_quant_node->GetName().c_str());
    return FAILED;
  }
  quant_scale_vec.push_back(current_scale);
  if (!ge::AttrUtils::GetFloat(next_quant_node->GetOpDesc(), ATTR_OFFSET, current_offset)) {
    REPORT_FE_ERROR("[GraphOpt][SplitQuatFus][IsAllQnt] get offset attr for quant node[%s] failed!",
                    next_quant_node->GetName().c_str());
    return FAILED;
  }
  quant_offset_vec.push_back(current_offset);
  return SUCCESS;
}

int32_t SplitQuantFusionPass::GetInputIdx(const ge::NodePtr &split_node) const {
  if (split_node->GetType() == SPLIT) {
    return static_cast<uint32_t>(1);
  } else {
    return static_cast<uint32_t>(0);
  }
}

Status SplitQuantFusionPass::InsertNewQuantNode(ge::ComputeGraph &graph, const ge::NodePtr &quant_node,
                                                ge::NodePtr &split_in_node, ge::NodePtr &split_node,
                                                vector<ge::NodePtr> &fusion_nodes) const {
  FusionTurbo fusion_turbo(graph);
  const ge::OpDescPtr &quant_desc = quant_node->GetOpDesc();
  const ge::DataType &quant_dtype = quant_desc->GetOutputDesc(0).GetDataType();
  ge::OpDescPtr split_desc = split_node->GetOpDesc();
  auto input_desc_ptr = split_desc->MutableInputDesc(GetInputIdx(split_node));
  if (input_desc_ptr == nullptr) {
      return FAILED;
  }
  input_desc_ptr->SetDataType(quant_dtype);
  input_desc_ptr->SetOriginDataType(quant_dtype);
  std::string new_quant_name = "new_quant_before_" + split_node->GetName();
  auto new_quant_node = fusion_turbo.AddNodeOnly(new_quant_name, ASCEND_QUANT);
  Relations relations_input = {{0, {split_in_node, 0, CURRENT}}};
  Relations relations_output = {{0, {split_node, GetInputIdx(split_node), CURRENT}}};
  fusion_turbo.LinkInput(relations_input, new_quant_node, UPDATE_THIS);
  fusion_turbo.LinkOutput(relations_output, new_quant_node, UPDATE_THIS);
  fusion_nodes.push_back(new_quant_node);

  const vector<int32_t> io_map = {0};
  for (size_t i = 0; i < split_node->GetAllOutDataAnchors().size(); i++) {
    (void)split_desc->MutableOutputDesc(i)->SetDataType(quant_dtype);
    (void)split_desc->MutableOutputDesc(i)->SetOriginDataType(quant_dtype);
    auto split_out_data_anchor = split_node->GetOutDataAnchor(i);
    FE_CHECK_NOTNULL(split_out_data_anchor);
    auto in_anchors = split_out_data_anchor->GetPeerInDataAnchors();
    for (auto &in_anchor : in_anchors) {
      auto ori_quant_node = in_anchor->GetOwnerNode();
      fusion_turbo.RemoveNodeWithRelink(ori_quant_node, io_map);
    }
  }
  return SUCCESS;
}

REG_PASS("SplitQuantFusionPass", BUILT_IN_EN_ISA_ARCH_V200_GRAPH_PASS, SplitQuantFusionPass, FE_PASS);
}  // namespace fe

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "refresh_cube_c0_fusion_pass.h"
#include "common/configuration.h"
#include "common/fe_log.h"
#include "common/util/op_info_util.h"
#include "common/op_info_common.h"
#include "common/update_tensor_desc.h"
#include "common/platform_utils.h"
#include "format_selector/manager/format_dtype_querier.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "ops_store/ops_kernel_manager.h"

namespace {
const std::string kPatternCube = "cube";
const int64_t kFp32C0Val = 8;
}

namespace fe {
std::vector<FusionPattern *> RefreshCubeC0FusionPass::DefinePatterns() {
  std::vector<FusionPattern *> patterns;
  FusionPattern *pattern = new (std::nothrow) FusionPattern("refresh_cube_c0_pattern");
  FE_CHECK(pattern == nullptr, REPORT_FE_ERROR("[GraphOpt][pattern][DefPtn] new an object failed."), return patterns);
  std::vector<std::string> kCubeOpList = {"AvgPoolUpdate", "AvgPool3DD", "AvgPool3DGradD", "Pooling",
                                          "AvgPoolGradD", "AvgPoolGrad", "AvgPoolV2GradD"};
  const auto &cube_op_list = Configuration::Instance(AI_CORE_NAME).GetFp16OpTypeList();
  kCubeOpList.insert(kCubeOpList.end(), cube_op_list.begin(), cube_op_list.end());
  pattern->AddOpDesc(kPatternCube, kCubeOpList)
          .SetOutput(kPatternCube);
  patterns.push_back(pattern);
  return patterns;
}

ge::GeTensorDescPtr RefreshCubeC0FusionPass::GetCubeInputDesc(const ge::OpDescPtr &op_desc) {
  if (op_desc == nullptr) {
    return nullptr;
  }
  auto input_x = op_desc->MutableInputDesc("x");
  if (input_x == nullptr) {
    input_x = op_desc->MutableInputDesc("x1");
  }
  if (input_x == nullptr) {
    input_x = op_desc->MutableInputDesc("input");
  }
  if (input_x == nullptr) {
    input_x = op_desc->MutableInputDesc("input_grad");
  }
  if (input_x == nullptr) {
    input_x = op_desc->MutableInputDesc("grads");
  }
  if (input_x == nullptr) {
    input_x = op_desc->MutableInputDesc("filter");
  }
  return input_x;
}

Status RefreshCubeC0FusionPass::UpdateTensorDesc(ge::NodePtr &node, ge::GeTensorDescPtr &tensor_desc,
                                                 const ge::DataType &data_type, const uint32_t &index,
                                                 const bool &is_input) const {
  FE_CHECK_NOTNULL(tensor_desc);
  OpKernelInfoPtr op_kernel_info_ptr =
          OpsKernelManager::Instance(AI_CORE_NAME).GetOpKernelInfoByOpDesc(node->GetOpDesc());
  FE_CHECK_NOTNULL(op_kernel_info_ptr);
  IndexNameMap index_map;
  if (is_input) {
    (void)GetInputIndexNameMap(*(node->GetOpDesc().get()), *op_kernel_info_ptr, index_map);
  } else {
    (void)GetOutputIndexNameMap(*(node->GetOpDesc().get()), *op_kernel_info_ptr, index_map);
  }
  auto tensor_iter = index_map.find(index);
  if (tensor_iter == index_map.end() || tensor_iter->second.empty()) {
    FE_LOGE("Node[name=%s, type=%s, %s %zu]: Failed to find tensor.", node->GetName().c_str(), node->GetType().c_str(),
            IS_INPUT_TO_STRING(is_input), index);
    return FAILED;
  }
  InputOrOutputInfoPtr tensor_info_ptr = nullptr;
  if (op_kernel_info_ptr->GetTensorInfoByName(is_input, tensor_iter->second, tensor_info_ptr) != SUCCESS) {
    FE_LOGE("Node[name=%s, type=%s, %s %zu]: Failed to get tensor information.",
            node->GetName().c_str(), node->GetType().c_str(), IS_INPUT_TO_STRING(is_input), index);
    return FAILED;
  }
  FE_CHECK_NOTNULL(tensor_info_ptr);

  ge::Format op_kernel_format = static_cast<ge::Format>(ge::GetPrimaryFormat(tensor_desc->GetFormat()));
  tensor_desc->SetFormat(tensor_desc->GetOriginFormat());
  tensor_desc->SetShape(tensor_desc->GetOriginShape());
  std::vector<std::pair<int64_t, int64_t>> ori_shape_range;
  tensor_desc->GetOriginShapeRange(ori_shape_range);
  tensor_desc->SetShapeRange(ori_shape_range);
  UpdateInfo update_info = {op_kernel_info_ptr, tensor_info_ptr, 0, node, index, *tensor_desc, is_input};
  if (FE_ORIGIN_FORMAT_SET.count(op_kernel_format) == 0) {
    op_kernel_format = static_cast<ge::Format>(ge::GetFormatFromC0(op_kernel_format, GetC0BitValFromC0(kFp32C0Val)));
  }
  /* update the tensor current format & shape according to the selected format and dtype */
  Status ret = CalcNewShapeAndUpdate(update_info, op_kernel_format, data_type);
  if (ret != SUCCESS) {
    FE_LOGE("Node[name=%s, type=%s, %s %zu]: Failed to update format and shape.",
            node->GetName().c_str(), node->GetType().c_str(), IS_INPUT_TO_STRING(is_input), index);
    return FAILED;
  }
  return SUCCESS;
}

Status RefreshCubeC0FusionPass::Fusion(ge::ComputeGraph &graph, Mapping &mapping,
                                       std::vector<ge::NodePtr> &new_nodes) {
  (void)graph;
  (void)new_nodes;
  if (!PlatformUtils::Instance().IsEnableCubeHighPrecision()) {
    return NOT_CHANGED;
  }
  ge::NodePtr cube_node = GetNodeFromMapping(kPatternCube, mapping);
  FE_CHECK_NOTNULL(cube_node);
  FE_LOGD("Node[%s]: begin to refresh c0_format.", cube_node->GetName().c_str());
  ge::OpDescPtr op_desc = cube_node->GetOpDesc();
  // check aicore op
  int64_t fe_imply_type = -1;
  if (!ge::AttrUtils::GetInt(op_desc, FE_IMPLY_TYPE, fe_imply_type)) {
    FE_LOGD("Op[name=%s] is not aicore node.", op_desc->GetName().c_str());
    return NOT_CHANGED;
  }
  auto input_x = GetCubeInputDesc(op_desc);
  if (input_x == nullptr) {
    FE_LOGD("Node[%s]: can't find a suitable input desc.", op_desc->GetName().c_str());
    return NOT_CHANGED;
  }
  auto output_y = op_desc->MutableOutputDesc(0);
  if (output_y == nullptr) {
    FE_LOGD("Node [%s] output desc is nullptr.", op_desc->GetName().c_str());
    return NOT_CHANGED;
  }
  if (input_x->GetDataType() != ge::DT_FLOAT || output_y->GetDataType() != ge::DT_FLOAT) {
    return NOT_CHANGED;
  }
  // input&output all fp32
  auto all_input = op_desc->GetAllInputsDescPtr();
  for (size_t index = 0; index < all_input.size(); ++index) {
    auto input_desc = all_input.at(index);
    if (input_desc == nullptr) {
      continue;
    }
    if (input_desc->GetDataType() != ge::DT_FLOAT) {
      continue;
    }
    if (UpdateTensorDesc(cube_node, input_desc, input_desc->GetDataType(),
                         static_cast<uint32_t>(index), true) != SUCCESS) {
      REPORT_FE_ERROR("[GraphOpt][BeforeInsTrans][Fusion] Failed to update TensorDesc for node [%s %s].",
                      op_desc->GetName().c_str(), op_desc->GetType().c_str());
      return FAILED;
    }
  }
  auto all_output = op_desc->GetAllOutputsDescPtr();
  for (size_t index = 0; index < all_output.size(); ++index) {
    auto output_desc = all_output.at(index);
    if (output_desc == nullptr) {
      continue;
    }
    if (output_desc->GetDataType() != ge::DT_FLOAT) {
      continue;
    }
    if (UpdateTensorDesc(cube_node, output_desc, output_desc->GetDataType(),
                         static_cast<uint32_t>(index), false) != SUCCESS) {
      REPORT_FE_ERROR("[GraphOpt][BeforeInsTrans][Fusion] Failed to update TensorDesc for node [%s %s].",
                      op_desc->GetName().c_str(), op_desc->GetType().c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

REG_PASS("ARefreshCubeC0FusionPass", BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS,
         RefreshCubeC0FusionPass, SINGLE_SCENE_OPEN | FE_PASS | FORBIDDEN_CLOSE);
}  // namespace fe

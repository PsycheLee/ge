/*
 * Copyright (c) 2025 Huawei Technologies Co. All rights reserved.
 *
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 /*
 * Copyright (c) 2025 Huawei Technologies Co. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "common_utils.h"

#include <sstream>
#include <vector>
#include <regex>
#include <climits>
#include "ascir_register.h"
#include "common/ge_common/debug/log.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace ascgen_utils {
constexpr int WORKSPACE_ALIGN_SIZE = 512;

std::string CamelToLowerSneak(const std::string &str) {
  std::string s1 = std::regex_replace(str, std::regex("(.)([A-Z][a-z]+)"),"$1_$2");
  std::string s2 = std::regex_replace(s1, std::regex("([a-z0-9])([A-Z])"), "$1_$2");

  std::transform(s2.begin(), s2.end(), s2.begin(), ::tolower);
  return s2;
}

std::string SubStringReplace(std::string& ori, const std::string& from, const std::string& to) {
  std::size_t pos = 0U;
  std::string result;

  while ((pos = ori.find(from, pos)) != std::string::npos) {
    result.append(ori, 0, pos);
    result.append(to);
    ori.erase(0, pos + from.length());  // 删除已处理部分
    pos = 0U;
  }
  result.append(ori); // 追加剩余字符

  return result;
}

std::string GenValidName(const std::string& t_name) {
  static const std::vector<std::string> kInvalidStr = {"/", ".", "+", "-", "*", "%"};
  std::string tensor_val_name = t_name;
  for (auto str : kInvalidStr) {
    tensor_val_name = SubStringReplace(tensor_val_name, str, "_");
  }
  if (std::isdigit(tensor_val_name[0]) != 0) {
    tensor_val_name = "t_" + tensor_val_name;
  }
  return tensor_val_name;
}

bool GetRealPath(const std::string& file_path, std::string& real_file_path)
{
  char buf[PATH_MAX] = " ";
  if (realpath(file_path.c_str(), buf) == nullptr) {
    return false;
  }
  real_file_path = buf;
  return true;
}
const std::string TRANSPOSE_STR = "Transpose";
ge::Status GetApiTilingTypeName(const ascir::NodeView& node, std::string& type_name)
{
  if (node->GetType() != TRANSPOSE_STR) {
    return ge::FAILED;
  }
  auto ir_defs = ge::ascir::AscirRegistry::GetInstance().GetAll();
  const auto& ir_def = ir_defs.find(TRANSPOSE_STR);
  if (ir_def == ir_defs.cend()) {
    return ge::FAILED;;
  }
  type_name = ir_def->second.tiling_data_name;
  return ge::SUCCESS;
}

ge::Status GetApiTilingFieldName(const ascir::NodeView& node, std::string& field_name)
{
  if (node->GetType() != TRANSPOSE_STR) {
      return ge::FAILED;
  }
  field_name = GenValidName(node->GetName() + "_tilingData");
  return ge::SUCCESS;
}

ge::Expression GetTensorSize(const ge::AscTensor &tensor) {
  if (tensor.attr.repeats.size() == 0U) {
    return ge::Symbol(0);
  }
  ge::Expression tensor_size = ge::Symbol(1);
  for (const auto &repeat : tensor.attr.repeats) {
    tensor_size = ge::sym::Mul(tensor_size, repeat);
  }
  auto dtype_size = ge::GetSizeByDataType(tensor.attr.dtype);
  tensor_size = ge::sym::Mul(tensor_size, ge::Symbol(dtype_size));
  return tensor_size;
}

ge::Expression CalculateOneWorkspaceSize(const ge::AscNodePtr &ws_node) {
  ge::Expression ws_size = ge::Symbol(0);
  if (ws_node->inputs().size() > 0) {
    auto in = ws_node->inputs[0U];
    int64_t tensor_id = in.attr.mem.tensor_id;
    auto in_size = GetTensorSize(in);
    ws_size = ge::sym::Max(ws_size, in_size);
  }
  auto out = ws_node->outputs[0U];
  for (auto &peer_input :  out.anchor.GetPeerInDataAnchors()) {
    auto load_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
    auto out_size = GetTensorSize(load_node->outputs[0U]);
    ws_size = ge::sym::Max(ws_size, out_size);
  }
  return ws_size;
}

ge::Expression CalculateWorkspaceSize(const std::vector<ge::AscNodePtr> &workspace_nodes) {
  ge::Expression total_workspace_size = ge::Symbol(0);
  if (workspace_nodes.empty()) {
    return total_workspace_size;
  }
  std::unordered_map<int64_t, ge::Expression> max_sizes;
  for (const auto &node : workspace_nodes) {
    if (node == nullptr) {
      GELOGW("[AscgenCommon][CalculateWorkspaceSize] node is nullptr");
      return total_workspace_size;
    }
    if (node->GetType() != "Workspace") {
      GELOGW("[AscgenCommon][CalculateWorkspaceSize] node[%s] is not workspace", node->GetName().c_str());
      return total_workspace_size;
    }
    auto ws_size = CalculateOneWorkspaceSize(node);
    int64_t tensor_id = node->outputs[0U].attr.mem.tensor_id;
    if (max_sizes.find(tensor_id) == max_sizes.end()) {
      max_sizes[tensor_id] = ws_size;
    } else {
      max_sizes[tensor_id] = ge::sym::Max(max_sizes[tensor_id], ws_size);
    }
    GELOGD("[AscgenCommon][CalculateWorkspaceSize] node[%s] tensor id[%ld] tensor size[%s]",
           node->GetName().c_str(), tensor_id, ge::SymbolicUtils::ToString(max_sizes[tensor_id]).c_str());
  }
  for (const auto &pair : max_sizes) {
    total_workspace_size = ge::sym::Add(total_workspace_size, pair.second);
  }
  GELOGD("[AscgenCommon][CalculateWorkspaceSize] workspace total size[%s]",
      ge::SymbolicUtils::ToString(total_workspace_size).c_str());
  return ge::sym::Align(total_workspace_size, WORKSPACE_ALIGN_SIZE);
}

bool IsStaticSchedResult(const ascir::FusedScheduledResult& fused_schedule_result) {
  for (auto &var : fused_schedule_result.origin_vars) {
    GELOGD("var:%s, is_const:%d", var.Str().get(), static_cast<int32_t>(var.IsConstExpr()));
    if (!var.IsConstExpr()) {
      return false;
    }
  }

  return true;
}

ge::Status ScalarValuePreProcess(const std::string& ori_value,
                                 const std::string& dtype,
                                 std::string& after_pre_pro_value) {
  if (ori_value == "inf") {
    if ((dtype != "float") && (dtype != "half")) {
      return ge::FAILED;
    }
    after_pre_pro_value = "AfInfinity<" + dtype + ">()";
  } else {
    after_pre_pro_value = ori_value;
  }

  return ge::SUCCESS;
}

bool IsEmptyTensorSence(const ascir::FusedScheduledResult& fused_schedule_result)
{
  if (fused_schedule_result.node_idx_to_scheduled_results.empty() ||
      fused_schedule_result.node_idx_to_scheduled_results[0].empty() ||
      fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.empty() ||
      fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.empty()) {
    return false;
  }
  for (const auto &node : fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetType() == "Store") {
      GE_CHECK_NOTNULL_EXEC(node->GetOwnerComputeGraph(), return false;);
      auto attr = node->GetOwnerComputeGraph()->GetAttrsGroup<ge::AscGraphAttr>();
      GE_CHECK_NOTNULL_EXEC(attr, return false;);
      for (const auto axis_id : node->outputs[0].attr.axis) {
        if (attr->axis[axis_id]->size == 0) {
          GELOGD("node[%s] axis sizes include 0.", node->GetName().c_str());
          return true;
        }
      }
    }
  }
  return false;
}

}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stable_node_id.h"
#include "parser/tuning_space.h"

namespace att {

namespace {
// 获取张量形状摘要
std::string GetShapeSummary(const ge::AscTensor *tensor) {
  if (!tensor) {
    return "[]";
  }
  const auto &shape = tensor->attr.shape.GetDims();
  if (shape.empty()) {
    return "scalar";
  }
  std::string result = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      result += ",";
    }
    result += std::to_string(shape[i]);
  }
  result += "]";
  return result;
}
} // namespace

// 从 NodeInfo 构建稳定标识符
StableNodeId BuildStableNodeId(const att::NodeInfo &node_info) {
  StableNodeId id;
  auto node = node_info.node_ptr;

  id.op_type = node->GetType();
  // 不再使用 topo_index（有随机性）
  // 不再使用 original_name（不需要）

  // 获取输入形状
  for (const auto &tensor : node_info.inputs) {
    id.input_shapes.push_back(GetShapeSummary(tensor.get()));
  }

  // 获取输出形状
  for (const auto &tensor : node_info.outputs) {
    id.output_shapes.push_back(GetShapeSummary(tensor.get()));
  }

  return id;
}

} // namespace att

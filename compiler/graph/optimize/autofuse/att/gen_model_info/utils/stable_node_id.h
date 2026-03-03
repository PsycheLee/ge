/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATT_GEN_MODEL_INFO_UTILS_STABLE_NODE_ID_H_
#define ATT_GEN_MODEL_INFO_UTILS_STABLE_NODE_ID_H_

#include <string>
#include <vector>

namespace att {

// 算子稳定标识符，用于生成稳定的变量名
// 变量名格式：{op_type}_in{input_shapes}_out{output_shapes}
// 示例：Mul_in[32,64]_out[32,64]
struct StableNodeId {
  std::string op_type;                    // 算子类型 (如 "Data", "Cast", "Mul")
  std::vector<std::string> input_shapes;  // 输入张量形状摘要
  std::vector<std::string> output_shapes; // 输出张量形状摘要

  // 生成稳定的变量名前缀：{op_type}_in{shapes}_out{shapes}
  // 不使用 topo_index（因为它也有随机性）
  std::string GetVarPrefix() const {
    std::string prefix = op_type;
    if (!input_shapes.empty()) {
      prefix += "_in" + GetShapesString(input_shapes);
    }
    if (!output_shapes.empty()) {
      prefix += "_out" + GetShapesString(output_shapes);
    }
    return prefix;
  }

 private:
  static std::string GetShapesString(const std::vector<std::string> &shapes) {
    if (shapes.empty()) {
      return "[]";
    }
    std::string result = "[";
    for (size_t i = 0; i < shapes.size(); ++i) {
      if (i > 0) {
        result += ",";
      }
      result += shapes[i];
    }
    result += "]";
    return result;
  }
};

} // namespace att

#endif // ATT_GEN_MODEL_INFO_UTILS_STABLE_NODE_ID_H_

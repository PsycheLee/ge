/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

struct NodeInfo;  // 前置声明

// 算子稳定标识符，用于生成稳定的变量名
// 表达式变量名格式：{op_type}{type_index}
// 注释显示格式：{op_type}{type_index}_in{input_shapes}_out{output_shapes}
// 示例：表达式=Mul0，注释=Mul0_in[32,64]_out[32,64]
struct StableNodeId {
  std::string op_type;                    // 算子类型 (如 "Data", "Cast", "Mul")
  int type_index;                          // 同类型算子的序号（按 NodeName 字典序）
  std::vector<std::string> input_shapes;  // 输入张量形状摘要
  std::vector<std::string> output_shapes; // 输出张量形状摘要

  // 生成表达式变量名前缀（不含特殊字符）：{op_type}{type_index}
  std::string GetExprVarPrefix() const {
    return op_type + std::to_string(type_index);
  }

  // 生成注释显示的完整前缀：{op_type}{type_index}_in{shapes}_out{shapes}
  std::string GetVarPrefix() const {
    std::string prefix = op_type + std::to_string(type_index);
    // 始终添加 _in 和 _out，即使形状为空
    prefix += "_in" + (input_shapes.empty() ? "[]" : GetShapesString(input_shapes));
    prefix += "_out" + (output_shapes.empty() ? "[]" : GetShapesString(output_shapes));
    return prefix;
  }

 private:
  static std::string GetShapesString(const std::vector<std::string> &shapes) {
    // shapes 每个元素已经是 "[x,y]" 格式，直接用逗号连接
    std::string result;
    for (size_t i = 0; i < shapes.size(); ++i) {
      if (i > 0) {
        result += ",";
      }
      result += shapes[i];
    }
    return result;
  }
};

// 从 NodeInfo 构建稳定标识符
StableNodeId BuildStableNodeId(const NodeInfo &node_info, int type_index);

} // namespace att

#endif // ATT_GEN_MODEL_INFO_UTILS_STABLE_NODE_ID_H_

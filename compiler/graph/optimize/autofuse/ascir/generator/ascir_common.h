/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_COMMON_H_
#define ASCIR_COMMON_H_

#include "symbolizer/symbolic_utils.h"

namespace ge {
namespace ascir {

inline bool OnlySecondInputSupportScalar(const std::vector<bool> &is_scalar_list) {
  GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
  return !is_scalar_list[0] && is_scalar_list[1];
}

[[nodiscard]] inline std::pair<std::vector<ge::DataType>, std::vector<ge::DataType>>
GetConversionFromDtypeMap(const ge::AscNode &node, const std::map<ge::DataType, ge::DataType> &dtype_conversion_map) {
  std::pair<std::vector<ge::DataType>, std::vector<ge::DataType>> conversion_dtype;
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  for (size_t i = 0; i < node_inputs().size(); i++) {
    auto it = dtype_conversion_map.find(node_inputs[i].attr.dtype);
    if (it != dtype_conversion_map.end()) {
        conversion_dtype.first.emplace_back(it->second);  // 使用迭代器访问
    } else {
        conversion_dtype.first.emplace_back(node_inputs[i].attr.dtype);
    }
  }
  for (size_t i = 0; i < node_outputs().size(); i++) {
    auto it = dtype_conversion_map.find(node_outputs[i].attr.dtype);
    if (it != dtype_conversion_map.end()) {
        conversion_dtype.second.emplace_back(it->second);  // 使用迭代器访问
    } else {
        conversion_dtype.second.emplace_back(node_outputs[i].attr.dtype);
    }
  }
  return conversion_dtype;
}

inline bool IsAllVecAxisContinuous(const ge::AscNode &node) {
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  for (size_t i = 0; i < node_inputs().size(); i++) {
    if (node_inputs[i].attr.vectorized_axis.size() == 1) {
      continue;
    }
    auto &attr = node_inputs[i].attr;
    for (size_t j = 1; j < attr.vectorized_axis.size(); j++) {
      auto it = std::find(attr.axis.begin(), attr.axis.end(), attr.vectorized_axis[j]);
      GE_ASSERT_TRUE(it != attr.axis.end(), "Incorrect axis ID in node: %s input %zu vectorized_axis: %zu", node.GetName(), i, j);
      auto axis_id = static_cast<uint64_t>(std::distance(attr.axis.begin(), it));
      ge::Expression cur_axis_stride = attr.repeats[axis_id] * attr.vectorized_strides[j];
      if (ge::SymbolicUtils::StaticCheckEq(cur_axis_stride, attr.vectorized_strides[j - 1]) != ge::TriBool::kTrue) {
        return false;
      }
    }
  }
  for (size_t i = 0; i < node_outputs().size(); i++) {
    if (node_outputs[i].attr.vectorized_axis.size() == 1) {
      continue;
    }
    auto &attr = node_outputs[i].attr;
    for (size_t j = 1; j < attr.vectorized_axis.size(); j++) {
      auto it = std::find(attr.axis.begin(), attr.axis.end(), attr.vectorized_axis[j]);
      GE_ASSERT_TRUE(it != attr.axis.end(), "Incorrect axis ID in node: %s output %zu vectorized_axis: %zu", node.GetName(), i, j);
      auto axis_id = static_cast<uint64_t>(std::distance(attr.axis.begin(), it));
      ge::Expression cur_axis_stride = attr.repeats[axis_id] * attr.vectorized_strides[j];
      if (ge::SymbolicUtils::StaticCheckEq(cur_axis_stride, attr.vectorized_strides[j - 1]) != ge::TriBool::kTrue) {
        return false;
      }
    }
  }
  return true;
}

inline Expression GetTensorSize(const ge::AscTensor &tensor) {
  auto &attr = tensor.attr;
  uint64_t vectorized_axis_id = UINT64_MAX;
  uint64_t axis_id = UINT64_MAX;
  for (size_t i = 0; i < attr.vectorized_axis.size(); i++) {
    if (SymbolicUtils::StaticCheckEq(attr.vectorized_strides[i], ge::sym::kSymbolZero) != TriBool::kTrue) {
      vectorized_axis_id = static_cast<uint64_t>(i);
      auto it = std::find(attr.axis.begin(), attr.axis.end(), attr.vectorized_axis[i]);
      GE_ASSERT_TRUE(it != attr.axis.end(), "Invalid axis ID in vectorized_axis");
      axis_id = static_cast<uint64_t>(std::distance(attr.axis.begin(), it));
      break;
    }
  }
  if (vectorized_axis_id == UINT64_MAX) {
    return ge::Symbol(1);
  }
  Expression input_size = attr.repeats[axis_id] * attr.vectorized_strides[vectorized_axis_id];
  return input_size;
}

inline Status CheckInputBroadcastSupport(const ge::AscNode &node, std::vector<size_t> support_brc_input_list = {}) {
  size_t first_input_tensor_id = UINT64_MAX;
  Expression input_size = ge::Symbol(0);
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  for (size_t i = 0; i < node_inputs().size(); i++) {
    auto &input = node_inputs[i];
    // 如果输入tensor的向量化轴为空，则不考虑该tensor，在是否支持Scalar输入节点的流程中进行处理。
    // 仅处理能够通过向量化轴获取tensor大小的情况。
    // 如果i在support_brc_input_list中，则表示支持第i个输入tensor的广播，跳过该输入。
    if (input.attr.vectorized_axis.empty() ||
        (std::find(support_brc_input_list.begin(), support_brc_input_list.end(), i) != support_brc_input_list.end())) {
      continue;
    }
    if (first_input_tensor_id == UINT64_MAX) {
      first_input_tensor_id = i;
      input_size = GetTensorSize(input);
    } else {
      if (SymbolicUtils::StaticCheckEq(GetTensorSize(input), input_size) != TriBool::kTrue) {
        GELOGI("Node %s: Input tensor %zu size is not equal to first input tensor %zu size", node.GetNamePtr(), i,
               first_input_tensor_id);
        return ge::FAILED;
      }
    }
  }
  if (first_input_tensor_id == UINT64_MAX) {
    return ge::SUCCESS;
  }
  for (size_t i = 0; i < node_outputs().size(); i++) {
    auto &output = node_outputs[i];
    // 如果输出tensor的向量化轴为空，则不考虑该tensor。
    if (output.attr.vectorized_axis.empty()) {
      continue;
    }
    if (SymbolicUtils::StaticCheckEq(GetTensorSize(output), input_size) != TriBool::kTrue) {
      GELOGI("Node %s: Output tensor %zu size is not equal to first input tensor %zu size", node.GetNamePtr(), i,
             first_input_tensor_id);
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

inline bool IsNodeHasScalarInput(const ge::AscNode &node) {
  AscNodeInputs node_inputs = node.inputs;
  for (size_t i = 0; i < node_inputs().size(); i++) {
    if (node.GetInDataNodes().at(i)->GetType() == "Scalar") {
      return true;
    }
  }
  return false;
}

inline bool IsNodeFirstInputScalar(const ge::AscNode &node) {
  return node.GetInDataNodes().at(0)->GetType() == "Scalar";
}
} // namespace ascir
} // namespace ge

#endif // ASCIR_COMMON_H_
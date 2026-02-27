/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "symbolizer/symbolic_utils.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "ascir_common.h"

namespace ge {
namespace ascir {

bool OnlySecondInputSupportScalar(const std::vector<bool> &is_scalar_list) {
  GE_ASSERT_EQ(is_scalar_list.size(), 2UL);
  return !is_scalar_list[0] && is_scalar_list[1];
}

[[nodiscard]] std::pair<std::vector<ge::DataType>, std::vector<ge::DataType>>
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

bool IsAllVecAxisContinuous(const ge::AscNode &node) {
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

bool IsVectorizedAxis(const ge::AscTensor &tensor, size_t axis_id) {
  return std::find(tensor.attr.vectorized_axis.begin(), tensor.attr.vectorized_axis.end(), tensor.attr.axis[axis_id]) !=
         tensor.attr.vectorized_axis.end();
}

bool IsScalarTensor(const ge::AscTensor &tensor) {
  if (ge::ascir::AscTensorUtils::IsConstTensor(tensor)) {
    return true;
  }
  for (auto &repeate : tensor.attr.repeats) {
    if (SymbolicUtils::StaticCheckEq(repeate, ge::Symbol(1)) != TriBool::kTrue) {
      return false;
    }
  }
  return true;
}

Status ValidateInputShapeConsistency(const ge::AscNode &node, std::vector<Expression> &target_repeats,
                                     std::vector<size_t> support_brc_list = {}) {
  AscNodeInputs node_inputs = node.inputs;
  uint32_t brc_dir = UINT32_MAX; // 表达brc的方向，如果两个tensor中loop axis存在不同的brc方向，则codegen无法支持。
  for (size_t i = 0; i < node_inputs().size(); i++) {
    auto &input = node_inputs[i];
    // 如果输入tensor的向量化轴为空，则不考虑该tensor，在是否支持Scalar输入节点的流程中进行处理。
    // 仅处理能够通过向量化轴获取tensor大小的情况。
    // 如果i在support_brc_list中，则表示支持第i个输入tensor的广播，跳过该输入。
    if (IsScalarTensor(input) &&
        (std::find(support_brc_list.begin(), support_brc_list.end(), i) != support_brc_list.end())) {
      continue;
    }
    if (target_repeats.empty()) {
      target_repeats = input.attr.repeats;
    } else {
      for (size_t j = 0; j < target_repeats.size(); j++) {
        if (SymbolicUtils::StaticCheckEq(target_repeats[j], input.attr.repeats[j]) != TriBool::kTrue) {
          GELOGI("Node %s: Input tensor %zu repeat %zu: %s is not equal with first tensor: %s", node.GetNamePtr(),
                 i, j, input.attr.repeats[j].Str().get(), target_repeats[j].Str().get());
          GE_ASSERT_TRUE(!IsVectorizedAxis(input, j), "Node %s: Input tensor %zu axis %zu is vectorized axis, "
                         "but repeat is not equal with first tensor", node.GetNamePtr(), i, j);
          if (SymbolicUtils::StaticCheckEq(target_repeats[j], ge::Symbol(1)) == TriBool::kTrue) {
            if (brc_dir == UINT32_MAX) {
              brc_dir = 0;
            } else {
              GE_ASSERT_TRUE(brc_dir == 0, "Node %s: %zu input tensor has two different brc direction "
                             "with first tensor", node.GetNamePtr(), i);
            }
          } else if (SymbolicUtils::StaticCheckEq(input.attr.repeats[j], ge::Symbol(1)) == TriBool::kTrue) {
            if (brc_dir == UINT32_MAX) {
              brc_dir = 1;
            } else {
              GE_ASSERT_TRUE(brc_dir == 1, "Node %s: %zu input tensor has two different brc direction "
                             "with first tensor", node.GetNamePtr(), i);
            }
          } else {
            GELOGE(ge::FAILED, "Node %s: %zu input tensor and first tensor are not broadcastable", node.GetNamePtr(),
                   i);
          }
        }
      }
    }
  }
  return ge::SUCCESS;
}

Status ValidateOutputShapeConsistency(const ge::AscNode &node, std::vector<Expression> &target_repeats,
                                      std::vector<size_t> support_brc_list = {}) {
  AscNodeOutputs node_outputs = node.outputs;
  uint32_t brc_dir = UINT32_MAX; // 表达brc的方向，如果两个tensor中loop axis存在不同的brc方向，则codegen无法支持。
  for (size_t i = 0; i < node_outputs().size(); i++) {
    auto &output = node_outputs[i];
    // 如果输出tensor的向量化轴为空，则不考虑该tensor，在是否支持Scalar输出节点的流程中进行处理。
    // 仅处理能够通过向量化轴获取tensor大小的情况。
    // 如果i在support_brc_list中，则表示支持第i个输出tensor的广播，跳过该输出。
    if (IsScalarTensor(output) &&
        (std::find(support_brc_list.begin(), support_brc_list.end(), i) != support_brc_list.end())) {
      continue;
    }
    if (target_repeats.empty()) {
      target_repeats = output.attr.repeats;
    } else {
      for (size_t j = 0; j < target_repeats.size(); j++) {
        if (SymbolicUtils::StaticCheckEq(target_repeats[j], output.attr.repeats[j]) != TriBool::kTrue) {
          GELOGI("Node %s: Output tensor %zu repeat %zu: %s is not equal with first tensor: %s", node.GetNamePtr(),
                 i, j, output.attr.repeats[j].Str().get(), target_repeats[j].Str().get());
          GE_ASSERT_TRUE(!IsVectorizedAxis(output, j), "Node %s: Output tensor %zu axis %zu is vectorized axis, "
                         "but repeat is not equal with first tensor", node.GetNamePtr(), i, j);
          if (SymbolicUtils::StaticCheckEq(target_repeats[j], ge::Symbol(1)) == TriBool::kTrue) {
            if (brc_dir == UINT32_MAX) {
              brc_dir = 0;
            } else {
              GE_ASSERT_TRUE(brc_dir == 0, "Node %s: %zu output tensor has two different brc direction "
                             "with first tensor", node.GetNamePtr(), i);
            }
          } else if (SymbolicUtils::StaticCheckEq(output.attr.repeats[j], ge::Symbol(1)) == TriBool::kTrue) {
            if (brc_dir == UINT32_MAX) {
              brc_dir = 1;
            } else {
              GE_ASSERT_TRUE(brc_dir == 1, "Node %s: %zu output tensor has two different brc direction "
                             "with first tensor", node.GetNamePtr(), i);
            }
          } else {
            GELOGE(ge::FAILED, "Node %s: %zu output tensor and first tensor are not broadcastable", node.GetNamePtr(),
                   i);
          }
        }
      }
    }
  }
  return ge::SUCCESS;
}

Status ValidateShapeConsistency(const ge::AscNode &node, std::vector<size_t> support_brc_list) {
  std::vector<Expression> target_repeats;
  GE_ASSERT_SUCCESS(ValidateInputShapeConsistency(node, target_repeats, support_brc_list));
  GE_ASSERT_SUCCESS(ValidateOutputShapeConsistency(node, target_repeats, support_brc_list));
  return ge::SUCCESS;
}

bool IsNodeHasScalarInput(const ge::AscNode &node) {
  AscNodeInputs node_inputs = node.inputs;
  for (size_t i = 0; i < node_inputs().size(); i++) {
    if (node.GetInDataNodes().at(i)->GetType() == "Scalar") {
      return true;
    }
  }
  return false;
}

bool IsNodeFirstInputScalar(const ge::AscNode &node) {
  return node.GetInDataNodes().at(0)->GetType() == "Scalar";
}
} // namespace ascir
} // namespace ge

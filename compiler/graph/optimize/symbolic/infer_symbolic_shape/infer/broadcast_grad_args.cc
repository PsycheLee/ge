/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/checker.h"
#include "common/types.h"
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {
static constexpr size_t BROADCASTGRADIENTARGS_IN_IDX_X1 = 0;
static constexpr size_t BROADCASTGRADIENTARGS_IN_IDX_X2 = 1;
static constexpr size_t BROADCASTGRADIENTARGS_OUT_IDX_Y1 = 0;
static constexpr size_t BROADCASTGRADIENTARGS_OUT_IDX_Y2 = 1;
static bool BroadcastGradientArgsTensorCheck(const std::vector<int64_t> &small_array,
                                             const std::vector<int64_t> &big_array, bool &shape_equal_flag) {
  const size_t small_len = small_array.size();
  const size_t big_len = big_array.size();
  for (size_t i = 0; i < small_len; i++) {
    const int64_t small_value = small_array[small_len - i - 1];
    const int64_t big_value = big_array[big_len - i - 1];
    shape_equal_flag = shape_equal_flag && (small_value == big_value);
    if (small_value != big_value && small_value != 1 && big_value != 1) {
      return false;
    }
  }
  return true;
}

static ge::graphStatus InferSymbolicShapeImpl(
    gert::InferSymbolShapeContext *context, const std::vector<int64_t> &small_tensor,
    const std::vector<int64_t> &big_tensor, gert::SymbolShape *small_output, gert::SymbolShape *big_output) {
  const size_t small_len = small_tensor.size();
  const size_t big_len = big_tensor.size();
  bool shape_equal_flag = true;
  GE_ASSERT_TRUE(BroadcastGradientArgsTensorCheck(small_tensor, big_tensor, shape_equal_flag),
                 "Inputs x1 and x2 do not satisfy broadcasting rules, node %s[%s]",
                 context->GetNodeName(), context->GetNodeType());
  if (small_len == big_len && shape_equal_flag) {
    small_output->AppendDim(Symbol(0));
    big_output->AppendDim(Symbol(0));
    GELOGE(1, "Set output dim [0, 0] for node %s.", context->GetNodeName());
    return ge::GRAPH_SUCCESS;
  }

  size_t small_dim = 0;
  size_t big_dim = 0;
  for (size_t i = 0; i < big_len; i++) {
    if (i >= small_len || small_tensor[i] == 1) {
        ++small_dim;
    }
    if (i >= big_len || big_tensor[i] == 1) {
        ++big_dim;
    }
  }

  small_output->AppendDim(Symbol(small_dim));
  big_output->AppendDim(Symbol(big_dim));
  return ge::GRAPH_SUCCESS;
}

graphStatus InferSymbolicShapeFunc(gert::InferSymbolShapeContext *context) {
  GE_ASSERT_NOTNULL(context);
  const auto y1 = context->GetOutputSymbolShape(BROADCASTGRADIENTARGS_OUT_IDX_Y1);
  GE_ASSERT_NOTNULL(y1);
  const auto y2 = context->GetOutputSymbolShape(BROADCASTGRADIENTARGS_OUT_IDX_Y2);
  GE_ASSERT_NOTNULL(y2);

  std::vector<int64_t> x1_tensor_value{};
  std::vector<int64_t> x2_tensor_value{};
  if (!SymbolicInferUtil::GetConstTensorValues<int64_t>(context, BROADCASTGRADIENTARGS_IN_IDX_X1, x1_tensor_value) ||
      !SymbolicInferUtil::GetConstTensorValues<int64_t>(context, BROADCASTGRADIENTARGS_IN_IDX_X2, x2_tensor_value)) {
    GELOGE(1, "Input for node %s is not const.", context->GetNodeName());
    return UNSUPPORTED;
  }

  if (x1_tensor_value.size() < x2_tensor_value.size()) {
    return InferSymbolicShapeImpl(context, x1_tensor_value, x2_tensor_value, y1, y2);
  } else {
    return InferSymbolicShapeImpl(context, x2_tensor_value, x1_tensor_value, y2, y1);
  }
}
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(BroadcastGradientArgs).InferSymbolShape(InferSymbolicShapeFunc);
}  // namespace
}  // namespace ge

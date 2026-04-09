/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"

namespace ge {
namespace {

// ArgMaxWithValue 符号化形状推断
graphStatus InferShape4ArgWithValue(gert::InferSymbolShapeContext *context) {
  // 获取输入形状
  auto shape_x = context->GetInputSymbolShape(0);
  GE_UNSUPPORTED_IF_NULL(shape_x);
  auto dim_num_x = shape_x->GetDimNum();

  // 获取属性
  auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  const auto dimension = attrs->GetAttrPointer<int64_t>(0);
  GE_ASSERT_NOTNULL(dimension);
  const auto keep_dims = attrs->GetAttrPointer<bool>(1);
  GE_ASSERT_NOTNULL(keep_dims);

  // 确定操作维度
  int64_t actual_dim = *dimension;
  if (actual_dim < 0) {
    actual_dim = dim_num_x + actual_dim;
  }
  GE_ASSERT_TRUE(actual_dim >= 0 && static_cast<size_t>(actual_dim) < dim_num_x,
                 "dimension %ld out of range for input with %zu dimensions", actual_dim, dim_num_x);

  // 计算输出形状
  auto shape_indice = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(shape_indice);
  auto shape_values = context->GetOutputSymbolShape(1);
  GE_ASSERT_NOTNULL(shape_values);

  // 构建输出形状
  for (size_t i = 0; i < dim_num_x; ++i) {
    if (i == static_cast<size_t>(actual_dim)) {
      if (*keep_dims) {
        // 保持维度，大小为1
        shape_indice->AppendDim(kSymbolOne);
        shape_values->AppendDim(kSymbolOne);
      }
      // 否则，移除该维度
    } else {
      // 保持原维度
      shape_indice->AppendDim(shape_x->GetDim(i));
      shape_values->AppendDim(shape_x->GetDim(i));
    }
  }

  return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(ArgMaxWithValue).InferSymbolShape(InferShape4ArgWithValue);
IMPL_OP_INFER_SYMBOL_SHAPE_INNER(ArgMinWithValue).InferSymbolShape(InferShape4ArgWithValue);

}  // namespace
}  // namespace ge
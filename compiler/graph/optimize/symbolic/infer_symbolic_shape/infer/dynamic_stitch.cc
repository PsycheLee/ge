/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditionsverions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {
constexpr int32_t kDoubleAttrN = 2;
constexpr int32_t kOutputIndex = 0;
void UpdateMaxTensorValue(const std::vector<ge::Expression> &tensor_list, ge::Expression &cur_max) {
  for (const auto tensor: tensor_list) {
    if (EXPECT_SYMBOL_GT(tensor, cur_max)) {
      cur_max = tensor;
    }
  }
}

graphStatus InferShapeForDynamicStitch(gert::InferSymbolShapeContext *context) {
  GE_ASSERT_NOTNULL(context);
  GE_UNSUPPORTED_IF_NULL(context->GetInputSymbolShape(0));
  const auto attrs = context->GetAttrs();
  GE_ASSERT_NOTNULL(attrs);
  const int32_t *attr_n = attrs->GetAttrPointer<int32_t>(0);
  GE_ASSERT_TRUE(attr_n != nullptr && *attr_n >= 1);
  const auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  auto out_shape_dims = out_shape->MutableDims();
  out_shape_dims.clear();

  ge::Expression max_slice_val = kSymbolZero;
  for (int32_t i = 0U; i < *attr_n; ++i) {
    const auto indices_shape = context->GetDynamicInputSymbolShape(0, i);
    GE_ASSERT_NOTNULL(indices_shape);
    const auto indices_dims = indices_shape->GetDims();
    const auto x_shape = context->GetDynamicInputSymbolShape(1, i);
    GE_ASSERT_NOTNULL(x_shape);
    const auto x_dims = x_shape->GetDims();
    GE_ASSERT_TRUE(x_dims.size() >= indices_dims.size() &&
                   std::equal(indices_dims.begin(), indices_dims.end(), x_dims.begin()));
    if (i == 0U) {
      out_shape_dims.resize(1U + x_dims.size() - indices_dims.size());
      std::copy(x_dims.begin() + x_dims.size(), x_dims.end(), out_shape_dims.begin() + 1);
    } else {
      GE_ASSERT_TRUE(std::equal(x_dims.begin() + x_dims.size(), x_dims.end(), out_shape_dims.begin() + 1));
    }

    const auto indices_tensor = context->GetDynamicInputSymbolTensor(0, i);
    GE_ASSERT_NOTNULL(indices_tensor);
    const auto indices_tensor_val = indices_tensor->GetSymbolicValue();
    GE_ASSERT_NOTNULL(indices_tensor_val);
    UpdateMaxTensorValue(*indices_tensor_val, max_slice_val);
  }

  out_shape_dims[0] = max_slice_val;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(DynamicStitch).InferSymbolShape(InferShapeForDynamicStitch);
}  // namespace
}  // namespace ge

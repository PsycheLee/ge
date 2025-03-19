/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <cstdlib>
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/symbolic.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_register_v2_impl.h"
namespace ge {
namespace {
/**
 * Select算子 根据condition从两个input中选择元素，输出的shape和两个输入的shape一致
 *
 * condition：一个布尔类型的张量，表示选择的条件。
 * t：一个张量，当condition为True时，从这个张量中选择元素。
 * e：一个张量，当condition为False时，从这个张量中选择元素。
 */
graphStatus InferShape4Select(gert::InferSymbolShapeContext *context) {
  const auto in_shape1 = context->GetInputSymbolShape(1);
  GE_ASSERT_NOTNULL(in_shape1);
  const auto in_shape2 = context->GetInputSymbolShape(2);
  GE_ASSERT_NOTNULL(in_shape2);
  // 添加guard校验in_shape1和in_shape2相等
  GE_ASSERT_TRUE(in_shape1->GetDimNum() == in_shape2->GetDimNum(),
      "Input1 dim num %zu shpuld equal to Input2 dim num: %zu of Select node",
      in_shape1->GetDimNum(), in_shape2->GetDimNum());
  for (size_t i = 0UL; i < in_shape1->GetDimNum(); i++) {
    ASSERT_SYMBOL_EQ(in_shape1->GetDim(i), in_shape2->GetDim(i));
  }
  const auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  *out_shape = *in_shape1;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(Select).InferSymbolShape(InferShape4Select);
}  // namespace
}  // namespace ge
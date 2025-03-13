
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/symbolic.h"
#include "register/op_impl_registry.h"
#include "register/op_impl_register_v2_impl.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_utils.h"

namespace ge {
namespace {
graphStatus InferShape4MultiInput(gert::InferSymbolShapeContext *context, const size_t num) {
  std::vector<std::vector<Expression>> shapes;
  for (size_t i = 0; i < num; i++) {
    auto in_shape = context->GetInputSymbolShape(i);
    shapes.emplace_back(in_shape->GetDims());
  }
  std::vector<bool> need_broadcasts;
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  GE_ASSERT_SUCCESS(SymbolicInfoUtils::Broadcast(shapes, out_shape->MutableDims(),
    need_broadcasts));
  return ge::GRAPH_SUCCESS;
}

graphStatus InferShape4DynamicBroadcast(gert::InferSymbolShapeContext *context) {
  auto attr = context->GetAttrs();
  const auto *N = attr->GetAttrPointer<int64_t>(0);
  GE_ASSERT_NOTNULL(N);
  auto num = static_cast<int64_t>(context->GetComputeNodeInputNum());
  GE_ASSERT(*N == num);
  return InferShape4MultiInput(context, static_cast<size_t>(*N));
}

IMPL_OP_INFER_SYMBOL_SHAPE(AddN).InferSymbolShape(InferShape4DynamicBroadcast);
} // namespace
} // namespace ge
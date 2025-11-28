/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"
#include "base/registry/op_impl_register_v2_impl.h"

namespace ge {
namespace {
graphStatus InferShape4BroadcastCommon(gert::InferSymbolShapeContext *context) {
  auto in_shape1 = context->GetInputSymbolShape(0);
  GE_UNSUPPORTED_IF_NULL(in_shape1);
  auto in_shape2 = context->GetInputSymbolShape(1);
  GE_UNSUPPORTED_IF_NULL(in_shape2);
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);

  GE_ASSERT_SUCCESS(SymbolicInferUtil::Broadcast({in_shape1->GetDims(),
      in_shape2->GetDims()}, out_shape->MutableDims()));
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(Add).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Pow).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(AddV2).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Mul).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Less).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Sub).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(RealDiv).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Equal).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(NotEqual).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Greater).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Maximum).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Minimum).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(LogicalAnd).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(LogicalOr).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Div).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(LessEqual).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(SquaredDifference).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(GreaterEqual).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(DivNoNan).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(LeakyReluGrad).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ReluGrad).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(ConfusionSoftmaxGrad).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(BitwiseAnd).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(FloorDiv).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(FloorMod).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(EluGrad).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(SoftmaxGrad).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(TanhGrad).InferSymbolShape(InferShape4BroadcastCommon);
IMPL_OP_INFER_SYMBOL_SHAPE(Axpy).InferSymbolShape(InferShape4BroadcastCommon);
}  // namespace
}  // namespace ge

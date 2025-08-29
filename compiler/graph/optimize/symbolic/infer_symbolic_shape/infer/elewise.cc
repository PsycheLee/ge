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
#include "base/registry/op_impl_register_v2_impl.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {
graphStatus InferShape4ElementWise(gert::InferSymbolShapeContext *context) {
  auto in_shape1 = context->GetInputSymbolShape(0);
  GE_UNSUPPORTED_IF_NULL(in_shape1);
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);

  *out_shape = *in_shape1;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(Abs).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(SoftmaxV2).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Relu).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Elu).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(HcomAllReduce).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(SigmoidGrad).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(IsNan).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Sign).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Exp).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Cast).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(LogicalNot).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Neg).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Sqrt).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Rsqrt).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(ZerosLike).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Sigmoid).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(BiasAdd).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Square).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Erf).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Reciprocal).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(LeakyRelu).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Tanh).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(RsqrtGrad).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Muls).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Identity).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(TensorMove).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Log).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Log1p).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(SoftmaxGradExt).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(IsFinite).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(StopGradient).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(ApplyGradientDescent).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(AssignAdd).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(BNTrainingReduceGrad).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Gelu).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(FusedMulAddN).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(Softplus).InferSymbolShape(InferShape4ElementWise);
IMPL_OP_INFER_SYMBOL_SHAPE(BNInferenceD).InferSymbolShape(InferShape4ElementWise);
} // namespace
} // namespace ge

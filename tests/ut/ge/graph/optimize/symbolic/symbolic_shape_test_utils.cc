/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <cstdlib>
#include "symbolic_shape_test_utils.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/symbolic.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_registry.h"

namespace ge {
void SetUpInputsDataDependency() {
  IMPL_OP(Const).InputsDataDependency({});
  IMPL_OP(Variable).InputsDataDependency({});
  IMPL_OP(VariableV2).InputsDataDependency({});
  IMPL_OP(Constant).InputsDataDependency({});
  IMPL_OP(Add).InputsDataDependency({});
  IMPL_OP(Mul).InputsDataDependency({});
  IMPL_OP(MatMul).InputsDataDependency({});
  IMPL_OP(MatMulV2).InputsDataDependency({});
  IMPL_OP(Abs).InputsDataDependency({});
  IMPL_OP(Less).InputsDataDependency({});
  IMPL_OP(Relu).InputsDataDependency({});
  IMPL_OP(ReduceSumD).InputsDataDependency({});
  IMPL_OP(ReduceMaxD).InputsDataDependency({});
  IMPL_OP(ReduceMinD).InputsDataDependency({});
  IMPL_OP(ReduceProdD).InputsDataDependency({});
  IMPL_OP(ReduceMeanD).InputsDataDependency({});
  IMPL_OP(ReduceAllD).InputsDataDependency({});
  IMPL_OP(ReduceAnyD).InputsDataDependency({});
  IMPL_OP(ReduceSum).InputsDataDependency({1});
  IMPL_OP(ReduceMax).InputsDataDependency({1});
  IMPL_OP(ReduceMin).InputsDataDependency({1});
  IMPL_OP(ReduceProd).InputsDataDependency({1});
  IMPL_OP(ReduceMean).InputsDataDependency({1});
  IMPL_OP(ReduceAll).InputsDataDependency({1});
  IMPL_OP(ReduceAny).InputsDataDependency({1});
  IMPL_OP(IsNan).InputsDataDependency({});
  IMPL_OP(Sign).InputsDataDependency({});
  IMPL_OP(Exp).InputsDataDependency({});
  IMPL_OP(Sub).InputsDataDependency({});
  IMPL_OP(RealDiv).InputsDataDependency({});
  IMPL_OP(Cast).InputsDataDependency({});
  IMPL_OP(Equal).InputsDataDependency({});
  IMPL_OP(NotEqual).InputsDataDependency({});
  IMPL_OP(Greater).InputsDataDependency({});
  IMPL_OP(Maximum).InputsDataDependency({});
  IMPL_OP(Minimum).InputsDataDependency({});
  IMPL_OP(LogicalAnd).InputsDataDependency({});
  IMPL_OP(LogicalOr).InputsDataDependency({});
  IMPL_OP(LogicalNot).InputsDataDependency({});
  IMPL_OP(Div).InputsDataDependency({});
  IMPL_OP(Neg).InputsDataDependency({});
  IMPL_OP(Sqrt).InputsDataDependency({});
  IMPL_OP(Rsqrt).InputsDataDependency({});
  IMPL_OP(Pow).InputsDataDependency({});
  IMPL_OP(ZerosLike).InputsDataDependency({});
  IMPL_OP(Slice).InputsDataDependency({1, 2});
  IMPL_OP(Split).InputsDataDependency({0});
  IMPL_OP(ConcatV2D).InputsDataDependency({});
  IMPL_OP(ConcatV2).InputsDataDependency({1});
  IMPL_OP(Range).InputsDataDependency({0, 1, 2});
  IMPL_OP(Fill).InputsDataDependency({0});
  IMPL_OP(SplitV).InputsDataDependency({1, 2});
  IMPL_OP(Select).InputsDataDependency({});
  IMPL_OP(Tile).InputsDataDependency({1});
  IMPL_OP(TileD).InputsDataDependency({});
  IMPL_OP(Transpose).InputsDataDependency({1});
  IMPL_OP(TransposeD).InputsDataDependency({1});
  IMPL_OP(Reshape).InputsDataDependency({1});
  IMPL_OP(Squeeze).InputsDataDependency({});
  IMPL_OP(Unsqueeze).InputsDataDependency({});
  IMPL_OP(GatherV2).InputsDataDependency({2});
  IMPL_OP(Pack).InputsDataDependency({});
  IMPL_OP(Unpack).InputsDataDependency({}).PrivateAttr("axis", static_cast<int64_t>(0));
  IMPL_OP(LessEqual).InputsDataDependency({});
  IMPL_OP(ExpandDims).InputsDataDependency({1});
  IMPL_OP(Pad).InputsDataDependency({1});
  IMPL_OP(StridedSlice).InputsDataDependency({1, 2, 3});
  IMPL_OP(BatchMatMulV2).InputsDataDependency({});
  IMPL_OP(Sigmoid).InputsDataDependency({});
  IMPL_OP(foo1).InferShape(nullptr);
  IMPL_OP(BroadcastTo).InputsDataDependency({1});
  IMPL_OP(Repeat).InputsDataDependency({1});
}
}  // namespace ge
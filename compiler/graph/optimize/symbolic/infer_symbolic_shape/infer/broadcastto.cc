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
#include "register/op_impl_registry.h"
#include "graph/utils/type_utils.h"
#include "register/op_impl_register_v2_impl.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {
graphStatus InferShape4BroadcastTo(gert::InferSymbolShapeContext *context) {
  auto shape_tensor = context->GetInputSymbolTensor(1);
  GE_UNSUPPORTED_IF_NULL(shape_tensor);
  if (shape_tensor->GetSymbolicValue() == nullptr) {
    GELOGW("Symbol Infer unsupported, reason get symbolic value is nullptr, node %s[%s]", context->GetNodeName(), context->GetNodeType());
    return ge::UNSUPPORTED;
  }
  auto shape = shape_tensor->GetSymbolicValue();
  GE_ASSERT_NOTNULL(shape);
  auto shape_size = shape->size();
  auto in_shape = context->GetInputSymbolShape(0);
  GE_ASSERT_NOTNULL(in_shape);
  auto in_dims_num = in_shape->GetDimNum();
  GE_ASSERT_TRUE(shape_size >= in_dims_num, "tensor shape size %zu should greater than or equal input shape dim"
                 " num %zu.", shape_size, in_dims_num);
  auto diff = shape_size - in_dims_num;
  for (size_t i = 0UL; i < shape_size; i++) {
    if (i < diff) {
      continue;
    }
    GE_ASSERT_TRUE(EXPECT_SYMBOL_OR(sym::Eq(shape->at(i), in_shape->GetDim(i - diff)),
                                    sym::Eq(in_shape->GetDim(i - diff), Symbol(1))));
  }
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  out_shape->MutableDims() = *shape;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(BroadcastTo).InferSymbolShape(InferShape4BroadcastTo);
}  // namespace
}  // namespace ge
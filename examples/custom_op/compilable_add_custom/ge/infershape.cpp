/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/range.h"
#include "graph/operator_reg.h"

namespace ge {
graphStatus AddCustomShapeFn(gert::InferShapeContext *ctx) {
  const gert::Shape *x1_shape = ctx->GetInputShape(0);
  gert::Shape *y1_shape = ctx->GetOutputShape(0);
  *y1_shape = *x1_shape;
  return GRAPH_SUCCESS;
}
graphStatus AddCustomInferDataTypeFn(gert::InferDataTypeContext *ctx) {
  const auto inputDataType = ctx->GetInputDataType(0);
  ctx->SetOutputDataType(0, inputDataType);
  return GRAPH_SUCCESS;
}
graphStatus AddCustomInferShapeRange(gert::InferShapeRangeContext *ctx) {
  (void)ctx;
  return GRAPH_SUCCESS;
}

REG_OP(AddCustom)
    .INPUT(x1, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_INT16, DT_INT8, DT_UINT8, DT_DOUBLE,
                           DT_COMPLEX128, DT_COMPLEX64, DT_STRING}))
    .INPUT(x2, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_INT16, DT_INT8, DT_UINT8, DT_DOUBLE,
                           DT_COMPLEX128, DT_COMPLEX64, DT_STRING}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_INT32, DT_INT64, DT_FLOAT16, DT_INT16, DT_INT8, DT_UINT8, DT_DOUBLE,
                           DT_COMPLEX128, DT_COMPLEX64, DT_STRING}))
    .OP_END_FACTORY_REG(AddCustom);

IMPL_OP_INFERSHAPE(AddCustom)
    .InferShape(AddCustomShapeFn)
    .InferDataType(AddCustomInferDataTypeFn)
    .InferShapeRange(AddCustomInferShapeRange);
}  // namespace ge

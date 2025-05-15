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
#include "register/op_impl_register_v2_impl.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_utils.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {
graphStatus InferShape4ApplyAdagradD(gert::InferSymbolShapeContext *context) {
  auto var_shape = context->GetInputSymbolShape(0);
  GE_ASSERT_NOTNULL(var_shape);
  auto accum_shape = context->GetInputSymbolShape(1);
  GE_ASSERT_NOTNULL(accum_shape);

  auto varout_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(varout_shape);
  auto accumout_shape = context->GetOutputSymbolShape(1);
  GE_ASSERT_NOTNULL(accumout_shape);

  *varout_shape = *var_shape;
  *accumout_shape = *accum_shape;
  return ge::GRAPH_SUCCESS;
}


IMPL_OP_INFER_SYMBOL_SHAPE(ApplyAdagradD).InferSymbolShape(InferShape4ApplyAdagradD);
}
} // namespace ge
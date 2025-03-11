/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "common/plugin/ge_util.h"
#include "common/ge_common/util.h"
#include "framework/common/types.h"
#include "common/checker.h"
#include "inc/common/util/mem_utils.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_utils.h"
#include "graph/optimize/symbolic/symbol_compute_context.h"
#include "graph/optimize/symbolic/symbolic_kernel_factory.h"

namespace ge {
constexpr size_t kShapeInputOutputSize = 1U;
static graphStatus ShapeSymbolicKernelCompute(gert::InferSymbolComputeContext *context) {
  GELOGD("Shape Symbolic Kernel in");
  GE_CHECK_NOTNULL(context);
  GE_ASSERT(context->GetComputeNodeInputNum() == kShapeInputOutputSize);
  GE_ASSERT(context->GetComputeNodeOutputNum() == kShapeInputOutputSize);

  const auto dims = context->GetInputSymbolTensor(0U)->GetOriginSymbolShape();
  auto symbolic_tensor = context->GetOutputSymbolTensor(0U);

  auto symbolic_value_unique = ge::MakeUnique<std::vector<ge::Expression> >(dims.GetDims());
  if (symbolic_value_unique != nullptr) {
    symbolic_tensor->SetSymbolicValue(std::move(symbolic_value_unique));
  }
  symbolic_tensor->MutableOriginSymbolShape().MutableDims() = {ge::Symbol(dims.GetDimNum())};

  GELOGD("%s[%s] kernel success, output ori shape: %s, output value %s", context->GetNodeName(), context->GetNodeType(),
         SymbolicInfoUtils::VectorExpressionToStr(symbolic_tensor->GetOriginSymbolShape().GetDims()).c_str(),
         SymbolicInfoUtils::VectorExpressionToStr(*symbolic_tensor->GetSymbolicValue()).c_str());
  return SUCCESS;
}
REGISTER_SYMBOLIC_KERNEL(Shape, ShapeSymbolicKernelCompute);
}  // namespace ge

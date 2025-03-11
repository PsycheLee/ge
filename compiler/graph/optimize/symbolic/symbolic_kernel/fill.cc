/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "common/plugin/ge_util.h"
#include "framework/common/types.h"
#include "inc/common/util/mem_utils.h"
#include "common/checker.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_utils.h"
#include "graph/optimize/symbolic/symbol_compute_context.h"
#include "graph/optimize/symbolic/symbolic_kernel_factory.h"

namespace ge {
namespace {
constexpr size_t kDimsInputIndex = 0UL;
constexpr size_t kValueInputIndex = 1UL;
constexpr size_t kOutputIndex = 0UL;
constexpr size_t kMaxSupportDim = 8UL;
}  // namespace

static graphStatus FillSymbolicKernelCompute(gert::InferSymbolComputeContext *context) {
  GELOGD("Fill Symbolic Kernel in");
  GE_ASSERT_NOTNULL(context);

  // 获取dim的值
  const auto dim_input_shape = context->GetInputSymbolShape(kDimsInputIndex);
  if (dim_input_shape->GetDimNum() != 1) {
    return UNSUPPORTED;
  }

  auto dims_symbols = context->GetInputSymbolTensor(kDimsInputIndex)->GetSymbolicValue();
  if (dims_symbols->size() > kMaxSupportDim) {
    return UNSUPPORTED;
  }

  auto symbolic_tensor = context->GetOutputSymbolTensor(kOutputIndex);
  symbolic_tensor->MutableOriginSymbolShape().MutableDims() = *dims_symbols;
  // 获取value个数
  int64_t element_num = 1L;
  for (const auto &dim_sym : *dims_symbols) {
    int64_t dim_value = 0L;
    GE_ASSERT_TRUE(dim_sym.GetConstValue(dim_value));
    element_num *= dim_value;
  }
  GELOGD("Node: %s value element: %lld", context->GetNodeName(), element_num);

  // 获取value的值
  auto value_symbols = context->GetInputSymbolTensor(kValueInputIndex)->GetSymbolicValue();
  GE_ASSERT_NOTNULL(value_symbols);
  GE_ASSERT_TRUE(value_symbols->size() == 1UL,
                 "Value of input: %zu of node: %s should only have one element, but get: %zu", kValueInputIndex,
                 context->GetNodeName(), value_symbols->size());
  auto symbol_value = std::vector<Expression>(element_num, value_symbols->front());
  auto symbol_value_unique = ge::MakeUnique<std::vector<ge::Expression> >(symbol_value);
  if (symbol_value_unique != nullptr) {
    symbolic_tensor->SetSymbolicValue(std::move(symbol_value_unique));
  }
  GELOGD("%s[%s] kernel success, output ori shape: %s, output value %s", context->GetNodeName(), context->GetNodeType(),
         SymbolicInfoUtils::VectorExpressionToStr(symbolic_tensor->GetOriginSymbolShape().GetDims()).c_str(),
         SymbolicInfoUtils::VectorExpressionToStr(*symbolic_tensor->GetSymbolicValue()).c_str());
  return SUCCESS;
}
REGISTER_SYMBOLIC_KERNEL(Fill, FillSymbolicKernelCompute);
}  // namespace ge

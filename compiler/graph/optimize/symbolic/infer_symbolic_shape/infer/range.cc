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
constexpr size_t kMatmulDimNum = 2U;
constexpr size_t kZero = 0U;
constexpr size_t kOne = 1U;
/**
 * Range 算子的符号化shape推导
 * 【算子功能】按照指定的步长(delta)，在给定的数据范围[start, limit)内，生成一组数字序列。
 * 【算子约束】
 *      1. 起点(start)允许为空，默认值为0
 *      2. 终点(limit)允许为空，默认值等于start
 *      3. 步长(delta)允许为空，默认值为1
 * 【推导逻辑】
 *      1. 三个输入均为数据依赖，若参数为空，则按照算子约束设置默认值；若每个参数有多个元素，则只取第0个元素。
 *      2. 计算取值范围: range = limit - start
 *      3. 计算取值个数: range_num = CEIL(range / delta)  -- 范围除以步长并下取整，因为取值范围不包含limit
 */
graphStatus InferShape4Range(gert::InferSymbolShapeContext *context) {
  auto start_tensor = context->GetInputSymbolTensor(0);
  GE_ASSERT_NOTNULL(start_tensor);
  auto limit_tensor = context->GetInputSymbolTensor(1);
  GE_ASSERT_NOTNULL(limit_tensor);
  auto delta_tensor = context->GetInputSymbolTensor(2);
  GE_ASSERT_NOTNULL(delta_tensor);
  auto out_shape = context->GetOutputSymbolShape(0);
  GE_ASSERT_NOTNULL(out_shape);
  Expression start{Symbol(0)};
  if (start_tensor->GetSymbolicValue() != nullptr && !start_tensor->GetSymbolicValue()->empty()) {
    start = start_tensor->GetSymbolicValue()->at(0);
  }
  Expression limit = start;
  if (limit_tensor->GetSymbolicValue() != nullptr && !limit_tensor->GetSymbolicValue()->empty()) {
    limit = limit_tensor->GetSymbolicValue()->at(0);
  }
  Expression delta{Symbol(1)};
  if (delta_tensor->GetSymbolicValue() != nullptr && !delta_tensor->GetSymbolicValue()->empty()) {
    delta = delta_tensor->GetSymbolicValue()->at(0);
  }
  // todo 增加guard delta需要>0
  GE_ASSERT(delta != 0, "Range not support delta is 0");
  auto range_length = sym::Abs(limit - start);
  auto range_num = sym::Ceiling(range_length / delta);
  out_shape->Clear();
  out_shape->AppendDim(range_num);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE(Range).InferSymbolShape(InferShape4Range);
}  // namespace
}  // namespace ge
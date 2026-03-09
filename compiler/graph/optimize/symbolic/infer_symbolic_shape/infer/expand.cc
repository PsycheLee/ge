/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/utils/type_utils.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

namespace ge {
namespace {

/**
 * Expand算子 算子的符号化shape推导
 * 【算子功能】将输入的InputShape扩展成目标TargetShape
 * 【算子约束】
 *      1. 输入shape的维度要小于等于目标shape的维度
 *      2. Expand算子形状变换严格遵循广播规则，从后向前对齐，对应维度必须相等或为1
 *      举例：输入InputShape = [1, 1, 3, 4]，TargetShape = [2, 1, 3, 4], 输出OutputShape = [2, 1, 3, 4]
 * 【推导逻辑】
 *      1. 校验输入shape的维度要小于等于目标shape的维度
 *      2. 从后向前广播校验，对应维度必须相等或为1
 */
graphStatus InferShape4Expand(gert::InferSymbolShapeContext *context) {
    auto input_shape = context->GetInputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(input_shape);
    auto target_shape = context->GetInputSymbolShape(1);
    GE_UNSUPPORTED_IF_NULL(target_shape);
    auto output_shape = context->GetOutputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(output_shape);

    // 校验输入shape的维度要小于等于目标shape的维度
    int64_t input_dim = input_shape->GetDimNum();
    int64_t target_dim = target_shape->GetDimNum();
    if (input_dim > target_dim) {
        GELOGE(PARAM_INVALID, "Expand input shape dim %d must be less than or equal to target shape dim %d", input_dim, target_dim);
        return GRAPH_FAILED;
    }

    // 计算维度差
    int64_t dim_diff = target_dim - input_dim;

    // 从后向前广播校验，对应维度必须相等或为1
    for (int64_t i = 0; i < target_dim; ++i) {
        int64_t input_idx = i - dim_diff;

        auto target_dim_expr = target_shape->GetDim(i);
        ge::Expression input_dim_expr;

        // 如果 input_idx < 0，说明 Input 在该位置隐式为 1 (Symbol(1))
        if (input_idx >= 0) {
            input_dim_expr = input_shape->GetDim(input_idx);
        } else {
            input_dim_expr = Symbol(1);
        }

        // 动态shape检查
        if (!input_dim_expr.IsConstExpr() || !target_dim_expr.IsConstExpr()) {
            GELOGI("Expand dim %ld contains dynamic dimension, defer check to runtime.", input_idx);
            continue;
        }

        if (EXPECT_SYMBOL_EQ(target_dim_expr, input_dim_expr)) {
            GELOGI("Symbol input[%ld]: %s is equal to target[%ld]: %s, no need to expand.",
                    input_idx, input_dim_expr.Serialize().get(), input_idx, target_dim_expr.Serialize().get());
            continue;
        } else if (EXPECT_SYMBOL_EQ(input_dim_expr, Symbol(1))) {
            GELOGI("Symbol input[%ld]: %s is equal to symbol(1), expand to target[%ld]: %s,",
                    input_idx, input_dim_expr.Serialize().get(), input_idx, target_dim_expr.Serialize().get());
            continue;
        } else {
            GELOGE(PARAM_INVALID,  "Symbol input[%ld]: %s cannot expand to target[%ld]: %s. "
                   "Rule: Input must be equal to Target or Input must be 1.", 
                   input_idx, input_dim_expr.Serialize().get(), input_idx, target_dim_expr.Serialize().get());
            return GRAPH_FAILED;
        }
    }

    // 设置输出shape的维度值
    GELOGI("Expand output_shape before: %s", output_shape->Serialize().get());
    GELOGI("Expand target_shape: %s", target_shape->Serialize().get());
    *output_shape = *target_shape;
    GELOGI("Expand output_shape after: %s", output_shape->Serialize().get());

    return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(Expand).InferSymbolShape(InferShape4Expand);
}
}
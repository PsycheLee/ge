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

    output_shape->MutableDims().clear();
    int64_t input_dim = input_shape->GetDimNum();
    int64_t target_dim = target_shape->GetDimNum();
    int64_t diff = abs(target_dim - input_dim);

    if (target_dim < input_dim) {
        for (int64_t i = 0; i < diff; ++i) {
            output_shape->MutableDims().emplace_back(input_shape->GetDim(i));
        }
        for (int64_t i = diff; i < input_dim; i++) {
            const ge::Expression input_dim_val = input_shape->GetDim(i);
            const ge::Expression target_dim_val = target_shape->GetDim(i - diff);
            if (EXPECT_SYMBOL_EQ(input_dim_val, target_dim_val)) {
                output_shape->MutableDims().emplace_back(target_dim_val);
            } else if (EXPECT_SYMBOL_EQ(input_dim_val, Symbol(1))) {
                output_shape->MutableDims().emplace_back(target_dim_val);
            } else {
                GE_LOGE("can not expand input_shape[%ld]:%s to target_shape[%ld]: %s",
                    i,  input_shape->GetDim(i).Serialize().get(),
                    i - diff, target_shape->GetDim(i - diff).Serialize().get());
                return GRAPH_FAILED;
            }
        }
    } else {
        for (int64_t i = 0; i < diff; ++i) {
            output_shape->MutableDims().emplace_back(target_shape->GetDim(i));
        }

        for (int64_t i = diff; i < target_dim; i++) {
            const ge::Expression input_dim_val = input_shape->GetDim(i - diff);
            const ge::Expression target_dim_val = target_shape->GetDim(i);
            if (EXPECT_SYMBOL_EQ(input_dim_val, target_dim_val)) {
                output_shape->MutableDims().emplace_back(target_dim_val);
            } else if (EXPECT_SYMBOL_EQ(input_dim_val, Symbol(1))) {
                output_shape->MutableDims().emplace_back(target_dim_val);
            } else {
                GE_LOGE("can not expand input_shape[%ld]:%s to target_shape[%ld]: %s",
                    i - diff, input_shape->GetDim(i - diff).Serialize().get(),
                    i, target_shape->GetDim(i).Serialize().get());
                return GRAPH_FAILED;
            }
        }
    }

    int64_t outdim = output_shape->GetDimNum();
    for (int64_t i = 0; i < outdim; i++) {
        GELOGI("Expand Symbol ouput[%ld]: %s. ", i, output_shape->GetDim(i).Serialize().get());
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(Expand).InferSymbolShape(InferShape4Expand);
}
}
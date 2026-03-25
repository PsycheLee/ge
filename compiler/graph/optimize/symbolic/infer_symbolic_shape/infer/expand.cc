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
graphStatus ExpandShapeInference(const gert::SymbolShape *input_shape,
                                 const gert::SymbolTensor *target_tensor,
                                 gert::SymbolShape *output_shape) {
    int64_t input_dim = input_shape->GetDimNum();
    int64_t target_dim = target_tensor->GetOriginSymbolShape().GetSymbolShapeSize();
    int64_t diff = abs(target_dim - input_dim);

    GE_ASSERT_TRUE(target_dim >= input_dim, "[InferSymbolShape4Expand], target dim %d is less than input dim %d", target_dim, input_dim);

    if (target_dim < input_dim) {
        for (int64_t i = 0; i < diff; ++i) {
            output_shape->MutableDims().emplace_back(input_shape->GetDim(i));
        }
        for (int64_t i = diff; i < input_dim; i++) {
            auto dim = target_tensor->GetOriginSymbolShape().GetOriginSymbolicValue().at(i - diff);
            if (dim == 0) {
                output_shape->MutableDims().emplace_back(Symbol(dim));
                continue;
            }

            GE_ASSERT_TRUE(EXPECT_SYMBOL_NE(input_shape->GetDim(i), Symbol(dim)) &&
                EXPECT_SYMBOL_NE(input_shape->GetDim(i), Symbol(1)) && 
                EXPECT_SYMBOL_NE(Symbol(dim), Symbol(1)),
                "[InferSymbolShape4Expand], input dims cannot exand to target's dim, when input dim is %s, target dim is %s",
                input_shape->GetDim(i).Serialize().get(), Symbol(dim).Serialize().get());
            
            if (EXPECT_SYMBOL_GT(input_shape->GetDim(i), Symbol(dim))) {
                output_shape->MutableDims().emplace_back(input_shape->GetDim(i));
            } else {
                output_shape->MutableDims().emplace_back(Symbol(dim));
            }
        }
    } else {
        for (int64_t i = 0; i < diff; ++i) {
            output_shape->MutableDims().emplace_back(Symbol(target_tensor->GetOriginSymbolShape().GetOriginSymbolicValue().at(i)));
        }

        for (int64_t i = diff; i < target_dim; i++) {
            auto dim = target_tensor->GetOriginSymbolShape().GetOriginSymbolicValue().at(i);
            if (dim == 0) {
                output_shape->MutableDims().emplace_back(Symbol(dim));
                continue;
            }
            GE_ASSERT_TRUE(EXPECT_SYMBOL_NE(input_shape->GetDim(i -diff), Symbol(dim)) &&
                EXPECT_SYMBOL_NE(input_shape->GetDim(i -diff), Symbol(1)) && 
                EXPECT_SYMBOL_NE(Symbol(dim), Symbol(1)),
                "[InferSymbolShape4Expand], input dims cannot exand to target's dim, when input dim is %s, target dim is %s",
                input_shape->GetDim(i -diff).Serialize().get(), Symbol(dim).Serialize().get());
                
            if (EXPECT_SYMBOL_GT(input_shape->GetDim(i -diff), Symbol(dim))) {
                output_shape->MutableDims().emplace_back(input_shape->GetDim(i -diff));
            } else {
                output_shape->MutableDims().emplace_back(Symbol(dim));
            }
        }
    }
    return GRAPH_SUCCESS;
}

graphStatus InferShape4Expand(gert::InferSymbolShapeContext *context) {
    auto input_shape = context->GetInputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(input_shape);
    auto target_shape = context->GetInputSymbolTensor(1);
    GE_UNSUPPORTED_IF_NULL(target_shape);
    auto output_shape = context->GetOutputSymbolShape(0);
    GE_ASSERT_NOTNULL(output_shape);

    output_shape->MutableDims().clear();

    auto ret = ExpandShapeInference(input_shape, target_shape, output_shape);
    if (ret != GRAPH_SUCCESS) {
        return ret;
    }

    int64_t output_dim = output_shape->GetDimNum();
    for (int64_t i = 0; i < output_dim; i++) {
        GELOGI("output dim %d is %s", i, output_shape->GetDim(i).Serialize().get());
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(Expand).InferSymbolShape(InferShape4Expand);
}

}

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

graphStatus ExpandDimValidateAndAppend(const ge::Expression& input_dim_val, const ge::Expression& target_dim_val,
                                        gert::SymbolShape* output_shape) {
    if (EXPECT_SYMBOL_EQ(input_dim_val, target_dim_val)) {
        output_shape->MutableDims().emplace_back(target_dim_val);
    } else if (EXPECT_SYMBOL_EQ(input_dim_val, Symbol(1))) {
        output_shape->MutableDims().emplace_back(target_dim_val);
    } else {
        GE_LOGE("can not expand input_dim_val:%s to target_dim_val: %s",
            input_dim_val.Serialize().get(), target_dim_val.Serialize().get());
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

graphStatus ExpandShapeInference(gert::InferSymbolShapeContext *context,
                                 const gert::SymbolShape *input_shape,
                                 const gert::SymbolShape *target_shape,
                                 gert::SymbolShape *output_shape) {
    int64_t input_dim = input_shape->GetDimNum();
    int64_t target_dim = target_shape->GetDimNum();
    int64_t diff = abs(target_dim - input_dim);

    if (target_dim < input_dim) {
        for (int64_t i = 0; i < diff; ++i) {
            output_shape->MutableDims().emplace_back(input_shape->GetDim(i));
        }
        for (int64_t i = diff; i < input_dim; i++) {
            auto ret = ExpandDimValidateAndAppend(input_shape->GetDim(i), target_shape->GetDim(i - diff), output_shape);
            if (ret != GRAPH_SUCCESS) {
                return ret;
            }
        }
    } else {
        for (int64_t i = 0; i < diff; ++i) {
            output_shape->MutableDims().emplace_back(target_shape->GetDim(i));
        }
        for (int64_t i = diff; i < target_dim; i++) {
            auto ret = ExpandDimValidateAndAppend(input_shape->GetDim(i - diff), target_shape->GetDim(i), output_shape);
            if (ret != GRAPH_SUCCESS) {
                return ret;
            }
        }
    }
    return GRAPH_SUCCESS;
}

graphStatus InferShape4Expand(gert::InferSymbolShapeContext *context) {
    auto input_shape = context->GetInputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(input_shape);
    auto target_shape = context->GetInputSymbolShape(1);
    GE_UNSUPPORTED_IF_NULL(target_shape);
    auto output_shape = context->GetOutputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(output_shape);

    output_shape->MutableDims().clear();

    auto ret = ExpandShapeInference(context, input_shape, target_shape, output_shape);
    if (ret != GRAPH_SUCCESS) {
        return ret;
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
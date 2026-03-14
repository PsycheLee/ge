/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

graphStatus InferShape4Unique(gert::InferSymbolShapeContext *context) {
    auto input_shape = context->GetInputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(input_shape);
    
    auto y_shape = context->GetOutputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(y_shape);
    
    auto idx_shape = context->GetOutputSymbolShape(1);
    GE_UNSUPPORTED_IF_NULL(idx_shape);
    
    y_shape->MutableDims().clear();
    idx_shape->MutableDims().clear();
    
    int64_t input_dim_num = input_shape->GetDimNum();
    
    for (int64_t i = 0; i < input_dim_num; i++) {
        idx_shape->AppendDim(input_shape->GetDim(i));
    }
    
    GELOGI("Unique Symbol output[y]: unknown (1D)");
    int64_t idx_dim_num = idx_shape->GetDimNum();
    for (int64_t i = 0; i < idx_dim_num; i++) {
        GELOGI("Unique Symbol output[idx][%ld]: %s", i, idx_shape->GetDim(i).Serialize().get());
    }
    
    return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(Unique).InferSymbolShape(InferShape4Unique);
}
}

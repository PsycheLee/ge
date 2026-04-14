/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "common/checker.h"
#include "common/types.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"

using namespace ge;

constexpr size_t IDX_X = 0;
constexpr size_t IDX_SIZES = 1;
constexpr size_t IDX_STRIDES = 2;
constexpr size_t IDX_INDICES_START = 3;
constexpr size_t IDX_Y = 0;

static graphStatus CollectIndicesShapes(gert::InferSymbolShapeContext *context, size_t x_dim_num, 
                                         const std::vector<Expression> &sizes_value, 
                                         std::vector<gert::SymbolShape> &indices_shape_list) {
    int64_t indexed_sizes_num = sizes_value.size();
    int indices_idx = IDX_INDICES_START;
    
    for (int64_t i = 0; i < indexed_sizes_num; i++) {
        if (i >= static_cast<int64_t>(x_dim_num)) {
            GELOGW("sizes index %ld out of range for input with %zu dimensions", i, x_dim_num);
            break;
        }
        
        int64_t size_val = 0;
        if (!sizes_value[i].GetConstValue(size_val)) {
            GELOGW("Symbol infer unsupported, sizes contains non-constant value");
            return UNSUPPORTED;
        }
        if (size_val == 1) {
            auto indices_shape = context->GetInputSymbolShape(indices_idx);
            indices_idx++;
            GE_UNSUPPORTED_IF_NULL(indices_shape);
            indices_shape_list.push_back(*indices_shape);
        }
    }
    return GRAPH_SUCCESS;
}

static graphStatus HandleNoIndicesCase(gert::InferSymbolShapeContext *context, 
                                       const gert::SymbolShape &x_shape) {
    auto output_shape = context->GetOutputSymbolShape(IDX_Y);
    GE_ASSERT_NOTNULL(output_shape);
    *output_shape = x_shape;
    return GRAPH_SUCCESS;
}

static graphStatus ComputeBroadcastShape(const std::vector<gert::SymbolShape> &indices_shape_list, 
                                        std::vector<Expression> &broadcast_dims) {
    std::vector<std::vector<Expression>> indices_dims_list;
    for (const auto &shape : indices_shape_list) {
        indices_dims_list.push_back(shape.GetDims());
    }
    
    if (SymbolicInferUtil::Broadcast(indices_dims_list, broadcast_dims) != SUCCESS) {
        GELOGE(GRAPH_FAILED, "Failed to compute broadcast shape. node %s[%s]", context->GetNodeName(), context->GetNodeType());
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static graphStatus ComputeOutputShape(gert::InferSymbolShapeContext *context, 
                               const gert::SymbolShape &x_shape, 
                               const std::vector<Expression> &sizes_value, 
                               const std::vector<Expression> &broadcast_dims) {
    auto output_shape = context->GetOutputSymbolShape(IDX_Y);
    GE_ASSERT_NOTNULL(output_shape);
    output_shape->Clear();
    
    size_t x_dim_num = x_shape.GetDimNum();
    int64_t indexed_sizes_num = sizes_value.size();
    size_t broadcast_dim_idx = 0;
    
    for (size_t i = 0; i < x_dim_num; i++) {
        // Handle case where i is out of bounds for sizes
        if (i >= static_cast<size_t>(indexed_sizes_num)) {
            output_shape->AppendDim(x_shape.GetDim(i));
            continue;
        }
        
        // Handle case where size is not 1
        int64_t size_val = 0;
        if (!sizes_value[i].GetConstValue(size_val) || size_val != 1) {
            output_shape->AppendDim(x_shape.GetDim(i));
            continue;
        }
        
        // Handle case where we have broadcast dimensions
        if (broadcast_dim_idx < broadcast_dims.size()) {
            output_shape->AppendDim(broadcast_dims[broadcast_dim_idx]);
            broadcast_dim_idx++;
        } else {
            output_shape->AppendDim(kSymbolOne);
        }
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferShape4Index(gert::InferSymbolShapeContext *context) {
    GELOGD("index symbol infershape is begin");
    
    // Get input x shape
    auto x_shape = context->GetInputSymbolShape(IDX_X);
    GE_UNSUPPORTED_IF_NULL(x_shape);
    size_t x_dim_num = x_shape->GetDimNum();
    
    // Get sizes input
    auto sizes_tensor = context->GetInputSymbolTensor(IDX_SIZES);
    GE_UNSUPPORTED_IF_NULL(sizes_tensor);
    auto sizes_value = sizes_tensor->GetSymbolicValue();
    GE_UNSUPPORTED_IF_NULL(sizes_value);
    
    // Collect indices shapes
    std::vector<gert::SymbolShape> indices_shape_list;
    if (CollectIndicesShapes(context, x_dim_num, *sizes_value, indices_shape_list) != GRAPH_SUCCESS) {
        GELOGE(GRAPH_FAILED, "Failed to collect indices shapes. node %s[%s]", context->GetNodeName(), context->GetNodeType());
        return GRAPH_FAILED;
    }
    
    // No indices, output shape is same as input shape
    if (indices_shape_list.empty()) {
        if (HandleNoIndicesCase(context, *x_shape) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
        GELOGD("index symbol infershape is end. node %s[%s]", context->GetNodeName(), context->GetNodeType());
        return GRAPH_SUCCESS;
    }
    
    // Compute broadcast shape
    std::vector<Expression> broadcast_dims;
    if (ComputeBroadcastShape(indices_shape_list, broadcast_dims) != GRAPH_SUCCESS) {
        GELOGE(GRAPH_FAILED, "Failed to compute broadcast shape. node %s[%s]", context->GetNodeName(), context->GetNodeType());
        return GRAPH_FAILED;
    }
    
    // Compute output shape
    ComputeOutputShape(context, *x_shape, *sizes_value, broadcast_dims);
    
    GELOGD("index symbol infershape is end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(Index).InferSymbolShape(InferShape4Index);
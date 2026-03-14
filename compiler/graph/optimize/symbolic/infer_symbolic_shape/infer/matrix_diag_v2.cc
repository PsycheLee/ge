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

/**
 * MatrixDiagV2算子的符号化shape推导
 * 
 * 【算子功能】根据对角线元素构造矩阵
 * 【输入】
 *   - diagonal: 对角线元素tensor
 *   - k: 对角线索引，可以是标量或向量
 *   - num_rows: 输出矩阵的行数
 *   - num_cols: 输出矩阵的列数
 *   - padding_value: 填充值
 * 
 * 【输出】构造的矩阵tensor
 * 
 * 【推导逻辑】
 *   1. 单对角线情况 (lower_diag_index == upper_diag_index):
 *      - 输出shape = [batch_dims, num_rows, num_cols]
 *      - 其中batch_dims是diagonal除最后一维外的所有维度
 *   
 *   2. 多对角线情况 (lower_diag_index < upper_diag_index):
 *      - 输出shape = [batch_dims[:-2], num_rows, num_cols]
 *      - 其中batch_dims[:-2]是diagonal除最后两维外的所有维度
 *      - diagonal倒数第二维必须等于对角线数量
 * 
 * 【示例】
 *   示例1: 单对角线
 *     diagonal: [3, 4], k: 0, num_rows: 5, num_cols: 6
 *     输出: [3, 5, 6]
 *   
 *   示例2: 多对角线
 *     diagonal: [3, 3, 4], k: [-1, 1], num_rows: 7, num_cols: 8
 *     输出: [3, 7, 8]
 */
graphStatus InferShape4MatrixDiagV2(gert::InferSymbolShapeContext *context) {
    // ========== 1. 获取输入输出shape ==========
    auto diagonal_shape = context->GetInputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(diagonal_shape);
    auto k_shape = context->GetInputSymbolShape(1);
    GE_UNSUPPORTED_IF_NULL(k_shape);
    auto k_tensor = context->GetInputSymbolTensor(1);
    GE_UNSUPPORTED_IF_NULL(k_tensor);
    auto num_rows_shape = context->GetInputSymbolShape(2);
    GE_UNSUPPORTED_IF_NULL(num_rows_shape);
    auto num_rows_tensor = context->GetInputSymbolTensor(2);
    GE_UNSUPPORTED_IF_NULL(num_rows_tensor);
    auto num_cols_shape = context->GetInputSymbolShape(3);
    GE_UNSUPPORTED_IF_NULL(num_cols_shape);
    auto num_cols_tensor = context->GetInputSymbolTensor(3);
    GE_UNSUPPORTED_IF_NULL(num_cols_tensor);
    auto padding_value_shape = context->GetInputSymbolShape(4);
    GE_UNSUPPORTED_IF_NULL(padding_value_shape);
    auto output_shape = context->GetOutputSymbolShape(0);
    GE_UNSUPPORTED_IF_NULL(output_shape);
    output_shape->MutableDims().clear();

    // ========== 2. 验证输入shape的合法性 ==========
    
    // diagonal至少1维
    if (diagonal_shape->GetDimNum() < 1) {
        GELOGE(UNSUPPORTED, "[InInferShape4MatrixDiagV2] diagonal_shape is invalid, dim should be at least 1");
        return UNSUPPORTED;
    }

    // k最多1维（标量或1维向量）
    if (k_shape->GetDimNum() > 1) {
        GELOGE(UNSUPPORTED, "[InferShape4MatrixDiagV2] k_shape is invalid, dim should be at most 1");
        return UNSUPPORTED;
    }

    // ========== 3. 提取k的值，计算lower_diag_index和upper_diag_index ==========
    
    auto k_value = k_tensor->GetSymbolicValue();
    GE_UNSUPPORTED_IF_NULL(k_value);

    int32_t lower_diag_index = 0;
    int32_t upper_diag_index = 0;
    int32_t num_elements = k_value->size();
    
    // k必须是1个或2个元素
    if (num_elements < 1 || num_elements > 2) {
        GELOGE(UNSUPPORTED, "[InferShape4MatrixDiagV2] input[k] must be scalar or a vector with one or two elements");
        return UNSUPPORTED;
    }
    
    // 提取lower_diag_index（总是第一个元素）
    if (!k_value->at(0).GetConstValue<int32_t>(lower_diag_index)) {
        GELOGE(UNSUPPORTED, "[InferShape4MatrixDiagV2] failed to get const int from k_value[0]");
        return UNSUPPORTED;
    }
    
    // 如果只有1个元素，则upper_diag_index等于lower_diag_index
    // 如果有2个元素，则upper_diag_index取第二个元素
    if (num_elements == 1) {
        upper_diag_index = lower_diag_index;
    } else {
        if (!k_value->at(1).GetConstValue<int32_t>(upper_diag_index)) {
            GELOGE(UNSUPPORTED, "[InferShape4MatrixDiagV2] failed to get const int from k_value[1]");
            return UNSUPPORTED;
        }
    }

    // 验证lower_diag_index <= upper_diag_index
    if (lower_diag_index > upper_diag_index) {
        GELOGE(UNSUPPORTED, "[InferShape4MatrixDiagV2] lower_diag_index must not be greater than upper_diag_index");
        return UNSUPPORTED;
    }

    // ========== 4. 多对角线情况下验证对角线数量 ==========
    
    auto diagonal_dims = diagonal_shape->GetDims();
    const size_t diagonal_rank = diagonal_shape->GetDimNum();
    static constexpr size_t diagonal_rank_min = 2;
    
    // 如果是多对角线情况（lower_diag_index < upper_diag_index）
    if (lower_diag_index < upper_diag_index) {
        // diagonal至少2维（因为需要存储多个对角线）
        if (diagonal_rank < diagonal_rank_min) {
            GELOGE(UNSUPPORTED, "[InferShape4MatrixDiagV2] diagonal_shape is invalid, dim should be at least 2");
            return UNSUPPORTED;
        }
        
        // diagonal倒数第二维是"对角线数量"
        // 例如：diagonal shape [batch, num_diags, max_diag_len]
        // num_diags必须等于 upper_diag_index - lower_diag_index + 1
        auto num_diags = diagonal_dims[diagonal_rank - 2];
        auto expected_num_diags = Symbol(upper_diag_index - lower_diag_index + 1);
        
        if (!EXPECT_SYMBOL_EQ(num_diags, expected_num_diags)) {
            GELOGE(GRAPH_PARAM_INVALID, "[InferShape4MatrixDiagV2] num_diags%s does not match expected_num_diags %s", num_diags.Serialize().get(), expected_num_diags.Serialize().get());
            return GRAPH_PARAM_INVALID;
        }
    }

    // ========== 5. 计算min_num_rows和min_num_cols ==========
    
    // max_diag_len是对角线的最大长度（diagonal的最后一维）
    auto max_diag_len = diagonal_dims[diagonal_rank - 1];
    
    // min_num_rows: 输出矩阵的最小行数
    auto min_num_rows = max_diag_len - Symbol(std::min(lower_diag_index, 0));
    
    // min_num_cols: 输出矩阵的最小列数
    auto min_num_cols = max_diag_len + Symbol(std::max(upper_diag_index, 0));

    GELOGI("max_diag_len %s, min_num_rows %s, min_num_cols %s", max_diag_len.Serialize().get(), min_num_rows.Serialize().get(), min_num_cols.Serialize().get());

    // ========== 7. 处理num_rows和num_cols为-1的情况 ==========
    
    // num_rows、num_cols、padding_value的symbolic value必须有效
    auto num_rows_value = num_rows_tensor->GetSymbolicValue();
    auto num_cols_value = num_cols_tensor->GetSymbolicValue();
    Expression num_rows;
    Expression num_cols;

    if (num_rows_value != nullptr) {
        num_rows = num_rows_value->at(0);
    }
    if (num_cols_value != nullptr) {
        num_cols = num_cols_value->at(0);
    }

    // 提取num_rows和num_cols的值
    if (num_rows_value == nullptr && num_cols_value == nullptr) {
        num_rows = ge::sym::Max(min_num_rows, min_num_cols);
        num_cols = num_rows;  // 创建方阵
    } 
    if (num_rows_value == nullptr) {
        num_rows = min_num_cols;
    } else if (EXPECT_SYMBOL_LT(num_rows, min_num_rows)) {
        GELOGE(GRAPH_PARAM_INVALID, "[InferShape4MatrixDiagV2] num_rows%s is invalid, it must be greater than or equal to min_num_rows %s", num_rows.Serialize().get(), min_num_rows.Serialize().get());
        return GRAPH_PARAM_INVALID;
    }
    
    if (num_cols_value == nullptr) {
        num_cols = min_num_cols;
    } else if (EXPECT_SYMBOL_LT(num_cols, min_num_cols)) {
        GELOGE(GRAPH_PARAM_INVALID, "[InferShape4MatrixDiagV2] num_cols%s is invalid, it must be greater than or equal to min_num_cols %s", num_cols.Serialize().get(), min_num_cols.Serialize().get());
        return GRAPH_PARAM_INVALID;
    }


    // 如果num_rows是0，使用推导值min_num_rows
    if (EXPECT_SYMBOL_LE(num_rows, Symbol(0))) {
        num_rows = min_num_rows;
        GELOGI("num_rows is <= 0, use min_num_rows %s", min_num_rows.Serialize().get());
    } else if (EXPECT_SYMBOL_LT(num_rows, min_num_rows)) {
        // 如果num_rows小于最小值，报错
        GELOGE(GRAPH_PARAM_INVALID, "[InferShape4MatrixDiagV2] num_rows%s is invalid, it must be greater than or equal to min_num_rows %s", num_rows.Serialize().get(), min_num_rows.Serialize().get());
        return GRAPH_PARAM_INVALID;
    }

    // 如果num_cols是0，使用推导值min_num_cols
    if (EXPECT_SYMBOL_LE(num_cols, Symbol(0))) {
        num_cols = min_num_cols;
        GELOGI("num_cols is <= 0, use min_num_cols %s", min_num_cols.Serialize().get());
    } else if (EXPECT_SYMBOL_LT(num_cols, min_num_cols)) {
        // 如果num_cols小于最小值，报错
        GELOGE(GRAPH_PARAM_INVALID, "[InferShape4MatrixDiagV2] num_cols%s is invalid, it must be greater than or equal to min_num_cols %s", num_cols.Serialize().get(), min_num_cols.Serialize().get());
        return GRAPH_PARAM_INVALID;
    }

    // ========== 8. 构建输出shape ==========
    
    // 单对角线情况：输出shape = [batch_dims, num_rows, num_cols]
    // batch_dims是diagonal除最后一维外的所有维度
    if (lower_diag_index == upper_diag_index) {
        // 复制diagonal除最后一维外的所有维度
        for (size_t i = 0; i < diagonal_rank - 1; i++) {
            output_shape->MutableDims().push_back(diagonal_dims[i]);
        }
        // 添加num_rows和num_cols
        output_shape->MutableDims().push_back(num_rows);
        output_shape->MutableDims().push_back(num_cols);
    } else {
        // 多对角线情况：输出shape = [batch_dims[:-2], num_rows, num_cols]
        // batch_dims[:-2]是diagonal除最后两维外的所有维度
        for (size_t i = 0; i < diagonal_rank; i++) {
            if (i == diagonal_rank - 2) {
                // 倒数第二维替换为num_rows
                output_shape->MutableDims().push_back(num_rows);
            } else if (i == diagonal_rank - 1) {
                // 最后一维替换为num_cols
                output_shape->MutableDims().push_back(num_cols);
            } else {
                // 其他维度保持不变
                output_shape->MutableDims().push_back(diagonal_dims[i]);
            }
        }
    }


    int64_t outdim = output_shape->GetDimNum();
    for (int64_t i = 0; i < outdim; i++) {
        GELOGI("matrixdiag Symbol ouput[%ld]: %s. ", i, output_shape->GetDim(i).Serialize().get());
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFER_SYMBOL_SHAPE_INNER(MatrixDiagV2).InferSymbolShape(InferShape4MatrixDiagV2);
}
}

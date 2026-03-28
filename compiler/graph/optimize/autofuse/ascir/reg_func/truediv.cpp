/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "defalut_reg_func.h"

namespace ge {
namespace ascir {
std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTrueDivTmpSize(const ge::AscNode &node) {
    constexpr uint32_t DIV_DOUBLE = 2;
    AscNodeInputs node_inputs = node.inputs;
    AscNodeOutputs node_outputs = node.outputs;

    // 获取输入数据的元素个数
    const auto input_size = GetInputSize(node_inputs);

    // 根据数据类型计算临时buffer大小
    // 对于int32类型：需要临时buffer用于中间结果存储
    // 对于float/half类型：返回默认大小
    auto data_type = node_inputs[0].attr.dtype;
    const auto data_type_size = GetSizeByDataType(data_type);

    if (data_type == ge::DT_INT32) {
        // int32类型：tmp_buf大小需要 >= 2 * size * sizeof(int32_t)
        // 用于原地计算时的数据暂存或中间结果存储
        const Expression total_size = ge::Symbol(data_type_size) * input_size * ge::Symbol(DIV_DOUBLE);
        GELOGD("Node %s[%s] AbsExtend int32 tmp buffer size: %s (input_size: %s, type_size: %d)",
            node.GetTypePtr(), node.GetNamePtr(), total_size.Str().get(),
            input_size.Str().get(), data_type_size);
        return GetTmpBuffer(total_size);
    } else if (data_type == ge::DT_FLOAT16 || data_type == ge::DT_FLOAT) {
        // float/half类型：原生Abs接口直接计算，不需要额外临时buffer
        // 返回默认大小的buffer即可
        GELOGD("Node %s[%s] AbsExtend float/half use default tmp buffer size",
            node.GetTypePtr(), node.GetNamePtr());
        return CalcDefaultTmpSize(node);
    } else {
        // 其他数据类型：返回默认大小
        GELOGW("Node %s[%s] AbsExtend unsupported data type, use default tmp buffer size",
            node.GetTypePtr(), node.GetNamePtr());
        return CalcDefaultTmpSize(node);
    }
}
}  // namespace ascir
}  // namespace ge
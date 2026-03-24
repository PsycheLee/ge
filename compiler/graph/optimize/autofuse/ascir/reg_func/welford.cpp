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

// std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcWelfordUpdateTmpSize(const ge::AscNode &node) {
//     AscNodeInputs node_inputs = node.inputs;

//     // WelfordUpdate接口的输入shape为[rn_len, ab_len]
//     const auto input_size = GetInputSize(node_inputs);

//     // 获取数据类型大小
//     // inputX的数据类型T支持half/float,对应大小为2/4字节
//     // outputMean/outputVariance/inputMean/inputVariance的数据类型U为float,对应大小为4字节
//     auto data_type = node_inputs[0].attr.dtype;
//     const auto data_type_size = GetSizeByDataType(data_type);

//     // 获取输入tensor的shape信息
//     uint32_t input_id = GetNonScalarAxisId(node_inputs);
//     const auto& attr = node_inputs[input_id].attr;

//     // shape为[rn_len, ab_len]，计算total elements
//     uint32_t total_elements = 0;
//     if (!attr.repeats.empty()) {
//         for (const auto& repeat : attr.repeats) {
//         total_elements *= static_cast<uint32_t>(repeat.GetConstInt64());
//         }
//     }

//     // 临时空间计算规则如下:
//     // 对于ab_len <= 64的情况:
//     //   tmp_value = 64 * 2 * sizeof(float)
//     // 对于ab_len > 64的情况:
//     //   tmp_value = (64 + ab_len * 2) * sizeof(float)

//     // 获取ab_len (第二个维度)
//     uint32_t ab_len = total_elements;
//     if (!attr.repeats.empty() && attr.repeats.size() >= 2) {
//         ab_len = static_cast<uint32_t>(attr.repeats[1].GetConstInt64());
//     }

//     constexpr uint32_t welfordupdate_basicblock_unit = 64;
//     constexpr uint32_t mean_variance_type_size = 4; // float类型

//     // 计算临时空间
//     uint32_t tmp_value;
//     if (ab_len <= welfordupdate_basicblock_unit) {
//         tmp_value = welfordupdate_basicblock_unit * 0x2 * mean_variance_type_size;
//     } else {
//         tmp_value = (welfordupdate_basicblock_unit + ab_len * 0x2) * mean_variance_type_size;
//     }

//     const Expression total_size = ge::Symbol(tmp_value);

//     GELOGD("Node %s[%s] WelfordUpdate tmp buffer size: %s (ab_len: %u)",
//             node.GetTypePtr(), node.GetNamePtr(), total_size.Str().get(),
//             ab_len);

//     return GetTmpBuffer(total_size);
// }

// std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcWelfordFinalizeTmpSize(const ge::AscNode &node) {
//     AscNodeInputs node_inputs = node.inputs;

//     // WelfordFinalize接口的输入shape为[ab_len]
//     // 获取输入tensor的shape信息
//     uint32_t input_id = GetNonScalarAxisId(node_inputs);
//     if (input_id == UINT32_MAX) {
//         input_id = 0; // 如果没有非scalar输入，默认使用第一个输入
//     }

//     const auto& attr = node_inputs[input_id].attr;

//     // 获取ab_len (第一个维度)
//     uint32_t ab_len = 0;
//     if (!attr.repeats.empty()) {
//         ab_len = static_cast<uint32_t>(attr.repeats[0].GetConstInt64());
//     }

//     constexpr uint32_t welfordfinalize_basicblock_unit = 64;
//     constexpr uint32_t mean_variance_type_size = 4; // float类型

//     // 计算临时空间
//     uint32_t tmp_value;
//     if (ab_len <= welfordfinalize_basicblock_unit) {
//         tmp_value = welfordfinalize_basicblock_unit * 0x4 * mean_variance_type_size;
//     } else {
//         tmp_value = (welfordfinalize_basicblock_unit * 0x2 + ab_len * 0x2) * mean_variance_type_size;
//     }

//     const Expression total_size = ge::Symbol(tmp_value);

//     GELOGD("Node %s[%s] WelfordFinalize tmp buffer size: %s (ab_len: %u)",
//             node.GetTypePtr(), node.GetNamePtr(), total_size.Str().get(),
//             ab_len);

//     return GetTmpBuffer(total_size);
// }

}  // namespace ascir
}  // namespace ge

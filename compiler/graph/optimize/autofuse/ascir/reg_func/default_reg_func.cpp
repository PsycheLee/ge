/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "defalut_reg_func.h"

#include <cstdint>
#include <algorithm>

namespace ge {
namespace ascir {
constexpr uint32_t DEFAULT_TEMP_BUFFER_SIZE = 8192;

std::vector<std::unique_ptr<ge::TmpBufDesc>> GetTmpBuffer(const Expression &tmp_size)
{
    ge::TmpBufDesc desc = {tmp_size, -1};
    std::vector<std::unique_ptr<ge::TmpBufDesc>> tmp_buf_descs;
    tmp_buf_descs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
    return tmp_buf_descs;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcDefaultTmpSize(const ge::AscNode &node)
{
    GELOGD("Node %s[%s] default temp buffer size: %u", node.GetTypePtr(), node.GetNamePtr(), DEFAULT_TEMP_BUFFER_SIZE);
    return GetTmpBuffer(ge::Symbol(DEFAULT_TEMP_BUFFER_SIZE));
}

Expression GetInputSize(ge::AscNodeInputs &node_inputs)
{
    uint32_t axis_id = UINT32_MAX;
    for (auto vec_axis : node_inputs[0].attr.vectorized_axis) {
        auto pos = std::find(node_inputs[0].attr.axis.begin(), node_inputs[0].attr.axis.end(), vec_axis);
        GE_ASSERT_TRUE(pos != node_inputs[0].attr.axis.end(), "Incorrect axis ID in vectorized_axis");
        axis_id = std::min(axis_id, static_cast<uint32_t>(pos - node_inputs[0].attr.axis.begin()));
    }
    Expression input_size = node_inputs[0].attr.repeats[axis_id] * node_inputs[0].attr.strides[axis_id];
    return input_size;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> GetInputDataSizeTmpBuffer(const ge::AscNode &node)
{
    auto node_inputs = node.inputs;
    GE_ASSERT_TRUE(node_inputs.Size() > 0, "Node %s[%s] inputs size is 0.", node.GetTypePtr(), node.GetNamePtr());
    auto input_size = GetInputSize(node_inputs);
    Expression total_size = ge::Symbol(ge::GetSizeByDataType(node_inputs[0].attr.dtype)) * input_size;
    GELOGD("Node %s[%s] temp buffer size: %s", node.GetTypePtr(), node.GetNamePtr(), total_size.Str().get());
    return GetTmpBuffer(total_size);
}

}
}
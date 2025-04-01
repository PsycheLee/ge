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
#include "ascend_ir.h"

namespace ge {
namespace ascir {
constexpr int32_t BASIC_TMP_SIZE = 8192;

//ZerosLike impl by duplicate api, just duplivate zero to output 
std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcZerosLikeTmpSize(const ge::AscNode &node)
{
    AscNodeInputs node_inputs = node.inputs;
    auto typeSize = Expression(Symbol(GetSizeByDataType(node_inputs[0].attr.dtype)));

    uint64_t axisId = node_inputs[0].attr.vectorized_axis[0];
    Expression inputSize = node_inputs[0].attr.repeats[axisId] * node_inputs[0].attr.strides[axisId];

    Expression minTempSize = sym::Max(typeSize * inputSize, ge::Symbol(BASIC_TMP_SIZE));

    ge::TmpBufDesc desc = {minTempSize, -1};
    std::vector<std::unique_ptr<ge::TmpBufDesc>> tmpBufDescs;
    tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
    return tmpBufDescs;
}
}
}
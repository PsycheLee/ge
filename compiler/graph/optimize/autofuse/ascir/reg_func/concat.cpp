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
#include "ascendc_ir.h"

namespace ge {
namespace ascir {

constexpr int32_t TWO = 2;
constexpr int32_t FOUR = 4;

constexpr int32_t BASIC_TMP_SIZE = 16384;
constexpr int32_t MAX_TMP_SIZE = 65536;

constexpr int32_t TYPESIZEEQ8 = 8;
constexpr int32_t TYPESIZEEQ4 = 4;
constexpr int32_t TYPESIZEEQ2 = 2;
constexpr int32_t TYPESIZEEQ1 = 1;

constexpr int32_t ALIGNSIZE8 = 8;
constexpr int32_t ALIGNSIZE16 = 16;
constexpr int32_t ALIGNSIZE32 = 32;

constexpr int32_t ALIGNPAD_8 = 29;
constexpr int32_t ALIGNPAD_4 = 29;
constexpr int32_t ALIGNPAD_2 = 45;
constexpr int32_t ALIGNPAD_1 = 93;

constexpr int32_t TMPSIZEOF8_4 = 128;
constexpr int32_t TMPSIZEOF2 = 64;
constexpr int32_t TMPSIZEOF1 = 48;

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcConcatTmpSize(const ge::AscNode &node)
{
    std::vector<std::unique_ptr<ge::TmpBufDesc>> tmpBufDescs;
    AscNodeInputs node_inputs = node.inputs;
    AscNodeOutputs node_outputs = node.outputs;
    if (node_inputs.Size() <= 0) {
        return tmpBufDescs;
    }

    bool flag = false; // 是否尾轴合并
    int concatDim = 0;
    for (uint32_t i = 0; i < node_outputs[0].attr.repeats.size(); ++i) {
        if (node_outputs[0].attr.repeats[i] != node_inputs[0].attr.repeats[i] && i != node_outputs[0].attr.repeats.size()-1) {
            flag = true;
            concatDim = i;
        }
    }
    Expression maxAxisSize =ge::Symbol(0);
    if (flag) {
        for (uint32_t i = 1; i < node_inputs.Size(); ++i) {
            Expression axis = node_inputs[i].attr.repeats[concatDim];
            for (uint32_t j = concatDim+1; j < node_inputs[i].attr.repeats.size(); ++j) {
                axis = sym::Mul(axis, node_inputs[i].attr.repeats[j]);
            }
            maxAxisSize = sym::Max(maxAxisSize, axis);
        }
    } else {
        for(uint32_t i = 1; i < node_inputs.Size(); ++i) {
            maxAxisSize = sym::Max(maxAxisSize, node_inputs[i].attr.repeats[node_inputs[i].attr.repeats.size()-1]);
        }
    }
    auto typeSize = Expression(Symbol(GetSizeByDataType(node_inputs[0].attr.dtype)));
    Expression minTempSize = ge::Symbol(0);
    if (typeSize == TYPESIZEEQ8) { 
        minTempSize = (sym::Align(ge::Symbol(FOUR) * maxAxisSize, ALIGNSIZE8) + ge::Symbol(ALIGNPAD_8)) *
            ge::Symbol(TMPSIZEOF8_4);
    } else if (typeSize == TYPESIZEEQ4) {
        minTempSize = (sym::Align(ge::Symbol(TWO) * maxAxisSize, ALIGNSIZE8) + ge::Symbol(ALIGNPAD_4)) *
            ge::Symbol(TMPSIZEOF8_4);
    } else if (typeSize == TYPESIZEEQ2) {
        minTempSize = (sym::Align(ge::Symbol(TWO) * maxAxisSize , ALIGNSIZE16) + ge::Symbol(ALIGNPAD_2)) *
            ge::Symbol(TMPSIZEOF2);
    } else if (typeSize == TYPESIZEEQ1) {
        minTempSize = (sym::Align(ge::Symbol(TWO) * maxAxisSize , ALIGNSIZE32) + ge::Symbol(ALIGNPAD_1)) *
            ge::Symbol(TMPSIZEOF1);
    }
    minTempSize = sym::Max(ge::Symbol(BASIC_TMP_SIZE), minTempSize);
    minTempSize = sym::Min(ge::Symbol(MAX_TMP_SIZE), minTempSize);
    ge::TmpBufDesc desc = {minTempSize, -1};
    tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
    return tmpBufDescs;
}
}
}
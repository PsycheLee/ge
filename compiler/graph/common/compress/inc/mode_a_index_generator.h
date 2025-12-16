/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.You may not use this file except in compliance with the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * @brief mode a index generator file
 *
 * @file mode_a_index_generator.h
 *
 * @version 1.0
 */
#ifndef MODE_A_INDEX_GENERATOR_H
#define MODE_A_INDEX_GENERATOR_H

#include <cstdint>
#include "index_generator.h"

namespace amctcmp {
class ModeAIndexGenerator : public IndexGenerator {
public:
    static const uint16_t ramChannel_ = 2;
    static const uint16_t offsetSize_ = 256;
    static const uint16_t compressInfoDataLenBits_ = 9;
    static const uint16_t compressInfoAlignFlagBits_ = 2;
    static const uint16_t compressInfoModeFlagBits_ = 1;
    static const uint16_t compressInfoSizeBits_ = 2;
    static const uint16_t compressInfoOffsetFlagBits_ = 1;
    static const uint16_t compressInfoSpecialFlagBits_ = 1;
    static const uint16_t compressLenAlign_ = 128;
    static const uint16_t notTightIndexLen_ = 2;

    struct CompressInfoValT {
        uint16_t dataLen       : compressInfoDataLenBits_;
        uint16_t alignFlag     : compressInfoAlignFlagBits_;
        uint16_t modeFlag      : compressInfoModeFlagBits_;
        uint16_t size          : compressInfoSizeBits_;
        uint16_t offsetFlag    : compressInfoOffsetFlagBits_;
        uint16_t specialFlag   : compressInfoSpecialFlagBits_;
        uint16_t reserved;
        uint32_t offset;
    };
public:
    ModeAIndexGenerator(char* dataBuffer, char* indexBuffer, bool isTight, size_t fractalSize, size_t initOffset);
    CmpStatus GenerateIndexAndInsertCmpData(const char* cmpData, size_t cmpLen,  CompressType type);
    ~ModeAIndexGenerator() override = default;
private:
    int balanceFact_[ramChannel_];
};
} // amctcmp
#endif // MODE_A_INDEX_GENERATOR_H

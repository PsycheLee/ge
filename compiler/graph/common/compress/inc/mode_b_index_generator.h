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
 * @brief mode b index generator file
 *
 * @file mode_b_index_generator.h
 *
 * @version 1.0
 */
#ifndef MODE_B_INDEX_GENERATOR_H
#define MODE_B_INDEX_GENERATOR_H

#include <cstdint>
#include "index_generator.h"

namespace amctcmp {
class ModeBIndexGenerator : public IndexGenerator {
public:
    static const uint16_t modebRamChannel_ = 4;
    static const uint16_t offsetSize_ = 256;
    static const uint16_t compressInfoDataLenBits_ = 10;
    static const uint16_t compressInfoExtendedBits_ = 1;
    static const uint16_t compressInfoModeFlagBits_ = 1;
    static const uint16_t compressInfoCircleModeBits_ = 1;
    static const uint16_t compressInfoStoreOffsetBits_ = 2;
    static const uint16_t compressInfoSpecialFlagBits_ = 1;
    static const uint16_t compressLenAlign_ = 32;
    static const uint16_t compressTenBit_ = 0x03FF;
    static const uint16_t compressOneBit_ = 0x0001;
    static const uint16_t notTightIndexLen_ = 2;

    struct CompressInfoValT {
        uint16_t dataLen       : compressInfoDataLenBits_;
        uint16_t extended      : compressInfoExtendedBits_;
        uint16_t modeFlag      : compressInfoModeFlagBits_;
        uint16_t circleMode    : compressInfoCircleModeBits_;
        uint16_t storeOffset   : compressInfoStoreOffsetBits_;
        uint16_t specialFlag   : compressInfoSpecialFlagBits_;
        uint16_t reserved;
        uint32_t offset;
    };

public:
    ModeBIndexGenerator(char* dataBuffer, char* indexBuffer, bool isTight, size_t fractalSize, size_t initOffset);
    CmpStatus GenerateIndexAndInsertCmpData(const char* cmpData, size_t cmpLen,  CompressType type);
    ~ModeBIndexGenerator() override = default;
private:
    int balanceFact_[modebRamChannel_];
};
} // amctcmp
#endif // MODE_B_INDEX_GENERATOR_H

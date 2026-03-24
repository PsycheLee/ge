/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_ARGMAX_H__
#define __ASCENDC_API_ARGMAX_H__

namespace AscendC {
// AR, float, R less than one repeat(64)
template <typename T, bool isReuseSource = false>
inline __aicore__ void ArgmaxLEOneRepeat(const LocalTensor<int64_t>& dstTensor, const LocalTensor<T>& srcTensor, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t repeatTimes) 
{
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> dstTensorLocal = sharedTmpBuffer.ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    for (uint32_t i = 0; i < repeatTimes; ++i) {
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::WholeReduceMax<float, true>(dstTensorLocal[i * 64], srcTensor[i * 64], 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_INDEX);
        AscendC::PipeBarrier<PIPE_ALL>();
        uint32_t index = *reinterpret_cast<__ubuf__ uint32_t*>(&dstTensorLocal[i * 64](0));
        AscendC::PipeBarrier<PIPE_ALL>();
        dstTensor(i) = static_cast<int64_t>(index);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // add for test, fill illegal index dstTensor with 0
    // if u won't access dstTensor after this, you can remove this loop
    for (uint32_t i = repeatTimes; i < dstTensor.GetSize(); ++i) {
        AscendC::PipeBarrier<PIPE_ALL>();
        dstTensor(i) = static_cast<int64_t>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// TODO: cast dstTensor to int64_t, current dstTensor is float
// AR/RA, float, R greater than one repeat(64)
template <typename T, class pattern, bool isReuseSource = false>
__aicore__ void ArgmaxGTOneRepeat(const LocalTensor<int64_t>& dstTensor, const LocalTensor<T>& srcTensor, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t first, const uint32_t last, const uint32_t repeatTimesOneRow) 
{
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> tmpLocal = sharedTmpBuffer.ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> maxLocal = sharedTmpBuffer[256].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> tmpdstTensor = sharedTmpBuffer[512].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[768];
    AscendC::PipeBarrier<PIPE_ALL>();

    Duplicate(tmpLocal, 0.0f, tmpLocal.GetSize());

    for (uint32_t i = 0; i < first; ++i) {
        AscendC::PipeBarrier<PIPE_ALL>();
        DataCopy(tmpLocal, srcTensor[i * last], 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < repeatTimesOneRow - 1; ++j) {
            AscendC::PipeBarrier<PIPE_ALL>();
            Max(tmpLocal, tmpLocal, srcTensor[i * last + (j + 1) * 64], 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            Compare(tmpMask, tmpLocal, srcTensor[i * last + j * 64], AscendC::CMPMODE::EQ, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Select(tmpdstTensor, tmpMask, tmpdstTensor, (j + 1) * 64.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::PipeBarrier<PIPE_ALL>();
                Select(tmpdstTensor, tmpMask, tmpdstTensor, (j + 1) * 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        WholeReduceMax<float, true>(maxLocal, tmpLocal, 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_ALL>();
        float maxValue = maxLocal(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        Compares(tmpMask, tmpLocal, maxValue, AscendC::CMPMODE::EQ, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        uint64_t minMask[1] = {(static_cast<uint64_t>(tmpMask(0)) << 0)
                            | (static_cast<uint64_t>(tmpMask(1)) << 8)
                            | (static_cast<uint64_t>(tmpMask(2)) << 16)
                            | (static_cast<uint64_t>(tmpMask(3)) << 24)
                            | (static_cast<uint64_t>(tmpMask(4)) << 32)
                            | (static_cast<uint64_t>(tmpMask(5)) << 40)
                            | (static_cast<uint64_t>(tmpMask(6)) << 48)
                            | (static_cast<uint64_t>(tmpMask(7)) << 56)};
        AscendC::PipeBarrier<PIPE_ALL>();
        WholeReduceMin<float, true>(maxLocal, tmpdstTensor, minMask, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_INDEX);
        AscendC::PipeBarrier<PIPE_ALL>();
        uint32_t relative_index = *reinterpret_cast<__ubuf__ uint32_t*>(&maxLocal(0));
        AscendC::PipeBarrier<PIPE_ALL>();
        float finalIndex = tmpdstTensor(relative_index) + relative_index * 1.0f;
        AscendC::PipeBarrier<PIPE_ALL>();
        dstTensor(i) = static_cast<int64_t>(finalIndex);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // add for test, fill illegal index dstTensor with 0
    // if u won't access dstTensor after this, you can remove this loop
    if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
        for (uint32_t i = first; i < dstTensor.GetSize(); ++i) {
            AscendC::PipeBarrier<PIPE_ALL>();
            dstTensor(i) = static_cast<int64_t>(0);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    } else {
        for (uint32_t i = last; i < dstTensor.GetSize(); ++i) {
            AscendC::PipeBarrier<PIPE_ALL>();
            dstTensor(i) = static_cast<int64_t>(0);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    
    // AscendC::PipeBarrier<PIPE_ALL>();
    // uint64_t dupMask[1] = {UINT64_MAX - (1 << first) + 1};
    // AscendC::PipeBarrier<PIPE_ALL>();
    // Duplicate(dstTensor, 0.0f, dupMask, 1, 1, 8);
    // AscendC::PipeBarrier<PIPE_ALL>();
    // for (uint32_t i = 1; i < first; ++i) {
    //     AscendC::PipeBarrier<PIPE_ALL>();
    //     Duplicate(dstTensor[i * last], 0.0f, 64);
    //     AscendC::PipeBarrier<PIPE_ALL>();
    // }
}

template<typename T, class pattern, bool isReuseSource = false>
__aicore__ inline void ArgmaxExtend(const LocalTensor<int64_t>& dstTensor, const LocalTensor<T>& srcTensor, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t srcShape[], bool srcInnerPad)
{
    if ASCEND_IS_AIC {
        return;
    }
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, int32_t>, "only support float and int32_t");
    static_assert(isReuseSource == false, "isReuseSource must be false");
    static_assert(SupportType<pattern, Pattern::Reduce::AR, Pattern::Reduce::RA>(), "failed to check Reduce pattern, only support AR/RA pattern!");
    uint32_t first = srcShape[0];
    uint32_t last = srcShape[1];

    if (srcShape[1] <= 64) {
        uint32_t repeatTimes = srcShape[0];
        ArgmaxLEOneRepeat<T, false>(dstTensor, srcTensor, sharedTmpBuffer, repeatTimes);
    } else {
        uint32_t repeatTimesOneRow = CeilDivision(last, 64);
        ArgmaxGTOneRepeat<T, pattern, false>(dstTensor, srcTensor, sharedTmpBuffer, first, last, repeatTimesOneRow);
    }
}

}

#endif  // __ASCENDC_API_ARGMAX_H__
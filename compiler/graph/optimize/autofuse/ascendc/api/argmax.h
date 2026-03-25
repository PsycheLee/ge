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

#ifndef INFINITY
#define INFINITY (1.0f / 0.0f)
#endif

namespace AscendC {
// AR, float, R less than one repeat(64)
template <typename T, bool isReuseSource = false>
inline __aicore__ void ArgmaxLEOneRepeat(const LocalTensor<int64_t>& dstTensor, const LocalTensor<T>& srcTensor, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t repeatTimes) 
{
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> tailTmp = sharedTmpBuffer.ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> dstTensorLocal = sharedTmpBuffer[256].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    uint32_t tailNum = (srcTensor.GetSize() / repeatTimes) % 64;
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t copyNum = (tailNum == 0) ? 64 : tailNum;

    for (uint32_t i = 0; i < repeatTimes; ++i) {
        AscendC::PipeBarrier<PIPE_ALL>();
        Duplicate(tailTmp, -INFINITY, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same_v<T, float>) {
            AscendC::PipeBarrier<PIPE_ALL>();
            DataCopy(tailTmp, srcTensor[i * copyNum], copyNum);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else if constexpr (std::is_same_v<T, int32_t>) {
            AscendC::PipeBarrier<PIPE_ALL>();
            Cast<float, int32_t>(tailTmp, srcTensor[i * copyNum], AscendC::RoundMode::CAST_NONE, copyNum);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        WholeReduceMax<float, true>(dstTensorLocal, tailTmp, 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_INDEX);
        AscendC::PipeBarrier<PIPE_ALL>();
        uint32_t index = *reinterpret_cast<__ubuf__ uint32_t*>(&dstTensorLocal(0));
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

// DONE: cast dstTensor to int64_t, current dstTensor is float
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
    LocalTensor<float> dupIndexTensor = sharedTmpBuffer[768].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[1024].ReinterpretCast<uint8_t>();
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<float> maxBefore = sharedTmpBuffer[1280].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> maxAfter = sharedTmpBuffer[1536].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<float> tailTmp = sharedTmpBuffer[1792].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<float> intTmp = sharedTmpBuffer[2048].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    uint32_t tailNum = (srcTensor.GetSize() / first) % 64;
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t copyNum = (tailNum == 0) ? 64 : tailNum;
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t tailCtrl = (tailNum == 0) ? 0 : 1;
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t i = 0; i < first; ++i) {
        AscendC::PipeBarrier<PIPE_ALL>();
        Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < repeatTimesOneRow - 1; ++j) {
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (std::is_same_v<T, float>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(maxBefore, srcTensor[i * last], 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else if constexpr (std::is_same_v<T, int32_t>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Cast<float, int32_t>(maxBefore, srcTensor[i * last], AscendC::RoundMode::CAST_NONE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            Duplicate(dupIndexTensor, (j + 1) * 64.0f, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (std::is_same_v<T, float>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Max(maxAfter, maxBefore, srcTensor[i * last + (j + 1) * 64], 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else if constexpr (std::is_same_v<T, int32_t>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Cast<float, int32_t>(intTmp, srcTensor[i * last + (j + 1) * 64], AscendC::RoundMode::CAST_NONE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Max(maxAfter, maxBefore, intTmp, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            Compare(tmpMask, maxAfter, maxBefore, AscendC::CMPMODE::NE, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            Select(tmpdstTensor, tmpMask, dupIndexTensor, tmpdstTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            DataCopy(maxBefore, maxAfter, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        // tail process
        for (uint32_t j = 0; j < tailCtrl; ++j) {
            AscendC::PipeBarrier<PIPE_ALL>();
            Duplicate(tailTmp, -INFINITY, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (std::is_same_v<T, float>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(tailTmp, srcTensor[(i + 1) * last - copyNum], copyNum);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else if constexpr (std::is_same_v<T, int32_t>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Cast<float, int32_t>(intTmp, srcTensor[(i + 1) * last - copyNum], AscendC::RoundMode::CAST_NONE, copyNum);
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(tailTmp, intTmp, copyNum);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            Duplicate(dupIndexTensor, (repeatTimesOneRow - 1) * 64.0f, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            Max(maxAfter, maxBefore, tailTmp, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            Compare(tmpMask, maxAfter, maxBefore, AscendC::CMPMODE::NE, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            Select(tmpdstTensor, tmpMask, dupIndexTensor, tmpdstTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        WholeReduceMax<float, true>(tmpLocal, maxAfter, 64, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_ALL>();
        float maxValue = tmpLocal(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        Compares(tmpMask, maxAfter, maxValue, AscendC::CMPMODE::EQ, 64);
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
        WholeReduceMin<float, true>(maxLocal, tmpdstTensor, minMask, 1, 1, 1, 8, AscendC::ReduceOrder::ORDER_INDEX_VALUE);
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
    }
}

template <typename T, class pattern, bool isReuseSource = false>
__aicore__ void ArgmaxRA(const LocalTensor<int64_t>& dstTensor, const LocalTensor<T>& srcTensor, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t first, const uint32_t last, const uint32_t repeatTimesOneRow) 
{
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> tmpLocal = sharedTmpBuffer.ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> maxLocal = sharedTmpBuffer[256].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> tmpdstTensor = sharedTmpBuffer[512].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> dupIndexTensor = sharedTmpBuffer[768].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[1024].ReinterpretCast<uint8_t>();
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<float> maxBefore = sharedTmpBuffer[1280].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();
    LocalTensor<float> maxAfter = sharedTmpBuffer[1536].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<float> tailTmp = sharedTmpBuffer[1792].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    LocalTensor<float> intTmp = sharedTmpBuffer[2048].ReinterpretCast<float>();
    AscendC::PipeBarrier<PIPE_ALL>();

    Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t tailNum = (srcTensor.GetSize() / first) % 64;
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t copyNum = (tailNum == 0) ? 64 : tailNum;
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t tailCtrl = 1; // force tail process
    AscendC::PipeBarrier<PIPE_ALL>();
    uint32_t tailOffset = (srcTensor.GetSize() / first) - tailNum;
    AscendC::PipeBarrier<PIPE_ALL>();

    if (first == 1) {
        AscendC::PipeBarrier<PIPE_ALL>();
        Duplicate(tmpdstTensor, 0.0f, dstTensor.GetSize());
        AscendC::PipeBarrier<PIPE_ALL>();
        Cast<int64_t, float>(dstTensor, tmpdstTensor, AscendC::RoundMode::CAST_RINT, dstTensor.GetSize());
        AscendC::PipeBarrier<PIPE_ALL>();
    } else {
        for (uint32_t i = 0; i < repeatTimesOneRow - 1; ++i) {
            AscendC::PipeBarrier<PIPE_ALL>();
            Duplicate(tmpdstTensor, 0.0f, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            if constexpr (std::is_same_v<T, int32_t>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Cast<int64_t, float>(intTmp, srcTensor[i * 64], AscendC::RoundMode::CAST_RINT, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(maxBefore, intTmp, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else if constexpr (std::is_same_v<T, float>) {
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(maxBefore, srcTensor[i * 64], 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t j = 0; j < first - 1; ++j) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Duplicate(dupIndexTensor, (j + 1) * 1.0f, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                if constexpr (std::is_same_v<T, int32_t>) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    Cast<int64_t, float>(intTmp, srcTensor[i * 64 + (j + 1) * last], AscendC::RoundMode::CAST_RINT, 64);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    Max(maxAfter, maxBefore, intTmp, 64);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else if constexpr (std::is_same_v<T, float>) {
                    AscendC::PipeBarrier<PIPE_ALL>();
                    Max(maxAfter, maxBefore, srcTensor[i * 64 + (j + 1) * last], 64);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                Compare(tmpMask, maxAfter, maxBefore, AscendC::CMPMODE::NE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Select(tmpdstTensor, tmpMask, dupIndexTensor, tmpdstTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(maxBefore, maxAfter, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Cast<int64_t, float>(dstTensor[i * 64], tmpdstTensor, AscendC::RoundMode::CAST_RINT, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t j = 0; j < tailCtrl; ++j) {
            AscendC::PipeBarrier<PIPE_ALL>();
            Duplicate(tailTmp, -INFINITY, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            DataCopy(tailTmp, srcTensor[tailOffset], tailNum);
            AscendC::PipeBarrier<PIPE_ALL>();
            DataCopy(maxBefore, tailTmp, 64);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t k = 0; k < first - 1; ++k) {
                AscendC::PipeBarrier<PIPE_ALL>();
                Duplicate(dupIndexTensor, (k + 1) * 1.0f, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Duplicate(tailTmp, -INFINITY, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(tailTmp, srcTensor[(k + 1) * last + tailOffset], tailNum);
                AscendC::PipeBarrier<PIPE_ALL>();
                Max(maxAfter, maxBefore, tailTmp, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Compare(tmpMask, maxAfter, maxBefore, AscendC::CMPMODE::NE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Select(tmpdstTensor, tmpMask, dupIndexTensor, tmpdstTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                DataCopy(maxBefore, maxAfter, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                Cast<int64_t, float>(dstTensor[tailOffset], tmpdstTensor, AscendC::RoundMode::CAST_RINT, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

template<typename T, typename U, class pattern>
__aicore__ inline void ArgMaxExtend(const LocalTensor<T>& dst, const LocalTensor<U>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t srcShape[], bool srcInnerPad)
{
    if ASCEND_IS_AIC {
        return;
    }
    static_assert(std::is_same_v<U, float> || std::is_same_v<U, int32_t>, "ArgMaxExtend src only support float and int32_t");
    static_assert(std::is_same_v<T, int64_t>, "ArgMaxExtend dst only support int64_t dst type");
    static_assert(SupportType<pattern, Pattern::Reduce::AR, Pattern::Reduce::RA>(), "failed to check Reduce pattern, only support AR/RA pattern!");
    uint32_t first = srcShape[0];
    uint32_t last = srcShape[1];

    if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
        if constexpr (std::is_same_v<U, float>) {
            if (last <= 64) {
                uint32_t repeatTimes = first;
                ArgmaxLEOneRepeat<float, false>(dst, src, sharedTmpBuffer, repeatTimes);
            } else {
                uint32_t repeatTimesOneRow = CeilDivision(last, 64);
                ArgmaxGTOneRepeat<float, Pattern::Reduce::AR, false>(dst, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
            }
        } else if constexpr (std::is_same_v<U, int32_t>) {
            if (last <= 64) {
                uint32_t repeatTimes = first;
                ArgmaxLEOneRepeat<int32_t, false>(dst, src, sharedTmpBuffer, repeatTimes);
            } else {
                uint32_t repeatTimesOneRow = CeilDivision(last, 64);
                ArgmaxGTOneRepeat<int32_t, Pattern::Reduce::AR, false>(dst, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
            }
        }
    } else if constexpr (SupportType<pattern, Pattern::Reduce::RA>()) {
        if constexpr (std::is_same_v<U, float>) {
                uint32_t repeatTimesOneRow = CeilDivision(last, 64);
                ArgmaxRA<float, Pattern::Reduce::RA, false>(dst, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
        } else if constexpr (std::is_same_v<U, int32_t>) {
                uint32_t repeatTimesOneRow = CeilDivision(last, 64);
                ArgmaxRA<int32_t, Pattern::Reduce::RA, false>(dst, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
        }
    }
}

} // namespace AscendC

#endif  // __ASCENDC_API_ARGMAX_H__
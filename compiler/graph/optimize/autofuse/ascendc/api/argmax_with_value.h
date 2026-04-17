/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_ARGMAX_WITH_VALUE_H__
#define __ASCENDC_API_ARGMAX_WITH_VALUE_H__

#ifndef INFINITY
#define INFINITY (1.0f / 0.0f)
#endif

#include <climits>

namespace AscendC {

/**
 * @brief UpdateMaxIndexAndValue - 更新最大值及其索引（tensor版本）
 * @note 使用CompareExtend和Where算子来更新保存的最大值和索引
 * @param maxIndexTemp 当次计算的索引tensor（局部索引，会被修改为加上offset后的值）
 * @param maxValueTemp 当次计算的值tensor
 * @param maxIndexSaved 之前保存的索引tensor（会被更新）
 * @param maxValueSaved 之前保存的值tensor（会被更新）
 * @param offset 索引偏移量（标量），用于将局部索引转换为全局索引
 * @param tmp_buf 临时buffer
 * @param cal_cnt 计算的数据量
 *
 * @note maxIndexTemp 会被原地修改为 maxIndexTemp + offset，调用后不应再使用原始值
 * @note 仅支持 cal_cnt > 1 的 tensor 情况
 

template <typename T>
inline __aicore__ void UpdateMaxIndexAndValue(const LocalTensor<int64_t> &maxIndexTemp,
                                             const LocalTensor<T> &maxValueTemp,
                                             const LocalTensor<int64_t> &maxIndexSaved,
                                             const LocalTensor<T> &maxValueSaved,
                                             const int64_t offset,
                                             LocalTensor<uint8_t> &tmp_buf,
                                             const uint32_t cal_cnt) {
    // cal_cnt 是元素个数，已经32B对齐

    // 计算 mask 需要的空间（按位，转换为字节数，并对齐到32字节）
    uint32_t mask_size = ((cal_cnt + 7) / 8 + 31) / 32 * 32;

    // 计算 int32 临时索引需要的空间（按字节）
    uint32_t index32_size = cal_cnt * sizeof(int32_t);

    // 1. 分配 int32 临时索引空间（用于计算 offset，因为 Adds 不支持 int64）
    LocalTensor<uint8_t> index32_tmp_uint8 = tmp_buf[0];
    index32_tmp_uint8.SetSize(index32_size);
    LocalTensor<int32_t> index32_tmp = index32_tmp_uint8.ReinterpretCast<int32_t>();

    // 2. 分配 mask 空间（必须独立，不能被复用）
    LocalTensor<uint8_t> mask = tmp_buf[index32_size];
    mask.SetSize(mask_size);

    // 3. 分配 CompareExtend 和 Where 共用的临时空间
    LocalTensor<uint8_t> common_tmp_buf = tmp_buf[index32_size + mask_size];

    // 4. 将 maxIndexTemp 从 int64_t cast 为 int32_t（临时存储）
    // 注意：假设索引值在 int32 范围内
    Cast(index32_tmp, maxIndexTemp, RoundMode::CAST_NONE, cal_cnt);

    // 5. 对 int32_t 临时索引加上 offset（标量加到 tensor）
    Adds(index32_tmp, index32_tmp, static_cast<int32_t>(offset), cal_cnt);

    // 6. 将计算结果 cast 回 int64_t，并原地修改 maxIndexTemp
    Cast(maxIndexTemp, index32_tmp, RoundMode::CAST_NONE, cal_cnt);

    // 7. 使用 CompareExtend 比较 (maxValueTemp > maxValueSaved)，生成 mask
    CompareExtend(mask, maxValueTemp, maxValueSaved, CMPMODE::GT, cal_cnt, common_tmp_buf);

    // 8. 使用 Where 更新 maxValueSaved（复用 common_tmp_buf）
    Where(maxValueSaved, mask, maxValueTemp, maxValueSaved, cal_cnt, common_tmp_buf);

    // 9. 使用 Where 更新 maxIndexSaved（复用 common_tmp_buf）
    Where(maxIndexSaved, mask, maxIndexTemp, maxIndexSaved, cal_cnt, common_tmp_buf);
<<<<<<< HEAD
<<<<<<< HEAD
}

template <typename T>
inline __aicore__ void ScalarReduceMax64(float &dstindex, T &dstvalue, const LocalTensor<T> &src) {
    T maxVal = src(0);
    int32_t maxIdx = 0;
    
    for (uint32_t i = 1; i < 64; ++i) {
        T current = src(i);
        maxIdx = (!(current <= maxVal) && (maxVal == maxVal)) ? i : maxIdx;
        maxVal = (!(current <= maxVal) && (maxVal == maxVal)) ? current : maxVal;
    }
    
    dstindex = static_cast<float>(maxIdx);
    dstvalue = maxVal;
}

template <typename T>
inline __aicore__ void ScalarReduceMin64(float &dstindex, T &dstvalue, const LocalTensor<T> &src, const uint64_t mask) {
    T minVal;
    int32_t minIdx = -1;
    
    for (uint32_t i = 0; i < 64; ++i) {
        T current = src(i);
        minVal = (((mask >> i) & 1) && (minIdx == -1)) ? current : minVal;
        minIdx = (((mask >> i) & 1) && (minIdx == -1 || current < minVal)) ? i : minIdx;
        minVal = (((mask >> i) & 1) && (current < minVal)) ? current : minVal;
    }

    dstindex = static_cast<float>(minIdx);
    dstvalue = minVal;
}

// AR, float/int32_t, R less than one repeat(64)
template <typename T, bool isReuseSource = false>
inline __aicore__ void ArgmaxLEOneRepeatWithValue(const LocalTensor<int64_t>& dstindex, const LocalTensor<T>& dstvalue, const LocalTensor<T>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t repeatTimes, const uint32_t last) 
{
    LocalTensor<T> tailTmp = sharedTmpBuffer.ReinterpretCast<T>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[256];

    uint32_t copyNum = last;

    for (uint32_t i = 0; i < repeatTimes; ++i) {
        // tailTmp used for ±0 first, then process tail
        if constexpr (std::is_same_v<T, float>) {
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate(tailTmp, 0.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask, src, tailTmp, AscendC::CMPMODE::NE, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Select(src, tmpMask, src, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (std::is_same_v<T, float>) {
            Duplicate(tailTmp, -INFINITY, 64);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            Duplicate(tailTmp, INT32_MIN, 64);
        }
        AscendC::PipeBarrier<PIPE_V>();
        DataCopy(tailTmp, src[i * last], copyNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float maxIndex;
        T maxValue;
        ScalarReduceMax64<T>(maxIndex, maxValue, tailTmp);
        int32_t index = static_cast<int32_t>(maxIndex);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        dstindex(i) = static_cast<int64_t>(index);
        dstvalue(i) = static_cast<T>(maxValue);
    }

    // add for test, fill illegal index dstindex with 0
    // if u won't access dstindex after this, u can remove this loop
    for (uint32_t i = repeatTimes; i < dstindex.GetSize(); ++i) {
        dstindex(i) = static_cast<int64_t>(0);
    }
    for (uint32_t i = repeatTimes; i < dstvalue.GetSize(); ++i) {
        dstvalue(i) = static_cast<T>(0);
    }
}

// AR/RA, float/int32_t, R greater than one repeat(64)
template <typename T, class pattern, bool isReuseSource = false>
__aicore__ void ArgmaxGTOneRepeatWithValue(const LocalTensor<int64_t>& dstindex, const LocalTensor<T>& dstvalue, const LocalTensor<T>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t first, const uint32_t last, const uint32_t repeatTimesOneRow) 
{
    LocalTensor<float> tmpdstTensor = sharedTmpBuffer.ReinterpretCast<float>();
    LocalTensor<float> dupIndexTensor = sharedTmpBuffer[256].ReinterpretCast<float>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[512].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask1 = sharedTmpBuffer[768].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask2 = sharedTmpBuffer[1024].ReinterpretCast<uint8_t>();
    LocalTensor<T> maxBefore = sharedTmpBuffer[1280].ReinterpretCast<T>();
    LocalTensor<T> maxAfter = sharedTmpBuffer[1536].ReinterpretCast<T>();
    LocalTensor<T> tailTmp = sharedTmpBuffer[1792].ReinterpretCast<T>();

    uint32_t tailNum = last % 64;
    tailNum = (tailNum == 0) ? 64 : tailNum;
    uint32_t copyNum = tailNum;
    uint32_t tailCtrl = 1; // force tail process

    for (uint32_t i = 0; i < first; ++i) {
        Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());
        AscendC::PipeBarrier<PIPE_V>();
        DataCopy(maxBefore, src[i * last], 64);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < repeatTimesOneRow - 2; ++j) {
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate(dupIndexTensor, (j + 1) * 64.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Max(maxAfter, maxBefore, src[i * last + (j + 1) * 64], 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t k = 0; k < 8; ++k) {
                uint8_t val1 = tmpMask1.GetValue(k);
                uint8_t val2 = tmpMask2.GetValue(k);
                tmpMask2.SetValue(k, val2 | (~val1));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(maxBefore, maxAfter, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        // tail process
        for (uint32_t j = 0; j < tailCtrl; ++j) {
            if constexpr (std::is_same_v<T, float>) {
                Duplicate(tailTmp, -INFINITY, 64);
            } else if constexpr (std::is_same_v<T, int32_t>) {
                Duplicate(tailTmp, INT32_MIN, 64);
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(tailTmp, src[(i + 1) * last - copyNum], copyNum);
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate(dupIndexTensor, (repeatTimesOneRow - 1) * 64.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Max(maxAfter, maxBefore, tailTmp, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t k = 0; k < 8; ++k) {
                uint8_t val1 = tmpMask1.GetValue(k);
                uint8_t val2 = tmpMask2.GetValue(k);
                tmpMask2.SetValue(k, val2 | (~val1));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float maxIndex;
        T maxValue;
        ScalarReduceMax64<T>(maxIndex, maxValue, maxAfter);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        Compare(tmpMask1, maxAfter, maxAfter, AscendC::CMPMODE::EQ, 64);
        AscendC::PipeBarrier<PIPE_V>();
        Compares(tmpMask2, maxAfter, maxValue, AscendC::CMPMODE::EQ, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t k = 0; k < 8; ++k) {
            uint8_t val1 = tmpMask1.GetValue(k);
            uint8_t val2 = tmpMask2.GetValue(k);
            tmpMask2.SetValue(k, val2 | (~val1));
        }
        uint64_t minMask[1] = {(static_cast<uint64_t>(tmpMask2(0)) << 0)
                            | (static_cast<uint64_t>(tmpMask2(1)) << 8)
                            | (static_cast<uint64_t>(tmpMask2(2)) << 16)
                            | (static_cast<uint64_t>(tmpMask2(3)) << 24)
                            | (static_cast<uint64_t>(tmpMask2(4)) << 32)
                            | (static_cast<uint64_t>(tmpMask2(5)) << 40)
                            | (static_cast<uint64_t>(tmpMask2(6)) << 48)
                            | (static_cast<uint64_t>(tmpMask2(7)) << 56)};
        float Index, Value;
        ScalarReduceMin64<float>(Index, Value, tmpdstTensor, minMask[0]);
        int32_t relative_index = static_cast<int32_t>(Index);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        float finalIndex = tmpdstTensor(relative_index) + relative_index * 1.0f;
        dstindex(i) = static_cast<int64_t>(finalIndex);
        dstvalue(i) = static_cast<T>(maxValue);
    }

    // add for test, fill illegal index dstindex with 0
    // if u won't access dstindex after this, you can remove this loop
    if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
        for (uint32_t i = first; i < dstindex.GetSize(); ++i) {
            dstindex(i) = static_cast<int64_t>(0);
        }
        for (uint32_t i = first; i < dstvalue.GetSize(); ++i) {
            dstvalue(i) = static_cast<T>(0);
        }
    }
}

template <typename T, class pattern, bool isReuseSource = false>
__aicore__ void ArgmaxRAWithValue(const LocalTensor<int64_t>& dstindex, const LocalTensor<T>& dstvalue, const LocalTensor<T>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t first, const uint32_t last, const uint32_t repeatTimesOneRow) 
{
    LocalTensor<float> tmpdstTensor = sharedTmpBuffer.ReinterpretCast<float>();
    LocalTensor<float> dupIndexTensor = sharedTmpBuffer[256].ReinterpretCast<float>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[512].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask1 = sharedTmpBuffer[768].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask2 = sharedTmpBuffer[1024].ReinterpretCast<uint8_t>();
    LocalTensor<T> maxBefore = sharedTmpBuffer[1280].ReinterpretCast<T>();
    LocalTensor<T> maxAfter = sharedTmpBuffer[1536].ReinterpretCast<T>();
    LocalTensor<T> tailTmp = sharedTmpBuffer[1792].ReinterpretCast<T>();

    Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());

    uint32_t tailNum = last % 64;
    tailNum = (tailNum == 0) ? 64 : tailNum;
    uint32_t copyNum = tailNum;
    uint32_t tailCtrl = 1; // force tail process
    uint32_t tailOffset = last - tailNum;

    if (first == 1) {
        Duplicate(tmpdstTensor, 0.0f, dstindex.GetSize());
        AscendC::PipeBarrier<PIPE_V>();
        Cast<int64_t, float>(dstindex, tmpdstTensor, AscendC::RoundMode::CAST_RINT, dstindex.GetSize());
        DataCopy(dstvalue, src, last);
    } else {
        for (uint32_t i = 0; i < repeatTimesOneRow - 1; ++i) {
            Duplicate(tmpdstTensor, 0.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(maxBefore, src[i * 64], 64);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < first - 1; ++j) {
                Duplicate(dupIndexTensor, (j + 1) * 1.0f, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Max(maxAfter, maxBefore, src[i * 64 + (j + 1) * last], 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (uint32_t k = 0; k < 8; ++k) {
                    uint8_t val1 = tmpMask1.GetValue(k);
                    uint8_t val2 = tmpMask2.GetValue(k);
                    tmpMask2.SetValue(k, val2 | (~val1));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                AscendC::PipeBarrier<PIPE_V>();
                DataCopy(maxBefore, maxAfter, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Cast<int64_t, float>(dstindex[i * 64], tmpdstTensor, AscendC::RoundMode::CAST_RINT, 64);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(dstvalue[i * 64], maxAfter, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t j = 0; j < tailCtrl; ++j) {
            Duplicate(tmpdstTensor, 0.0f, 64);
            if constexpr (std::is_same_v<T, float>) {
                Duplicate(tailTmp, -INFINITY, 64);
            } else if constexpr (std::is_same_v<T, int32_t>) {
                Duplicate(tailTmp, INT32_MIN, 64);
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(tailTmp, src[tailOffset], tailNum);
            AscendC::PipeBarrier<PIPE_V>(); 
            DataCopy(maxBefore, tailTmp, 64);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t k = 0; k < first - 1; ++k) {
                AscendC::PipeBarrier<PIPE_V>();
                Duplicate(dupIndexTensor, (k + 1) * 1.0f, 64);
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (std::is_same_v<T, float>) {
                    Duplicate(tailTmp, -INFINITY, 64);
                } else if constexpr (std::is_same_v<T, int32_t>) {
                    Duplicate(tailTmp, INT32_MIN, 64);
                }
                AscendC::PipeBarrier<PIPE_V>();
                DataCopy(tailTmp, src[(k + 1) * last + tailOffset], tailNum);
                AscendC::PipeBarrier<PIPE_V>();
                Max(maxAfter, maxBefore, tailTmp, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (uint32_t k = 0; k < 8; ++k) {
                    uint8_t val1 = tmpMask1.GetValue(k);
                    uint8_t val2 = tmpMask2.GetValue(k);
                    tmpMask2.SetValue(k, val2 | (~val1));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                AscendC::PipeBarrier<PIPE_V>();
                DataCopy(maxBefore, maxAfter, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Cast<int64_t, float>(dstindex[tailOffset], tmpdstTensor, AscendC::RoundMode::CAST_RINT, tailNum);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(dstvalue[tailOffset], maxAfter, tailNum);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

template<typename T, typename U, class pattern>
__aicore__ inline void ArgMaxWithValueExtend(const LocalTensor<T> &dstindex,
                                        const LocalTensor<U> &dstvalue,
                                        const LocalTensor<U> &src,
                                        const LocalTensor<uint8_t> &sharedTmpBuffer,
                                        const uint32_t srcShape[],
                                        bool srcInnerPad)
{
    if ASCEND_IS_AIC {
        return;
    }
    static_assert(std::is_same_v<U, float> || std::is_same_v<U, int32_t>, "ArgMaxWithValue src only support float and int32_t");
    static_assert(std::is_same_v<T, int64_t>, "ArgMaxWithValue dstindex only support int64_t dst type");
    static_assert(SupportType<pattern, Pattern::Reduce::AR, Pattern::Reduce::RA>(), "failed to check Reduce pattern, only support AR/RA pattern!");
    uint32_t first = srcShape[0];
    uint32_t last = srcShape[1];
    if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
        if (last <= 64) {
            uint32_t repeatTimes = first;
            ArgmaxLEOneRepeatWithValue<U, false>(dstindex, dstvalue, src, sharedTmpBuffer, repeatTimes, last);
        } else {
            uint32_t repeatTimesOneRow = CeilDivision(last, 64);
            ArgmaxGTOneRepeatWithValue<U, Pattern::Reduce::AR, false>(dstindex, dstvalue, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
        }
    } else if constexpr (SupportType<pattern, Pattern::Reduce::RA>()) {
        uint32_t repeatTimesOneRow = CeilDivision(last, 64);
        ArgmaxRAWithValue<U, Pattern::Reduce::RA, false>(dstindex, dstvalue, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
    }
}
 */
=======
>>>>>>> aeb3e0e8 (改进argmax_with_value.cpp，并增加ut代码)

=======
>>>>>>> 0aab13b9 (注释部分代码)
}
    */

template <typename T>
inline __aicore__ void ScalarReduceMax64(float &dstindex, T &dstvalue, const LocalTensor<T> &src) {
    T maxVal = src(0);
    int32_t maxIdx = 0;
    
    for (uint32_t i = 1; i < 64; ++i) {
        T current = src(i);
        maxIdx = (!(current <= maxVal) && (maxVal == maxVal)) ? i : maxIdx;
        maxVal = (!(current <= maxVal) && (maxVal == maxVal)) ? current : maxVal;
    }
    
    dstindex = static_cast<float>(maxIdx);
    dstvalue = maxVal;
}

template <typename T>
inline __aicore__ void ScalarReduceMin64(float &dstindex, T &dstvalue, const LocalTensor<T> &src, const uint64_t mask) {
    T minVal;
    int32_t minIdx = -1;
    
    for (uint32_t i = 0; i < 64; ++i) {
        T current = src(i);
        minVal = (((mask >> i) & 1) && (minIdx == -1)) ? current : minVal;
        minIdx = (((mask >> i) & 1) && (minIdx == -1 || current < minVal)) ? i : minIdx;
        minVal = (((mask >> i) & 1) && (current < minVal)) ? current : minVal;
    }

    dstindex = static_cast<float>(minIdx);
    dstvalue = minVal;
}

// AR, float/int32_t, R less than one repeat(64)
template <typename T, bool isReuseSource = false>
inline __aicore__ void ArgmaxLEOneRepeatWithValue(const LocalTensor<int64_t>& dstindex, const LocalTensor<T>& dstvalue, const LocalTensor<T>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t repeatTimes, const uint32_t last) 
{
    LocalTensor<T> tailTmp = sharedTmpBuffer.ReinterpretCast<T>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[256];

    uint32_t copyNum = last;

    for (uint32_t i = 0; i < repeatTimes; ++i) {
        // tailTmp used for ±0 first, then process tail
        if constexpr (std::is_same_v<T, float>) {
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate(tailTmp, 0.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask, src, tailTmp, AscendC::CMPMODE::NE, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Select(src, tmpMask, src, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        if constexpr (std::is_same_v<T, float>) {
            Duplicate(tailTmp, -INFINITY, 64);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            Duplicate(tailTmp, INT32_MIN, 64);
        }
        AscendC::PipeBarrier<PIPE_V>();
        DataCopy(tailTmp, src[i * last], copyNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float maxIndex;
        T maxValue;
        ScalarReduceMax64<T>(maxIndex, maxValue, tailTmp);
        int32_t index = static_cast<int32_t>(maxIndex);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        dstindex(i) = static_cast<int64_t>(index);
        dstvalue(i) = static_cast<T>(maxValue);
    }

    // add for test, fill illegal index dstindex with 0
    // if u won't access dstindex after this, u can remove this loop
    for (uint32_t i = repeatTimes; i < dstindex.GetSize(); ++i) {
        dstindex(i) = static_cast<int64_t>(0);
    }
    for (uint32_t i = repeatTimes; i < dstvalue.GetSize(); ++i) {
        dstvalue(i) = static_cast<T>(0);
    }
}

// AR/RA, float/int32_t, R greater than one repeat(64)
template <typename T, class pattern, bool isReuseSource = false>
__aicore__ void ArgmaxGTOneRepeatWithValue(const LocalTensor<int64_t>& dstindex, const LocalTensor<T>& dstvalue, const LocalTensor<T>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t first, const uint32_t last, const uint32_t repeatTimesOneRow) 
{
    LocalTensor<float> tmpdstTensor = sharedTmpBuffer.ReinterpretCast<float>();
    LocalTensor<float> dupIndexTensor = sharedTmpBuffer[256].ReinterpretCast<float>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[512].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask1 = sharedTmpBuffer[768].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask2 = sharedTmpBuffer[1024].ReinterpretCast<uint8_t>();
    LocalTensor<T> maxBefore = sharedTmpBuffer[1280].ReinterpretCast<T>();
    LocalTensor<T> maxAfter = sharedTmpBuffer[1536].ReinterpretCast<T>();
    LocalTensor<T> tailTmp = sharedTmpBuffer[1792].ReinterpretCast<T>();

    uint32_t tailNum = last % 64;
    tailNum = (tailNum == 0) ? 64 : tailNum;
    uint32_t copyNum = tailNum;
    uint32_t tailCtrl = 1; // force tail process

    for (uint32_t i = 0; i < first; ++i) {
        Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());
        AscendC::PipeBarrier<PIPE_V>();
        DataCopy(maxBefore, src[i * last], 64);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < repeatTimesOneRow - 2; ++j) {
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate(dupIndexTensor, (j + 1) * 64.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Max(maxAfter, maxBefore, src[i * last + (j + 1) * 64], 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t k = 0; k < 8; ++k) {
                uint8_t val1 = tmpMask1.GetValue(k);
                uint8_t val2 = tmpMask2.GetValue(k);
                tmpMask2.SetValue(k, val2 | (~val1));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(maxBefore, maxAfter, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        // tail process
        for (uint32_t j = 0; j < tailCtrl; ++j) {
            if constexpr (std::is_same_v<T, float>) {
                Duplicate(tailTmp, -INFINITY, 64);
            } else if constexpr (std::is_same_v<T, int32_t>) {
                Duplicate(tailTmp, INT32_MIN, 64);
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(tailTmp, src[(i + 1) * last - copyNum], copyNum);
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate(dupIndexTensor, (repeatTimesOneRow - 1) * 64.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Max(maxAfter, maxBefore, tailTmp, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::PipeBarrier<PIPE_V>();
            Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            for (uint32_t k = 0; k < 8; ++k) {
                uint8_t val1 = tmpMask1.GetValue(k);
                uint8_t val2 = tmpMask2.GetValue(k);
                tmpMask2.SetValue(k, val2 | (~val1));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float maxIndex;
        T maxValue;
        ScalarReduceMax64<T>(maxIndex, maxValue, maxAfter);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        Compare(tmpMask1, maxAfter, maxAfter, AscendC::CMPMODE::EQ, 64);
        AscendC::PipeBarrier<PIPE_V>();
        Compares(tmpMask2, maxAfter, maxValue, AscendC::CMPMODE::EQ, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (uint32_t k = 0; k < 8; ++k) {
            uint8_t val1 = tmpMask1.GetValue(k);
            uint8_t val2 = tmpMask2.GetValue(k);
            tmpMask2.SetValue(k, val2 | (~val1));
        }
        uint64_t minMask[1] = {(static_cast<uint64_t>(tmpMask2(0)) << 0)
                            | (static_cast<uint64_t>(tmpMask2(1)) << 8)
                            | (static_cast<uint64_t>(tmpMask2(2)) << 16)
                            | (static_cast<uint64_t>(tmpMask2(3)) << 24)
                            | (static_cast<uint64_t>(tmpMask2(4)) << 32)
                            | (static_cast<uint64_t>(tmpMask2(5)) << 40)
                            | (static_cast<uint64_t>(tmpMask2(6)) << 48)
                            | (static_cast<uint64_t>(tmpMask2(7)) << 56)};
        float Index, Value;
        ScalarReduceMin64<float>(Index, Value, tmpdstTensor, minMask[0]);
        int32_t relative_index = static_cast<int32_t>(Index);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        float finalIndex = tmpdstTensor(relative_index) + relative_index * 1.0f;
        dstindex(i) = static_cast<int64_t>(finalIndex);
        dstvalue(i) = static_cast<T>(maxValue);
    }

    // add for test, fill illegal index dstindex with 0
    // if u won't access dstindex after this, you can remove this loop
    if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
        for (uint32_t i = first; i < dstindex.GetSize(); ++i) {
            dstindex(i) = static_cast<int64_t>(0);
        }
        for (uint32_t i = first; i < dstvalue.GetSize(); ++i) {
            dstvalue(i) = static_cast<T>(0);
        }
    }
}

template <typename T, class pattern, bool isReuseSource = false>
__aicore__ void ArgmaxRAWithValue(const LocalTensor<int64_t>& dstindex, const LocalTensor<T>& dstvalue, const LocalTensor<T>& src, 
    const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t first, const uint32_t last, const uint32_t repeatTimesOneRow) 
{
    
    LocalTensor<float> tmpdstTensor = sharedTmpBuffer.ReinterpretCast<float>();
    LocalTensor<float> dupIndexTensor = sharedTmpBuffer[256].ReinterpretCast<float>();
    LocalTensor<uint8_t> tmpMask = sharedTmpBuffer[512].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask1 = sharedTmpBuffer[768].ReinterpretCast<uint8_t>();
    LocalTensor<uint8_t> tmpMask2 = sharedTmpBuffer[1024].ReinterpretCast<uint8_t>();
    LocalTensor<T> maxBefore = sharedTmpBuffer[1280].ReinterpretCast<T>();
    LocalTensor<T> maxAfter = sharedTmpBuffer[1536].ReinterpretCast<T>();
    LocalTensor<T> tailTmp = sharedTmpBuffer[1792].ReinterpretCast<T>();

    Duplicate(tmpdstTensor, 0.0f, tmpdstTensor.GetSize());

    uint32_t tailNum = last % 64;
    tailNum = (tailNum == 0) ? 64 : tailNum;
    uint32_t copyNum = tailNum;
    uint32_t tailCtrl = 1; // force tail process
    uint32_t tailOffset = last - tailNum;

    if (first == 1) {
        Duplicate(tmpdstTensor, 0.0f, dstindex.GetSize());
        AscendC::PipeBarrier<PIPE_V>();
        Cast<int64_t, float>(dstindex, tmpdstTensor, AscendC::RoundMode::CAST_RINT, dstindex.GetSize());
        DataCopy(dstvalue, src, last);
    } else {
        for (uint32_t i = 0; i < repeatTimesOneRow - 1; ++i) {
            Duplicate(tmpdstTensor, 0.0f, 64);
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(maxBefore, src[i * 64], 64);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < first - 1; ++j) {
                Duplicate(dupIndexTensor, (j + 1) * 1.0f, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Max(maxAfter, maxBefore, src[i * 64 + (j + 1) * last], 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (uint32_t k = 0; k < 8; ++k) {
                    uint8_t val1 = tmpMask1.GetValue(k);
                    uint8_t val2 = tmpMask2.GetValue(k);
                    tmpMask2.SetValue(k, val2 | (~val1));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                AscendC::PipeBarrier<PIPE_V>();
                DataCopy(maxBefore, maxAfter, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Cast<int64_t, float>(dstindex[i * 64], tmpdstTensor, AscendC::RoundMode::CAST_RINT, 64);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(dstvalue[i * 64], maxAfter, 64);
            AscendC::PipeBarrier<PIPE_V>();
        }
        for (uint32_t j = 0; j < tailCtrl; ++j) {
            Duplicate(tmpdstTensor, 0.0f, 64);
            if constexpr (std::is_same_v<T, float>) {
                Duplicate(tailTmp, -INFINITY, 64);
            } else if constexpr (std::is_same_v<T, int32_t>) {
                Duplicate(tailTmp, INT32_MIN, 64);
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(tailTmp, src[tailOffset], tailNum);
            AscendC::PipeBarrier<PIPE_V>(); 
            DataCopy(maxBefore, tailTmp, 64);
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t k = 0; k < first - 1; ++k) {
                AscendC::PipeBarrier<PIPE_V>();
                Duplicate(dupIndexTensor, (k + 1) * 1.0f, 64);
                AscendC::PipeBarrier<PIPE_V>();
                if constexpr (std::is_same_v<T, float>) {
                    Duplicate(tailTmp, -INFINITY, 64);
                } else if constexpr (std::is_same_v<T, int32_t>) {
                    Duplicate(tailTmp, INT32_MIN, 64);
                }
                AscendC::PipeBarrier<PIPE_V>();
                DataCopy(tailTmp, src[(k + 1) * last + tailOffset], tailNum);
                AscendC::PipeBarrier<PIPE_V>();
                Max(maxAfter, maxBefore, tailTmp, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask1, maxBefore, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Compare(tmpMask2, maxAfter, maxBefore, AscendC::CMPMODE::EQ, 64);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (uint32_t k = 0; k < 8; ++k) {
                    uint8_t val1 = tmpMask1.GetValue(k);
                    uint8_t val2 = tmpMask2.GetValue(k);
                    tmpMask2.SetValue(k, val2 | (~val1));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                Select(tmpdstTensor, tmpMask2, tmpdstTensor, dupIndexTensor, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
                AscendC::PipeBarrier<PIPE_V>();
                DataCopy(maxBefore, maxAfter, 64);
                AscendC::PipeBarrier<PIPE_V>();
                Cast<int64_t, float>(dstindex[tailOffset], tmpdstTensor, AscendC::RoundMode::CAST_RINT, tailNum);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::PipeBarrier<PIPE_V>();
            DataCopy(dstvalue[tailOffset], maxAfter, tailNum);
            AscendC::PipeBarrier<PIPE_V>();
        }
    }
}

template<typename T, typename U, class pattern>
__aicore__ inline void ArgMaxWithValueExtend(const LocalTensor<T> &dstindex,
                                        const LocalTensor<U> &dstvalue,
                                        const LocalTensor<U> &src,
                                        const LocalTensor<uint8_t> &sharedTmpBuffer,
                                        const uint32_t srcShape[],
                                        bool srcInnerPad)
{
    if ASCEND_IS_AIC {
        return;
    }
    static_assert(std::is_same_v<U, float> || std::is_same_v<U, int32_t>, "ArgMaxWithValue src only support float and int32_t");
    static_assert(std::is_same_v<T, int64_t>, "ArgMaxWithValue dstindex only support int64_t dst type");
    static_assert(SupportType<pattern, Pattern::Reduce::AR, Pattern::Reduce::RA>(), "failed to check Reduce pattern, only support AR/RA pattern!");
    uint32_t first = srcShape[0];
    uint32_t last = srcShape[1];
    if constexpr (SupportType<pattern, Pattern::Reduce::AR>()) {
        if (last <= 64) {
            uint32_t repeatTimes = first;
            ArgmaxLEOneRepeatWithValue<U, false>(dstindex, dstvalue, src, sharedTmpBuffer, repeatTimes, last);
        } else {
            uint32_t repeatTimesOneRow = CeilDivision(last, 64);
            ArgmaxGTOneRepeatWithValue<U, Pattern::Reduce::AR, false>(dstindex, dstvalue, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
        }
    } else if constexpr (SupportType<pattern, Pattern::Reduce::RA>()) {
        uint32_t repeatTimesOneRow = CeilDivision(last, 64);
        ArgmaxRAWithValue<U, Pattern::Reduce::RA, false>(dstindex, dstvalue, src, sharedTmpBuffer, first, last, repeatTimesOneRow);
    }
}

}  // namespace AscendC

#endif  // __ASCENDC_API_ARGMAX_WITH_VALUE_H__
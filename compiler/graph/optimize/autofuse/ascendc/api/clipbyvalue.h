/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCEND_API_CLIP_BY_VALUE_H__
#define __ASCEND_API_CLIP_BY_VALUE_H__

#include "kernel_operator.h"

// 场景1，x, min, max, 是tensor
template <typename T>
inline __aicore__ void ClipByValue(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src_x,
                                  const AscendC::LocalTensor<T> &src_min, const AscendC::LocalTensor<T> &src_max, 
                                  const uint32_t calCount, AscendC::LocalTensor<uint8_t> &tmp_buf)
{
    const int maxTmpSize = (tmp_buf.GetSize() - calCount / 8) / sizeof(T);
    BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};
    constexpr auto repeatSize = 256 / sizeof(T);
    if (maxTmpSize >= calCount) {
        auto tmp0 = tmp_buf[0];
        auto tmp1 = tmp_buf[(calCount / 8 + 31) / 32 * 32].ReinterpretCast<T>();
        auto repeatTime = calCount / repeatSize;
        auto tailSize = calCount % repeatSize;
        AscendC::Compare(tmp0, src_x, src_min, CMPMODE::GT, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        AscendC::Select(tmp1, tmp0, src_x, src_min, SELMODE::VSEL_TENSOR_TENSOR_MODE, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        AscendC::Compare(tmp0, tmp1, src_max, CMPMODE::LT, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        AscendC::Select(dst, tmp0, tmp1, src_max, SELMODE::VSEL_TENSOR_TENSOR_MODE, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        if (tailSize != 0) {
            AscendC::Compare(tmp0, src_x[repeatTime * repeatSize], src_min[repeatTime * repeatSize], CMPMODE::GT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(tmp1, tmp0, src_x[repeatTime * repeatSize], src_min[repeatTime * repeatSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
            AscendC::Compare(tmp0, tmp1, src_max[repeatTime * repeatSize], CMPMODE::LT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[repeatTime * repeatSize], tmp0, tmp1, src_max[repeatTime * repeatSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
        }
    } else {
        const int maxTmpSize = (tmp_buf.GetSize() * 8 / (1 + sizeof(T) * 8));
        const int repeatTime = calCount / repeatSize;
        const int maxRepeatTime = maxTmpSize / repeatSize;
        const int loopTime = (repeatTime + maxRepeatTime - 1) / maxRepeatTime;
        const int loopSize = (repeatTime / loopTime) * repeatSize;
        const int tailSize = calCount % repeatSize;
        auto tmp0 = tmp_buf[0];
        auto tmp1 = tmp_buf[(loopSize / 8 + 31) / 32 * 32].ReinterpretCast<T>();
        for (int i = 0;i < loopTime;i++) {
            AscendC::Compare(tmp0, src_x[loopSize * i], src_min[loopSize * i], CMPMODE::GT, loopSize);
            PipeBarrier<PIPE_V>();
            AscendC::Select(tmp1, tmp0, src_x[loopSize * i], src_min[loopSize * i], SELMODE::VSEL_TENSOR_TENSOR_MODE, loopSize);
            PipeBarrier<PIPE_V>();
            AscendC::Compare(tmp0, tmp1, src_max[loopSize * i], CMPMODE::LT, loopSize);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[loopSize * i], tmp0, tmp1, src_max[loopSize * i], SELMODE::VSEL_TENSOR_TENSOR_MODE, loopSize);
            PipeBarrier<PIPE_V>();
        }
        if (tailSize != 0) {
            AscendC::Compare(tmp0, src_x[loopTime * loopSize], src_min[loopTime * loopSize], CMPMODE::GT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(tmp1, tmp0, src_x[loopTime * loopSize], src_min[loopTime * loopSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
            AscendC::Compare(tmp0, tmp1, src_max[loopTime * loopSize], CMPMODE::LT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[loopTime * loopSize], tmp0, tmp1, src_max[loopTime * loopSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
        }
    }
}

// 场景2，x是tensor，min, max是scalar
template <typename T>
inline __aicore__ void ClipByValue(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src_x,
                                  const T &src_min, const T &src_max, const uint32_t calCount,
                                  AscendC::LocalTensor<uint8_t> &tmp_buf)
{
    constexpr auto minSize = sizeof(T) * 32;
    const auto maxTmpSize = (tmp_buf.GetSize() - minSize) / sizeof(T);
    constexpr auto repeatSize = 256 / sizeof(T);
    const auto calsize = (calCount * sizeof(T) + 31) / 32 * 32;
    if (maxTmpSize * sizeof(T) > calsize) {
        auto tmp0 = tmp_buf[0].ReinterpretCast<T>();
        auto sharedTmpBuffer = tmp_buf[calsize];
        AscendC::ClampMax(tmp0, src_x, sharedTmpBuffer, src_max, calCount);
        AscendC::ClampMin(dst, tmp0, sharedTmpBuffer, src_min, calCount);
    } else {
        const int repeatTime = calCount / repeatSize;
        const int tailSize = calCount % repeatSize;
        const int maxRepeatTime = maxTmpSize / repeatSize;
        const int loopTime = (repeatTime + maxRepeatTime - 1) / maxRepeatTime;
        const int loopSize = (repeatTime / loopTime) * repeatSize;
        auto tmp0 = tmp_buf[0].ReinterpretCast<T>();
        auto sharedTmpBuffer = tmp_buf[loopSize * sizeof(T)];
        for (int i = 0;i < loopTime;i++) {
            AscendC::ClampMax(tmp0, src_x[loopSize * i], sharedTmpBuffer, src_max, loopSize);
            AscendC::ClampMin(dst[loopSize * i], tmp0, sharedTmpBuffer, src_min, loopSize);
        }
        if (tailSize != 0) {
            AscendC::ClampMax(tmp0, src_x[loopSize * loopTime], sharedTmpBuffer, src_max, tailSize);
            AscendC::ClampMin(dst[loopSize * loopTime], tmp0, sharedTmpBuffer, src_min, tailSize);
        }
    }
}

// 场景3，x、min是tensor，max是scalar
template <typename T>
inline __aicore__ void ClipByValue(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src_x,
                                  const AscendC::LocalTensor<T> &src_min, const T &src_max, 
                                  const uint32_t calCount, AscendC::LocalTensor<uint8_t> &tmp_buf)
{
    constexpr auto minSize = sizeof(T) * 32;
    const auto maxTmpSize = (tmp_buf.GetSize() - minSize - calCount / 8) / sizeof(T);
    BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};
    constexpr auto repeatSize = 256 / sizeof(T);
    const auto calsize = (calCount * sizeof(T) + 31) / 32 * 32;
    if (maxTmpSize * sizeof(T) >= calsize) {
        auto repeatTime = calCount / repeatSize;
        auto tailSize = calCount % repeatSize;
        auto tmp0 = tmp_buf[0].ReinterpretCast<T>();
        auto tmp1 = tmp_buf[calsize];
        auto sharedTmpBuffer = tmp_buf[calsize + (calCount / 8 + 31) / 32 * 32];
        AscendC::ClampMax(tmp0, src_x, sharedTmpBuffer, src_max, calCount);
        AscendC::Compare(tmp1, tmp0, src_min, CMPMODE::GT, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        AscendC::Select(dst, tmp1, tmp0, src_min, SELMODE::VSEL_TENSOR_TENSOR_MODE, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        if (tailSize != 0) {
            AscendC::Compare(tmp1, tmp0[repeatTime * repeatSize], src_min[repeatTime * repeatSize], CMPMODE::GT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[repeatTime * repeatSize], tmp1, tmp0[repeatTime * repeatSize], src_min[repeatTime * repeatSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
        }
    } else {
        const int repeatTime = calCount / repeatSize;
        const int tailSize = calCount % repeatSize;
        const int maxRepeatTime = maxTmpSize / repeatSize;
        const int loopTime = (repeatTime + maxRepeatTime - 1) / maxRepeatTime;
        const int loopSize = (repeatTime / loopTime) * repeatSize;

        auto tmp0 = tmp_buf[0].ReinterpretCast<T>();
        auto tmp1 = tmp_buf[loopSize * sizeof(T)];
        auto sharedTmpBuffer = tmp_buf[loopSize * sizeof(T) + (loopSize / 8 + 31) / 32 * 32];
        for (int i = 0;i < loopTime;i++) {
            AscendC::ClampMax(tmp0, src_x[loopSize * i], sharedTmpBuffer, src_max, loopSize);
            AscendC::Compare(tmp1, tmp0, src_min[loopSize * i], CMPMODE::GT, loopSize);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[loopSize * i], tmp1, src_x[loopSize * i], src_min[loopSize * i], SELMODE::VSEL_TENSOR_TENSOR_MODE, loopSize);
            PipeBarrier<PIPE_V>();
        }
        if (tailSize != 0) {
            AscendC::ClampMax(tmp0, src_x[loopTime * loopSize], sharedTmpBuffer, src_max, tailSize);
            AscendC::Compare(tmp1, tmp0, src_min[loopTime * loopSize], CMPMODE::GT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[loopTime * loopSize], tmp1, tmp0, src_min[loopTime * loopSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
        }
    }
}

// 场景4，x、max是tensor，min是scalar
template <typename T>
inline __aicore__ void ClipByValue(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src_x,
                                  const T &src_min, const AscendC::LocalTensor<T> &src_max, 
                                  const uint32_t calCount, AscendC::LocalTensor<uint8_t> &tmp_buf)
{
    constexpr auto minSize = sizeof(T) * 32;
    const auto maxTmpSize = (tmp_buf.GetSize() - minSize - calCount / 8) / sizeof(T);
    BinaryRepeatParams repeatParams = {1, 1, 1, 8, 8, 8};
    constexpr auto repeatSize = 256 / sizeof(T);
    const auto calsize = (calCount * sizeof(T) + 31) / 32 * 32;
    if (maxTmpSize * sizeof(T) >= calsize) {
        auto repeatTime = calCount / repeatSize;
        auto tailSize = calCount % repeatSize;
        auto tmp0 = tmp_buf[0].ReinterpretCast<T>();
        auto tmp1 = tmp_buf[calsize];
        auto sharedTmpBuffer = tmp_buf[calsize + (calCount / 8 + 31) / 32 * 32];
        AscendC::ClampMin(tmp0, src_x, sharedTmpBuffer, src_min, calCount);
        AscendC::Compare(tmp1, tmp0, src_max, CMPMODE::LT, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        AscendC::Select(dst, tmp1, tmp0, src_max, SELMODE::VSEL_TENSOR_TENSOR_MODE, repeatTime * repeatSize);
        PipeBarrier<PIPE_V>();
        if (tailSize != 0) {
            AscendC::Compare(tmp1, tmp0[repeatTime * repeatSize], src_max[repeatTime * repeatSize], CMPMODE::LT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[repeatTime * repeatSize], tmp1, tmp0[repeatTime * repeatSize], src_max[repeatTime * repeatSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
        }
    } else {
        const int repeatTime = calCount / repeatSize;
        const int tailSize = calCount % repeatSize;
        const int maxRepeatTime = maxTmpSize / repeatSize;
        const int loopTime = (repeatTime + maxRepeatTime - 1) / maxRepeatTime;
        const int loopSize = (repeatTime / loopTime) * repeatSize;

        auto tmp0 = tmp_buf[0].ReinterpretCast<T>();
        auto tmp1 = tmp_buf[loopSize * sizeof(T)];
        auto sharedTmpBuffer = tmp_buf[loopSize * sizeof(T) + (loopSize / 8 + 31) / 32 * 32];
        for (int i = 0;i < loopTime;i++) {
            AscendC::ClampMin(tmp0, src_x[loopSize * i], sharedTmpBuffer, src_min, loopSize);
            AscendC::Compare(tmp1, tmp0, src_max[loopSize * i], CMPMODE::LT, loopSize);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[loopSize * i], tmp1, src_x[loopSize * i], src_max[loopSize * i], SELMODE::VSEL_TENSOR_TENSOR_MODE, loopSize);
            PipeBarrier<PIPE_V>();
        }
        if (tailSize != 0) {
            AscendC::ClampMin(tmp0, src_x[loopTime * loopSize], sharedTmpBuffer, src_min, tailSize);
            AscendC::Compare(tmp1, tmp0, src_max[loopTime * loopSize], CMPMODE::LT, tailSize, 1, repeatParams);
            PipeBarrier<PIPE_V>();
            AscendC::Select(dst[loopTime * loopSize], tmp1, tmp0, src_max[loopTime * loopSize], SELMODE::VSEL_TENSOR_TENSOR_MODE, tailSize);
            PipeBarrier<PIPE_V>();
        }
    }
}

// 场景4， x，min，max都是scalar
template <typename T>
inline __aicore__ void ClipByValue(const AscendC::LocalTensor<T> &dst, const T &src_x, const T &src_min, const T &src_max)
{
  T val;
  uint32_t count = dst.GetSize();
  if (src_x < src_min) {
    val = src_min;
  } else if (src_x > src_max) {
    val = src_max;
  } else {
    val = src_x;
  }
  AscendC::Duplicate(dst, val, count);
}
#endif // __ASCEND_API_CLIP_BY_VALUE_H__

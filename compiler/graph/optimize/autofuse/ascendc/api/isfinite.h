/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCEND_API_IS_FINITE_H__
#define __ASCEND_API_IS_FINITE_H__

#include "kernel_operator.h"

constexpr int16_t HALF_SIGN_MASK = 0x7fff;
const half HALF_NEG_INF_NUM = -0x7c00;

template<typename T>
inline __aicore__ void IsFiniteCompute(const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<T> &src,
  const LocalTensor<half> &half_finite, const AscendC::LocalTensor<int16_t> &sign_mask,
  const BinaryRepeatParams &rpt_params, const int32_t offset, const int32_t calc_cnt, const int32_t mask,
  const int32_t rpt_times)
{
  if constexpr (SupportType<T, int8_t, uint8_t, uint16_t, int16_t, bool, uint32_t, int32_t, uint64_t, int64_t>()) {
    AscendC::Duplicate(dst[offset].ReinterpretCast<uint16_t>(), (uint16_t)257, calc_cnt / 2);  
  } else {
    AscendC::LocalTensor<int16_t> int_and_dst = half_finite.ReinterpretCast<int16_t>();
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Cast(half_finite, src[offset], RoundMode::CAST_ODD, calc_cnt);
        AscendC::And(int_and_dst, sign_mask, int_and_dst, mask, rpt_times, rpt_params);
    } else {
        AscendC::LocalTensor<int16_t> int_and_src = src.template ReinterpretCast<int16_t>();
        AscendC::And(int_and_dst, sign_mask, int_and_src[offset], mask, rpt_times, rpt_params);
    }
    AscendC::Adds(half_finite, half_finite, HALF_NEG_INF_NUM, calc_cnt);
    Mins(half_finite, half_finite, static_cast<half>(0.0), calc_cnt);
    Abs(half_finite, half_finite, calc_cnt);
    Mins(half_finite, half_finite, static_cast<half>(1.0), calc_cnt);
    Cast(dst[offset], half_finite, RoundMode::CAST_NONE, calc_cnt);
  }
}

template<typename T>
inline __aicore__ void IsFiniteExtend(const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<T> &src,
  const uint32_t size, LocalTensor<uint8_t> &tmp_buf) {
  // Init local tensor from tmp_buf
  LocalTensor<int16_t> sign_mask = tmp_buf.ReinterpretCast<int16_t>();
  sign_mask.SetSize(ONE_BLK_SIZE / sizeof(int16_t));
  Duplicate(sign_mask, HALF_SIGN_MASK, ONE_BLK_SIZE / sizeof(int16_t));
  LocalTensor<half> half_finite = tmp_buf[ONE_BLK_SIZE].ReinterpretCast<half>();
  half_finite.SetSize((tmp_buf.GetSize() - ONE_BLK_SIZE) / sizeof(half));
  // Prepare binary repeat params for and operation
  BinaryRepeatParams and_repeat;
  and_repeat.blockNumber = size / (ONE_BLK_SIZE / sizeof(int16_t));
  and_repeat.src0BlkStride = 0;
  and_repeat.src0RepStride = 0;
  int32_t calc_size = 0;

  // Calc when size > max_repeat
  int32_t max_repeat = half_finite.GetSize() / (ONE_REPEAT_BYTE_SIZE / sizeof(half));
  max_repeat = max_repeat > MAX_REPEAT_NUM ? MAX_REPEAT_NUM : max_repeat;
  const int32_t max_repeat_calc_size = max_repeat * ONE_REPEAT_BYTE_SIZE / sizeof(half);
  for (; calc_size + max_repeat_calc_size < size; calc_size += max_repeat_calc_size) {
    IsFiniteCompute(dst, src, half_finite, sign_mask, and_repeat, calc_size, max_repeat_calc_size,
      ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), max_repeat);
  }

  constexpr int one_repeat_calc_size = ONE_REPEAT_BYTE_SIZE / sizeof(half);
  // Calc max_repeat > size > one_repeat
  if (calc_size + one_repeat_calc_size <= size) {
    int repeat = (size - calc_size) / one_repeat_calc_size;
    IsFiniteCompute(dst, src, half_finite, sign_mask, and_repeat, calc_size, repeat * one_repeat_calc_size,
      ONE_REPEAT_BYTE_SIZE / sizeof(int16_t), repeat);
    calc_size += repeat * one_repeat_calc_size;
  }

  // Calc when one_repeat > size
  if (calc_size < size) {
    IsFiniteCompute(dst, src, half_finite, sign_mask, and_repeat, calc_size, size - calc_size,
      KernelUtils::SizeAlign(size - calc_size, (ONE_BLK_SIZE / sizeof(int16_t))), 1);
  }
}
#endif // __ASCEND_API_IS_FINITE_H__

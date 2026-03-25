
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_TRUE_DIV_H__
#define __ASCENDC_API_TRUE_DIV_H__

template <typename T, typename U>
inline __aicore__ void TrueDivExtend(const AscendC::LocalTensor<U> &dst, const AscendC::LocalTensor<T> &src1,
                                     const AscendC::LocalTensor<T> &src2, const uint32_t size,
                                     AscendC::LocalTensor<uint8_t> &tmp_buf) {
  static_assert(std::is_same<T, int32_t>::value, "Unsupported data type for TrueDivExtend");
  constexpr uint32_t tmp_buf_splits = 2U;
  constexpr uint32_t cast_dst_align = 32U;
  uint32_t cast_buf_size = tmp_buf.GetSize() / tmp_buf_splits / cast_dst_align * cast_dst_align / sizeof(U);

  AscendC::LocalTensor<U> cast_src1 = tmp_buf.template ReinterpretCast<U>();
  cast_src1.SetSize(cast_buf_size);
  uint32_t offset = cast_buf_size * sizeof(U);
  AscendC::LocalTensor<U> cast_src2 = tmp_buf[offset].template ReinterpretCast<U>();
  cast_src2.SetSize(cast_buf_size);

  uint32_t one_block_num = AscendC::ONE_BLK_SIZE / sizeof(U);
  uint32_t one_repeat_num = AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(U);

  uint32_t cal_size = 0;
  uint64_t max_repeat = cast_buf_size / one_repeat_num;
  max_repeat = max_repeat > AscendC::MAX_REPEAT_TIMES ? AscendC::MAX_REPEAT_TIMES : max_repeat;
  const uint32_t max_repeat_size = max_repeat * one_repeat_num;
  for (; cal_size + max_repeat_size < size; cal_size += max_repeat_size) {
    AscendC::Cast(cast_src1, src1[cal_size], AscendC::RoundMode::CAST_RINT, max_repeat_size);
    AscendC::Cast(cast_src2, src2[cal_size], AscendC::RoundMode::CAST_RINT, max_repeat_size);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(dst[cal_size], cast_src1, cast_src2, max_repeat_size);
  }

  if (cal_size + one_repeat_num <= size) {
    uint32_t repeat = (size - cal_size) / one_repeat_num;
    uint32_t repeat_size = repeat * one_repeat_num;
    AscendC::Cast(cast_src1, src1[cal_size], AscendC::RoundMode::CAST_RINT, repeat_size);
    AscendC::Cast(cast_src2, src2[cal_size], AscendC::RoundMode::CAST_RINT, repeat_size);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(dst[cal_size], cast_src1, cast_src2, repeat_size);
    cal_size += repeat_size;
  }

  if (cal_size < size) {
    uint32_t left_size = size - cal_size;
    AscendC::Cast(cast_src1, src1[cal_size], AscendC::RoundMode::CAST_RINT, left_size);
    AscendC::Cast(cast_src2, src2[cal_size], AscendC::RoundMode::CAST_RINT, left_size);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(dst[cal_size], cast_src1, cast_src2, left_size);
  }
}

#endif  // __ASCENDC_API_TRUE_DIV_H__

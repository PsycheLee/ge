/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCEND_API_CAST_H__
#define __ASCEND_API_CAST_H__

#include "kernel_operator.h"

template<typename InT, typename OutT>
inline __aicore__ AscendC::RoundMode GetRoundMode()
{
  // 对标单算子和torch
  // 浮点转浮点：低转高：CAST_NONE，高转低：CAST_RINT
  // 浮点转整形：CAST_TRUNC
  // 整形转整形：CAST_NONE
  // 整形转浮点：CAST_NONE
  if constexpr (AscendC::IsSameType<InT, float>::value) {
    if constexpr (AscendC::IsSameType<OutT, half>::value) {
      return AscendC::RoundMode::CAST_RINT;
    }
    if constexpr (AscendC::SupportType<OutT, int64_t, int32_t, int16_t>()) {
      return AscendC::RoundMode::CAST_TRUNC;
    }
  }
  if constexpr (AscendC::IsSameType<InT, half>::value &&
    AscendC::SupportType<OutT, int32_t, int16_t, int8_t, uint8_t>()) {
    return AscendC::RoundMode::CAST_TRUNC;
  }
  return AscendC::RoundMode::CAST_NONE;
}

template<typename InT, typename OutT>
inline __aicore__ void CastExtend(const AscendC::LocalTensor<OutT> &dst, const AscendC::LocalTensor<InT> &src,
  const uint32_t size, LocalTensor<uint8_t> &tmp_buf) {
  if constexpr (AscendC::IsSameType<InT, uint8_t>::value && !AscendC::IsSameType<OutT, half>::value) {
    // if input type is uint8_t, first cast it to half, then cast from half to dst type
    uint32_t buf_max_calc_size = tmp_buf.GetSize() * sizeof(uint8_t) / sizeof(half);
    uint32_t calc_loop = size / buf_max_calc_size;
    LocalTensor<half> half_buf = tmp_buf.ReinterpretCast<half>();
    uint32_t offset = 0;
    for (uint32_t i = 0; i < calc_loop; i++) {
      AscendC::Cast(half_buf, src[offset], GetRoundMode<InT, half>(), buf_max_calc_size);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast(dst[offset], half_buf, GetRoundMode<half, OutT>(), buf_max_calc_size);
      AscendC::PipeBarrier<PIPE_V>();
      offset += buf_max_calc_size;
    }
    uint32_t tail_calc_cnt = size - offset;
    if (tail_calc_cnt != 0) {
      AscendC::Cast(half_buf, src[offset], GetRoundMode<InT, half>(), tail_calc_cnt);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast(dst[offset], half_buf, GetRoundMode<half, OutT>(), tail_calc_cnt);
    }
  } else {
    AscendC::Cast(dst, src, GetRoundMode<InT, OutT>(), size);
  }
}
#endif // __ASCEND_API_CAST_H__

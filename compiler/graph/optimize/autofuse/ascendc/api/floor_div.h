
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_FLOOR_DIV_H__
#define __ASCENDC_API_FLOOR_DIV_H__

#include "kernel_operator.h"

template <typename T>
inline __aicore__ void FloorDivExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                      const AscendC::LocalTensor<T> &src2, const uint32_t size,
                                      AscendC::LocalTensor<uint8_t> &tmp_buf) {
  uint32_t buf_size = tmp_buf.GetSize() / 2 / ONE_BLK_SIZE * ONE_BLK_SIZE;
  uint32_t cal_cnt = buf_size / sizeof(T);
  uint32_t loop_cnt = size / cal_cnt;
  uint32_t offset = 0;
  LocalTensor<T> div_res = tmp_buf.ReinterpretCast<T>();
  LocalTensor<uint8_t> remain_tmp_buf = tmp_buf[buf_size];
  for (uint32_t i = 0; i < loop_cnt; i++) {
    AscendC::Div(div_res, src1[offset], src2[offset], cal_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Floor(dst[offset], div_res, remain_tmp_buf, cal_cnt);
    offset += cal_cnt;
  }
  uint32_t tail_cnt = size - offset;
  if (tail_cnt > 0) {
    AscendC::Div(div_res, src1[offset], src2[offset], tail_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Floor(dst[offset], div_res, remain_tmp_buf, tail_cnt);
  }
}

#endif  // __ASCENDC_API_FLOOR_DIV_H__

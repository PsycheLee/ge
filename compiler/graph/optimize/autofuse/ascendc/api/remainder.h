/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REMAINDER_H__
#define __ASCENDC_API_REMAINDER_H__

#include "ascendc_kernel_base.h"

constexpr uint32_t REMAINDER_TMP_BUF_FACTOR = 3U;  // Need 3 temp buffers for div_res, floor_res, mul_res

/**
 * Remainder operation: dst = dividend - floor(dividend / divisor) * divisor
 * Implementation steps:
 * 1. div_res = dividend / divisor
 * 2. floor_res = Cast(div_res, CAST_FLOOR)
 * 3. mul_res = floor_res * divisor
 * 4. dst = dividend - mul_res
 * 
 * Supported data types: float, int32
 * For int32, ReinterpretCast is used to convert to float for computation since Div only supports half/float.
 * 
 * Note: 
 * - Div API only supports half and float types, not int32
 * - For int32 input, computation is performed in float precision
 * - Large int32 values (outside [-2^24, 2^24]) may have precision loss when converted to float
 * - Division by zero: Follows IEEE 754 standard behavior:
 *   - dividend > 0, divisor = 0: result = +inf
 *   - dividend < 0, divisor = 0: result = -inf
 *   - dividend = 0, divisor = 0: result = NaN
 *   Caller should ensure divisor does not contain zero values if undefined behavior is not desired.
 */
template <typename T, bool isReuseSource = false>
__aicore__ inline void RemainderExtend(const LocalTensor<T> &dst, const LocalTensor<T> &dividend,
                                 const LocalTensor<T> &divisor, const LocalTensor<uint8_t> &tmp_buf,
                                 const uint32_t calCount) {
  // Static type check: only support float and int32
  static_assert(AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, int32_t>::value,
                "Remainder only supports float and int32 data types");
  
  // For int32 type: Div API only supports half/float, so we need to use float for computation
  // For float type: use float directly
  using ComputeType = typename std::conditional<AscendC::IsSameType<T, int32_t>::value, float, T>::type;
  
  // Split tmp_buf into 3 parts for intermediate results
  uint32_t bufSize = tmp_buf.GetSize() / REMAINDER_TMP_BUF_FACTOR / ONE_BLK_SIZE * ONE_BLK_SIZE;
  LocalTensor<ComputeType> divRes = tmp_buf.ReinterpretCast<ComputeType>();
  LocalTensor<ComputeType> floorRes = tmp_buf[bufSize].ReinterpretCast<ComputeType>();
  LocalTensor<ComputeType> mulRes = tmp_buf[bufSize * 2].ReinterpretCast<ComputeType>();
  
  // For int32: ReinterpretCast input/output tensors to float for computation
  // For float: ReinterpretCast is a no-op since T and ComputeType are the same
  LocalTensor<ComputeType> dividendCompute = dividend.template ReinterpretCast<ComputeType>();
  LocalTensor<ComputeType> divisorCompute = divisor.template ReinterpretCast<ComputeType>();
  LocalTensor<ComputeType> dstCompute = dst.template ReinterpretCast<ComputeType>();
  
  constexpr uint32_t ONE_RPT_SIZE = ONE_REPEAT_BYTE_SIZE / sizeof(ComputeType);
  uint32_t maxBufSize = bufSize / sizeof(ComputeType);
  uint32_t maxBufRptNum = maxBufSize / ONE_RPT_SIZE;
  uint32_t maxDoRptNum = MAX_REPEAT_TIME > maxBufRptNum ? maxBufRptNum : MAX_REPEAT_TIME;
  uint32_t maxDoSize = maxDoRptNum * ONE_RPT_SIZE;

  uint32_t doSize = 0;
  uint32_t calcSize = 0;

  // Process in chunks with max repeat times (only if buffer can hold at least one repeat)
  if (maxDoRptNum > 0 && maxDoSize <= calCount) {
    doSize = maxDoSize;
    AscendC::SetMaskNorm();
    AscendC::SetVectorMask<ComputeType, AscendC::MaskMode::NORMAL>(ONE_RPT_SIZE);
    
    for (; calcSize + doSize < calCount; calcSize += doSize) {
      // Step 1: divRes = dividend / divisor
      AscendC::Div<ComputeType, false>(divRes, dividendCompute[calcSize], divisorCompute[calcSize], 
                                       AscendC::MASK_PLACEHOLDER, maxDoRptNum, {1, 1, 1, 8, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
      
      // Step 2: floorRes = Cast(divRes, CAST_FLOOR)
      AscendC::Cast<ComputeType, ComputeType, false>(floorRes, divRes, AscendC::RoundMode::CAST_FLOOR,
                                                     AscendC::MASK_PLACEHOLDER, maxDoRptNum, {1, 1, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
      
      // Step 3: mulRes = floorRes * divisor
      AscendC::Mul<ComputeType, false>(mulRes, floorRes, divisorCompute[calcSize], 
                                       AscendC::MASK_PLACEHOLDER, maxDoRptNum, {1, 1, 1, 8, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
      
      // Step 4: dst = dividend - mulRes
      AscendC::Sub<ComputeType, false>(dstCompute[calcSize], dividendCompute[calcSize], mulRes, 
                                       AscendC::MASK_PLACEHOLDER, maxDoRptNum, {1, 1, 1, 8, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::ResetMask();
  }

  // Process remaining repeats (only if buffer can hold at least one repeat)
  if (maxBufSize >= ONE_RPT_SIZE && calcSize + ONE_RPT_SIZE <= calCount) {
    uint32_t leftRptNum = (calCount - calcSize) / ONE_RPT_SIZE;
    doSize = leftRptNum * ONE_RPT_SIZE;
    
    AscendC::Div(divRes, dividendCompute[calcSize], divisorCompute[calcSize], ONE_RPT_SIZE, leftRptNum, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<ComputeType, ComputeType>(floorRes, divRes, AscendC::RoundMode::CAST_FLOOR, doSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(mulRes, floorRes, divisorCompute[calcSize], ONE_RPT_SIZE, leftRptNum, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(dstCompute[calcSize], dividendCompute[calcSize], mulRes, ONE_RPT_SIZE, leftRptNum, {1, 1, 1, 8, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    
    calcSize += doSize;
  }

  // Process remaining elements (use simple element count API)
  if (calcSize < calCount) {
    uint32_t leftSize = calCount - calcSize;
    
    AscendC::Div(divRes, dividendCompute[calcSize], divisorCompute[calcSize], leftSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(floorRes, divRes, AscendC::RoundMode::CAST_FLOOR, leftSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(mulRes, floorRes, divisorCompute[calcSize], leftSize);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(dstCompute[calcSize], dividendCompute[calcSize], mulRes, leftSize);
  }
}

#endif  // __ASCENDC_API_REMAINDER_H__

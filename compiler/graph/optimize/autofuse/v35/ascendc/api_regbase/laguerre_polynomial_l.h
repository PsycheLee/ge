/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_LAGUERRE_POLYNOMIAL_L_H__
#define __ASCENDC_API_REGBASE_LAGUERRE_POLYNOMIAL_L_H__

#include "utils.h"

using namespace AscendC;

template <typename T>
__simd_vf__ inline void LaguerrePolynomialLFillVF(__ubuf__ T *dst, uint32_t calcCnt, T value) {
  const uint32_t vlSize = static_cast<uint32_t>(GetVecLen() / sizeof(T));
  const uint16_t repeatTime = static_cast<uint16_t>(AscendC::CeilDivision(calcCnt, vlSize));

  MicroAPI::RegTensor<T> dstReg;
  MicroAPI::MaskReg mask;
  for (uint16_t i = 0U; i < repeatTime; ++i) {
    const uint32_t offset = i * vlSize;
    const uint32_t curCount = calcCnt > offset ? calcCnt - offset : 0U;
    uint32_t maskCount = curCount > vlSize ? vlSize : curCount;
    mask = MicroAPI::UpdateMask<T>(maskCount);
    MicroAPI::Duplicate(dstReg, value, mask);
    MicroAPI::StoreAlign(dst + offset, dstReg, mask);
  }
}

template <typename T>
__simd_vf__ inline void LaguerrePolynomialLLinearVF(__ubuf__ T *dst, __ubuf__ T *src, uint32_t calcCnt) {
  const uint32_t vlSize = static_cast<uint32_t>(GetVecLen() / sizeof(T));
  const uint16_t repeatTime = static_cast<uint16_t>(AscendC::CeilDivision(calcCnt, vlSize));

  MicroAPI::RegTensor<T> srcReg;
  MicroAPI::RegTensor<T> dstReg;
  MicroAPI::RegTensor<T> oneReg;
  MicroAPI::MaskReg mask;
  for (uint16_t i = 0U; i < repeatTime; ++i) {
    const uint32_t offset = i * vlSize;
    const uint32_t curCount = calcCnt > offset ? calcCnt - offset : 0U;
    uint32_t maskCount = curCount > vlSize ? vlSize : curCount;
    mask = MicroAPI::UpdateMask<T>(maskCount);
    MicroAPI::LoadAlign(srcReg, src + offset);
    MicroAPI::Duplicate(oneReg, static_cast<T>(1.0f), mask);
    MicroAPI::Sub(dstReg, oneReg, srcReg, mask);
    MicroAPI::StoreAlign(dst + offset, dstReg, mask);
  }
}

template <typename T>
__simd_vf__ inline void LaguerrePolynomialLImplVF(__ubuf__ T *dst, __ubuf__ T *src, int32_t n, uint32_t calcCnt) {
  const uint32_t vlSize = static_cast<uint32_t>(GetVecLen() / sizeof(T));
  const uint16_t repeatTime = static_cast<uint16_t>(AscendC::CeilDivision(calcCnt, vlSize));

  MicroAPI::RegTensor<T> xReg;
  MicroAPI::RegTensor<T> prevReg;
  MicroAPI::RegTensor<T> currReg;
  MicroAPI::RegTensor<T> nextReg;
  MicroAPI::RegTensor<T> candidateReg;
  MicroAPI::RegTensor<T> coefReg;
  MicroAPI::RegTensor<T> denReg;
  MicroAPI::RegTensor<T> kReg;
  MicroAPI::RegTensor<T> tmpReg;
  MicroAPI::RegTensor<T> oneReg;
  MicroAPI::RegTensor<T> zeroReg;
  MicroAPI::RegTensor<T> twoReg;
  MicroAPI::MaskReg mask;

  for (uint16_t i = 0U; i < repeatTime; ++i) {
    const uint32_t offset = i * vlSize;
    const uint32_t curCount = calcCnt > offset ? calcCnt - offset : 0U;
    uint32_t maskCount = curCount > vlSize ? vlSize : curCount;
    mask = MicroAPI::UpdateMask<T>(maskCount);

    MicroAPI::LoadAlign(xReg, src + offset);
    MicroAPI::Duplicate(oneReg, static_cast<T>(1.0f), mask);
    MicroAPI::Duplicate(zeroReg, static_cast<T>(0.0f), mask);
    MicroAPI::Duplicate(twoReg, static_cast<T>(2.0f), mask);

    MicroAPI::Duplicate(prevReg, static_cast<T>(1.0f), mask);
    MicroAPI::Sub(currReg, oneReg, xReg, mask);
    MicroAPI::Duplicate(kReg, static_cast<T>(1.0f), mask);
    MicroAPI::Duplicate(coefReg, static_cast<T>(3.0f), mask);
    MicroAPI::Duplicate(denReg, static_cast<T>(2.0f), mask);

    for (int32_t k = 1; k < n; ++k) {
      MicroAPI::Sub(candidateReg, coefReg, xReg, mask);
      MicroAPI::Mul(tmpReg, kReg, prevReg, mask);
      MicroAPI::Sub(tmpReg, zeroReg, tmpReg, mask);
      MicroAPI::MulAddDst(tmpReg, candidateReg, currReg, mask);
      MicroAPI::Div(nextReg, tmpReg, denReg, mask);

      MicroAPI::Adds(prevReg, currReg, static_cast<T>(0.0f), mask);
      MicroAPI::Adds(currReg, nextReg, static_cast<T>(0.0f), mask);
      MicroAPI::Add(kReg, kReg, oneReg, mask);
      MicroAPI::Add(coefReg, coefReg, twoReg, mask);
      MicroAPI::Add(denReg, denReg, oneReg, mask);
    }

    MicroAPI::StoreAlign(dst + offset, currReg, mask);
  }
}

template <typename T>
__aicore__ inline void LaguerrePolynomialLExtend(const LocalTensor<T> &dst, const LocalTensor<T> &src, int32_t n,
                                                 const uint32_t calcount) {
  static_assert(SupportType<T, float>(), "Current data type is not supported on current device!");

  __ubuf__ T *dstAddr = (__ubuf__ T *)dst.GetPhyAddr();

  if (n < 0) {
    LaguerrePolynomialLFillVF<T>(dstAddr, calcount, static_cast<T>(0.0f));
    return;
  }

  if (n == 0) {
    LaguerrePolynomialLFillVF<T>(dstAddr, calcount, static_cast<T>(1.0f));
    return;
  }

  __ubuf__ T *srcAddr = (__ubuf__ T *)src.GetPhyAddr();
  if (n == 1) {
    LaguerrePolynomialLLinearVF<T>(dstAddr, srcAddr, calcount);
    return;
  }

  LaguerrePolynomialLImplVF<T>(dstAddr, srcAddr, n, calcount);
}

#endif  // __ASCENDC_API_REGBASE_LAGUERRE_POLYNOMIAL_L_H__

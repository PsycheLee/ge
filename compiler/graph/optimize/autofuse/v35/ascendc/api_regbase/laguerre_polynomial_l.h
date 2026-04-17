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


static constexpr AscendC::Reg::DivSpecificMode kLaguerreHighPrecisionDivMode = {
    AscendC::Reg::MaskMergeMode::ZEROING,
    true
};

template <typename T>
__simd_vf__ inline void LaguerrePolynomialLFillVF(__ubuf__ T *dst, uint32_t calcCnt, T value) {
  const uint32_t vlSize = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(T));
  const uint16_t repeatTime = static_cast<uint16_t>(AscendC::CeilDivision(calcCnt, vlSize));

  AscendC::Reg::RegTensor<T> dstReg;
  AscendC::Reg::MaskReg mask;
  for (uint16_t i = 0U; i < repeatTime; ++i) {
    const uint32_t offset = i * vlSize;
    const uint32_t curCount = calcCnt > offset ? calcCnt - offset : 0U;
    uint32_t maskCount = curCount > vlSize ? vlSize : curCount;
    mask = AscendC::Reg::UpdateMask<T>(maskCount);
    AscendC::Reg::Duplicate(dstReg, value, mask);
    AscendC::Reg::StoreAlign(dst + offset, dstReg, mask);
  }
}

template <typename T>
__simd_vf__ inline void LaguerrePolynomialLLinearVF(__ubuf__ T *dst, __ubuf__ T *src, uint32_t calcCnt) {
  const uint32_t vlSize = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(T));
  const uint16_t repeatTime = static_cast<uint16_t>(AscendC::CeilDivision(calcCnt, vlSize));

  AscendC::Reg::RegTensor<T> srcReg;
  AscendC::Reg::RegTensor<T> dstReg;
  AscendC::Reg::RegTensor<T> oneReg;
  AscendC::Reg::MaskReg mask;
  for (uint16_t i = 0U; i < repeatTime; ++i) {
    const uint32_t offset = i * vlSize;
    const uint32_t curCount = calcCnt > offset ? calcCnt - offset : 0U;
    uint32_t maskCount = curCount > vlSize ? vlSize : curCount;
    mask = AscendC::Reg::UpdateMask<T>(maskCount);
    AscendC::Reg::LoadAlign(srcReg, src + offset);
    AscendC::Reg::Duplicate(oneReg, static_cast<T>(1.0f), mask);
    AscendC::Reg::Sub(dstReg, oneReg, srcReg, mask);
    AscendC::Reg::StoreAlign(dst + offset, dstReg, mask);
  }
}

template <typename T>
__simd_vf__ inline void LaguerrePolynomialLImplVF(__ubuf__ T *dst, __ubuf__ T *src, int32_t n, uint32_t calcCnt) {
  const uint32_t vlSize = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(T));
  const uint16_t repeatTime = static_cast<uint16_t>(AscendC::CeilDivision(calcCnt, vlSize));

  AscendC::Reg::RegTensor<T> xReg;
  AscendC::Reg::RegTensor<T> prevReg;
  AscendC::Reg::RegTensor<T> currReg;
  AscendC::Reg::RegTensor<T> nextReg;
  AscendC::Reg::RegTensor<T> candidateReg;
  AscendC::Reg::RegTensor<T> coefReg;
  AscendC::Reg::RegTensor<T> denReg;
  AscendC::Reg::RegTensor<T> kReg;
  AscendC::Reg::RegTensor<T> tmpReg;
  AscendC::Reg::RegTensor<T> oneReg;
  AscendC::Reg::RegTensor<T> zeroReg;
  AscendC::Reg::RegTensor<T> twoReg;
  AscendC::Reg::MaskReg mask;
  AscendC::Reg::MaskReg validMask;

  for (uint16_t i = 0U; i < repeatTime; ++i) {
    const uint32_t offset = i * vlSize;
    const uint32_t curCount = calcCnt > offset ? calcCnt - offset : 0U;
    uint32_t maskCount = curCount > vlSize ? vlSize : curCount;
    mask = AscendC::Reg::UpdateMask<T>(maskCount);

    AscendC::Reg::LoadAlign(xReg, src + offset);
    AscendC::Reg::Duplicate(oneReg, static_cast<T>(1.0f), mask);
    AscendC::Reg::Duplicate(zeroReg, static_cast<T>(0.0f), mask);
    AscendC::Reg::Duplicate(twoReg, static_cast<T>(2.0f), mask);

    AscendC::Reg::Duplicate(prevReg, static_cast<T>(1.0f), mask);
    AscendC::Reg::Sub(currReg, oneReg, xReg, mask);
    AscendC::Reg::Duplicate(kReg, static_cast<T>(1.0f), mask);
    AscendC::Reg::Duplicate(coefReg, static_cast<T>(3.0f), mask);
    AscendC::Reg::Duplicate(denReg, static_cast<T>(2.0f), mask);

    for (int32_t k = 1; k < n; ++k) {
      AscendC::Reg::Compare<T, AscendC::CMPMODE::EQ>(validMask, currReg, currReg, mask);
      AscendC::Reg::Sub(candidateReg, coefReg, xReg, validMask);
      AscendC::Reg::Mul(tmpReg, prevReg, kReg, validMask);
      AscendC::Reg::Sub(tmpReg, zeroReg, tmpReg, validMask);
      AscendC::Reg::MulAddDst(tmpReg, candidateReg, currReg, validMask);
      AscendC::Reg::Div<T, &kLaguerreHighPrecisionDivMode>(nextReg, tmpReg, denReg, validMask);
      AscendC::Reg::Select(candidateReg, currReg, prevReg, validMask);
      AscendC::Reg::Select(tmpReg, nextReg, currReg, validMask);
      AscendC::Reg::Add(prevReg, candidateReg, zeroReg, mask);
      AscendC::Reg::Add(currReg, tmpReg, zeroReg, mask);
      AscendC::Reg::Add(kReg, kReg, oneReg, mask);
      AscendC::Reg::Add(coefReg, coefReg, twoReg, mask);
      AscendC::Reg::Add(denReg, denReg, oneReg, mask);
    }

    AscendC::Reg::StoreAlign(dst + offset, currReg, mask);
  }
}

template <typename T, typename U>
__aicore__ inline void LaguerrePolynomialLExtend(const AscendC::LocalTensor<T> &dst,
                                                 const AscendC::LocalTensor<T> &src,
                                                 U n,
                                                 const uint32_t calcount) {
  static_assert(AscendC::SupportType<T, float>(), "Current data type is not supported on current device!");
  const int32_t order = static_cast<int32_t>(n);

  __ubuf__ T *dstAddr = (__ubuf__ T *)dst.GetPhyAddr();

  if (order < 0) {
    LaguerrePolynomialLFillVF<T>(dstAddr, calcount, static_cast<T>(0.0f));
    return;
  }

  if (order == 0) {
    LaguerrePolynomialLFillVF<T>(dstAddr, calcount, static_cast<T>(1.0f));
    return;
  }

  __ubuf__ T *srcAddr = (__ubuf__ T *)src.GetPhyAddr();
  if (order == 1) {
    LaguerrePolynomialLLinearVF<T>(dstAddr, srcAddr, calcount);
    return;
  }

  LaguerrePolynomialLImplVF<T>(dstAddr, srcAddr, order, calcount);
}

template <typename T, typename U>
__aicore__ inline void LaguerrePolynomialLExtend(const AscendC::LocalTensor<T> &dst,
                                                 const AscendC::LocalTensor<T> &src,
                                                 const AscendC::LocalTensor<U> &n,
                                                 const uint32_t calcount) {
  LaguerrePolynomialLExtend(dst, src, n.GetValue(0), calcount);
}

#endif  // __ASCENDC_API_REGBASE_LAGUERRE_POLYNOMIAL_L_H__

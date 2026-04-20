/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under theaterms and conditions of 
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef __ASCENDC_API_REGBASE_IGAMMAC_H__
#define __ASCENDC_API_REGBASE_IGAMMAC_H__

#include "kernel_tensor.h"
#include "kernel_basic_intf.h"
#include "kernel_pop_stack_buffer.h"
#include "kernel_tiling/kernel_tiling.h"

namespace AscendC {

__simd_callee__ inline void Igammac_lanczos_sum_expg_scaled_float(Reg::RegTensor<float>& dstReg, Reg::RegTensor<float>& src0Reg, Reg::MaskReg mask)
{
    constexpr float kLanczosNum[13] = {
      0.006061842346248906525783753964555936883222f,
      0.5098416655656676188125178644804694509993f,
      19.51992788247617482847860966235652136208f,
      449.9445569063168119446858607650988409623f,
      6955.999602515376140356310115515198987526f,
      75999.29304014542649875303443598909137092f,
      601859.6171681098786670226533699352302507f,
      3481712.15498064590882071018964774556468f,
      14605578.08768506808414169982791359218571f,
      43338889.32467613834773723740590533316085f,
      86363131.28813859145546927288977868422342f,
      103794043.1163445451906271053616070238554f,
      56906521.91347156388090791033559122686859f};

    constexpr float kLanczosDen[13] = {
      1.0f,
      66.0f,
      1925.0f,
      32670.0f,
      357423.0f,
      2637558.0f,
      13339535.0f,
      45995730.0f,
      105258076.0f,
      150917976.0f,
      120543840.0f,
      39916800.0f,
      0.0f};

    Reg::MaskReg fullMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::RegTensor<float> tmpReg, tmpReg1;

    Reg::RegTensor<float> absReg;
    Reg::RegTensor<float> dirReg;
    Reg::RegTensor<float> pReg;
    Reg::RegTensor<float> yReg;
    Reg::MaskReg mask0;
    Reg::Abs(absReg, src0Reg, fullMask);
    Reg::Compares<float, CMPMODE::GT>(mask0, absReg, 1.0f, fullMask);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(dirReg, -1.0f, mask0);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[12], mask0);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(tmpReg, 1.0f, mask0);
    Reg::Div(yReg, tmpReg, src0Reg, mask0);

    Reg::MaskReg mask1;
    Reg::Not(mask1, mask0, fullMask);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(dirReg, 1.0f, mask1);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[0], mask1);
    Reg::Copy<float, Reg::MaskMergeMode::MERGING>(yReg, src0Reg, mask1);

    Reg::RegTensor<float> numAnsReg;
    Reg::Copy(numAnsReg, pReg, fullMask);

    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[11], mask0);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[1], mask1);

    for (uint32_t i = 1; i <= 12; ++i) {
        Reg::Mul(tmpReg, numAnsReg, yReg, fullMask);
        Reg::Add(numAnsReg, tmpReg, pReg, fullMask);

        Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[12 - i], mask0);
        Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[i + 1], mask1);
    }

    Reg::RegTensor<float> denAnsReg;
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(tmpReg, 1.0f, fullMask);
    Reg::Abs(absReg, src0Reg, fullMask);
    Reg::Compares<float, CMPMODE::GT>(mask0, absReg, 1.0f, fullMask);
    Reg::Not(mask1, mask0, fullMask);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(tmpReg, kLanczosDen[12], mask0);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(tmpReg1, kLanczosDen[0], mask1);
    Reg::Select(pReg, tmpReg, tmpReg1, mask0);
    Reg::Copy(denAnsReg, pReg, fullMask);

    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[11], mask0);
    Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosNum[1], mask1);

    for (uint32_t i = 1; i <= 12; ++i) {
        Reg::Mul(tmpReg, denAnsReg, yReg, fullMask);
        Reg::Add(denAnsReg, tmpReg, pReg, fullMask);

        Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosDen[12 - i], mask0);
        Reg::Duplicate<float, Reg::MaskMergeMode::MERGING>(pReg, kLanczosDen[i], mask1);
    }

    Reg::Div(dstReg, numAnsReg, denAnsReg, fullMask);
}

__simd_callee__ inline void Igammac_helper_series_complement_float(
    Reg::RegTensor<float>& dstReg,
    Reg::RegTensor<float>& src0Reg,
    Reg::RegTensor<float>& src1Reg,
    Reg::RegTensor<float>& lgammaReg,
    Reg::MaskReg mask)
{
    constexpr float machep = 5.9604644775390625e-8f;
    constexpr int maxiter = 25;

    Reg::RegTensor<float> tmpReg;
    Reg::RegTensor<float> tmpReg1;
    Reg::RegTensor<float> lgamma_a1_Reg;
    Reg::MaskReg fullMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();

    Reg::RegTensor<float> facReg;
    Reg::RegTensor<float> sumReg;
    Reg::RegTensor<float> termReg;
    Reg::RegTensor<float> logxReg;
    Reg::RegTensor<float> oneReg;

    Reg::Duplicate(facReg, 1.0f, fullMask);
    Reg::Duplicate(sumReg, 0.0f, fullMask);
    Reg::Duplicate(oneReg, 1.0f, fullMask);

    for (int n = 1; n < maxiter; ++n) {
        Reg::Duplicate(tmpReg, -1.0f / n, fullMask);
        Reg::Mul(tmpReg, src1Reg, tmpReg, fullMask);
        Reg::Mul(facReg, facReg, tmpReg, fullMask);
        Reg::Duplicate(tmpReg1, n, fullMask);
        Reg::Add(tmpReg1, src0Reg, tmpReg1, fullMask);
        Reg::Div(termReg, facReg, tmpReg1, fullMask);
        Reg::Add(sumReg, sumReg, termReg, fullMask);
    }

    Reg::Log(logxReg, src1Reg, fullMask);
    Reg::Log(lgamma_a1_Reg, src0Reg, fullMask);
    Reg::Add(lgamma_a1_Reg, lgamma_a1_Reg, lgammaReg, fullMask);
    Reg::Mul(tmpReg, src0Reg, logxReg, fullMask);
    Reg::Sub(tmpReg, tmpReg, lgamma_a1_Reg, fullMask);
    Reg::Exp(tmpReg, tmpReg, fullMask);
    Reg::Sub(tmpReg, oneReg, tmpReg, fullMask);
    Reg::Mul(tmpReg1, src0Reg, logxReg, fullMask);
    Reg::Sub(tmpReg1, tmpReg1, lgammaReg, fullMask);
    Reg::Exp(tmpReg1, tmpReg1, fullMask);
    Reg::Mul(tmpReg1, tmpReg1, sumReg, fullMask);
    Reg::Sub(dstReg, tmpReg, tmpReg1, fullMask);
}

template <typename T>
__aicore__ inline void IgammacExtend(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const LocalTensor<uint8_t>& tmp, const uint32_t calCount)
{
    if ASCEND_IS_AIC {
        return;
    }
    static_assert(SupportType<T, float>(), "current data type is not supported on current device!");
    constexpr uint32_t stride = GetVecLen() / sizeof(float);
    uint16_t repeatTime = CeilDivision(calCount, stride);
    uint32_t sreg = calCount;
    
    auto workLocal = tmp.ReinterpretCast<float>();
    __ubuf__ T *dstUb = (__ubuf__ T *)dst.GetPhyAddr();
    __ubuf__ T *src0Ub = (__ubuf__ T *)src0.GetPhyAddr();
    __ubuf__ T *src1Ub = (__ubuf__ T *)src1.GetPhyAddr();
    __ubuf__ float *workUb = (__ubuf__ float *)workLocal.GetPhyAddr();

    LocalTensor<float> LgammaLocal = tmp.ReinterpretCast<float>();

    Reg::MaskReg mask;
    Reg::RegTensor<T> src0Reg;        // a
    Reg::RegTensor<T> src1Reg;        // x
    Reg::RegTensor<T> dstReg;         // 结果
    Reg::RegTensor<T> lgammaReg;      // lgamma(a)

    for (uint16_t i = 0; i < repeatTime; ++i) {
        mask = Reg::UpdateMask<float>(sreg);
        
        Reg::LoadAlign(src0Reg, src0Ub + i * stride);
        Reg::LoadAlign(src1Reg, src1Ub + i * stride);
        
        Lgamma(LgammaLocal, src0[64 * i], 64);
        AscendC::PipeBarrier<PIPE_V>();
        Reg::LoadAlign(lgammaReg, workUb);

        Igammac_helper_series_complement_float(dstReg, src0Reg, src1Reg, lgammaReg, mask);

        Reg::StoreAlign(dstUb + i * stride, dstReg, mask);
    }
}

} // namespace AscendC

#endif  // __ASCENDC_API_REGBASE_IGAMMAC_H__
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_REGBASE_MODIFIED_BESSEL_I0_H__
#define __ASCENDC_API_REGBASE_MODIFIED_BESSEL_I0_H__

constexpr float I0_A[30] = {
    -4.41534164647933937950e-18, +3.33079451882223809783e-17,
    -2.43127984654795469359e-16, +1.71539128555513303061e-15,
    -1.16853328779934516808e-14, +7.67618549860493561688e-14,
    -4.85644678311192946090e-13, +2.95505266312963983461e-12,
    -1.72682629144155570723e-11, +9.67580903537323691224e-11,
    -5.18979560163526290666e-10, +2.65982372468238665035e-09,
    -1.30002500998624804212e-08, +6.04699502254191894932e-08,
    -2.67079385394061173391e-07, +1.11738753912010371815e-06,
    -4.41673835845875056359e-06, +1.64484480707288970893e-05,
    -5.75419501008210370398e-05, +1.88502885095841655729e-04,
    -5.76375574538582365885e-04, +1.63947561694133579842e-03,
    -4.32430999505057594430e-03, +1.05464603945949983183e-02,
    -2.37374148058994688156e-02, +4.93052842396707084878e-02,
    -9.49010970480476444210e-02, +1.71620901522208775349e-01,
    -3.04682672343198398683e-01, +6.76795274409476084995e-01,
};

constexpr float I0_B[25] = {
    -7.23318048787475395456e-18, -4.83050448594418207126e-18,
    +4.46562142029675999901e-17, +3.46122286769746109310e-17,
    -2.82762398051658348494e-16, -3.42548561967721913462e-16,
    +1.77256013305652638360e-15, +3.81168066935262242075e-15,
    -9.55484669882830764870e-15, -4.15056934728722208663e-14,
    +1.54008621752140982691e-14, +3.85277838274214270114e-13,
    +7.18012445138366623367e-13, -1.79417853150680611778e-12,
    -1.32158118404477131188e-11, -3.14991652796324136454e-11,
    +1.18891471078464383424e-11, +4.94060238822496958910e-10,
    +3.39623202570838634515e-09, +2.26666899049817806459e-08,
    +2.04891858946906374183e-07, +2.89137052083475648297e-06,
    +6.88975834691682398426e-05, +3.36911647825569408990e-03,
    +8.04490411014108831608e-01,
};

template<typename T, int32_t iterationNum, int32_t factorLen, const float* factorList>
__simd_callee__ inline void mainIter(AscendC::MicroAPI::RegTensor<T>& p_reg, AscendC::MicroAPI::RegTensor<T>& q_reg, 
                                    AscendC::MicroAPI::RegTensor<T>& const_reg, AscendC::MicroAPI::RegTensor<T>& x_factor_reg,
                                    AscendC::MicroAPI::MaskReg& branch_mask) {
    AscendC::MicroAPI::RegTensor<T> iter_reg;

    AscendC::MicroAPI::Adds(p_reg, q_reg, (T)0.0, branch_mask);
    AscendC::MicroAPI::Adds(q_reg, const_reg, (T)0.0, branch_mask);
    AscendC::MicroAPI::Mul(iter_reg, x_factor_reg, q_reg, branch_mask);
    AscendC::MicroAPI::Sub(iter_reg, iter_reg, p_reg, branch_mask);
    AscendC::MicroAPI::Adds(const_reg, iter_reg, (T)factorList[factorLen - iterationNum + 1], branch_mask);
    if constexpr (iterationNum > 2) {
        mainIter<T, iterationNum - 1, factorLen, factorList>(p_reg, q_reg, const_reg, x_factor_reg, branch_mask);
    }
}

template <typename T>
__aicore__ inline void ModifiedBesselI0ImplVF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t calc_cnt) {
    uint32_t vl_size = static_cast<uint32_t>(GetVecLen() / sizeof(T));
    uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(calc_cnt, vl_size));

    AscendC::MicroAPI::RegTensor<T> src_reg, abs_x_reg, factor_reg, x_factor_reg, const_reg;
    AscendC::MicroAPI::RegTensor<T> p_reg, q_reg, small_dst_reg, big_dst_reg, dst_reg;
    AscendC::MicroAPI::MaskReg mask, branch_mask;
    
    for (uint16_t i = 0U; i < repeat_time; ++i) {
        mask = AscendC::MicroAPI::UpdateMask<T>(calc_cnt);
        AscendC::MicroAPI::LoadAlign(src_reg, src + i * vl_size);

        AscendC::MicroAPI::Abs(abs_x_reg, src_reg, mask);
        AscendC::MicroAPI::Compares<T, CMPMODE::LE>(branch_mask, abs_x_reg, (T)8.0, mask);

        // ===== Small branch: |x| <= 8.0 =====
        AscendC::MicroAPI::Duplicate(p_reg, (T)0.0, branch_mask);
        AscendC::MicroAPI::Duplicate(q_reg, (T)0.0, branch_mask);
        // x_factor = |x|/2 - 2
        AscendC::MicroAPI::Muls(x_factor_reg, abs_x_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, I0_A[0], branch_mask);
        mainIter<T, 30, 30, I0_A>(p_reg, q_reg, const_reg, x_factor_reg, branch_mask);

        // result_small *= exp(|x|)
        AscendC::MicroAPI::Exp(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Sub(small_dst_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(small_dst_reg, small_dst_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Mul(small_dst_reg, small_dst_reg, factor_reg, branch_mask);

        // ===== Large branch: |x| > 8.0 =====
        AscendC::MicroAPI::Compares<T, CMPMODE::GT>(branch_mask, abs_x_reg, (T)8.0, mask);

        // x_factor = 32/|x| - 2
        AscendC::MicroAPI::Duplicate(x_factor_reg, (T)32.0, branch_mask);
        AscendC::MicroAPI::Div(x_factor_reg, x_factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, (T)I0_B[0], branch_mask);
        mainIter<T, 25, 25, I0_B>(p_reg, q_reg, const_reg, x_factor_reg, branch_mask);

        // result_small *= exp(|x|) / sqrt(abs(x))
        AscendC::MicroAPI::Exp(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Sub(big_dst_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(big_dst_reg, big_dst_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Mul(big_dst_reg, big_dst_reg, factor_reg, branch_mask);
        AscendC::MicroAPI::Sqrt(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Div(big_dst_reg, big_dst_reg, factor_reg, branch_mask);

        AscendC::MicroAPI::Select(dst_reg, big_dst_reg, small_dst_reg, branch_mask);
        // Store output
        AscendC::MicroAPI::StoreAlign(dst + i * vl_size, dst_reg, mask);
    }
}

template <typename T>
__aicore__ inline void ModifiedBesselI0Extend(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                                           const LocalTensor<uint8_t>& sharedTmpBuffer,
                                           const uint32_t calcount) {
    static_assert(SupportType<T, float>(), "Current data type is  not supported on current device!");
    VF_CALL<ModifiedBesselI0ImplVF<T>>((__ubuf__ T*)dst.GetPhyAddr(),
                                        (__ubuf__ T*)src.GetPhyAddr(),
                                        calcount);
}

#endif  // __ASCENDC_API_REGBASE_MODIFIED_BESSEL_I0_H__

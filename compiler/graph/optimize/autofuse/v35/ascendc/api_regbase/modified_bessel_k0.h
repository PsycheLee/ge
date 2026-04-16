/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_REGBASE_MODIFIED_BESSEL_K0_H__
#define __ASCENDC_API_REGBASE_MODIFIED_BESSEL_K0_H__

#include "modified_bessel_i0.h"

constexpr float MODIFIED_BESSEL_K0_FLOAT_NAN = 0x7fc00000;

#ifndef INFINITY
#define INFINITY (1.0f / 0.0f)
#endif

constexpr float K0_A[10] = {
    +1.37446543561352307156e-16,
    +4.25981614279661018399e-14,
    +1.03496952576338420167e-11,
    +1.90451637722020886025e-09,
    +2.53479107902614945675e-07,
    +2.28621210311945178607e-05,
    +1.26461541144692592338e-03,
    +3.59799365153615016266e-02,
    +3.44289899924628486886e-01,
    -5.35327393233902768720e-01,
};

constexpr float K0_B[25] = {
    +5.30043377268626276149e-18, -1.64758043015242134646e-17,
    +5.21039150503902756861e-17, -1.67823109680541210385e-16,
    +5.51205597852431940784e-16, -1.84859337734377901440e-15,
    +6.34007647740507060557e-15, -2.22751332699166985548e-14,
    +8.03289077536357521100e-14, -2.98009692317273043925e-13,
    +1.14034058820847496303e-12, -4.51459788337394416547e-12,
    +1.85594911495471785253e-11, -7.95748924447710747776e-11,
    +3.57739728140030116597e-10, -1.69753450938905987466e-09,
    +8.57403401741422608519e-09, -4.66048989768794782956e-08,
    +2.76681363944501510342e-07, -1.83175552271911948767e-06,
    +1.39498137188764993662e-05, -1.28495495816278026384e-04,
    +1.56988388573005337491e-03, -3.14481013119645005427e-02,
    +2.44030308206595545468e+00,
};

template <typename T>
__aicore__ inline void ModifiedBesselK0ImplVF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t calc_cnt) {
    uint32_t vl_size = static_cast<uint32_t>(GetVecLen() / sizeof(T));
    uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(calc_cnt, vl_size));

    AscendC::MicroAPI::RegTensor<T> src_reg, abs_x_reg, x_factor_reg, const_reg, iter_reg;
    AscendC::MicroAPI::RegTensor<T> p_reg, q_reg, small_dst_reg, big_dst_reg, dst_reg;
    AscendC::MicroAPI::RegTensor<T> I0_reg, factor_reg;
    AscendC::MicroAPI::MaskReg mask, branch_mask;

    for (uint16_t i = 0U; i < repeat_time; ++i) {
        mask = AscendC::AscendC::MicroAPI::UpdateMask<T>(calc_cnt);
        AscendC::MicroAPI::LoadAlign(src_reg, src + i * vl_size);

        // ===== x <= 0: NaN for x < 0=====
        AscendC::MicroAPI::Compares<T, CMPMODE::LT>(branch_mask, src_reg, (T)0.0, mask);
        AscendC::MicroAPI::Duplicate(dst_reg, MODIFIED_BESSEL_K0_FLOAT_NAN, branch_mask);

        // ===== Inf for x == 0 =====
        AscendC::MicroAPI::Compares<T, CMPMODE::EQ>(branch_mask, src_reg, (T)0.0, mask);
        AscendC::MicroAPI::Duplicate(dst_reg, INFINITY, branch_mask);

        // ===== 0 < x <= 2.0 branch =====
        AscendC::MicroAPI::Compares<T, CMPMODE::GT>(branch_mask, src_reg, (T)0.0, mask);
        AscendC::MicroAPI::Compares<T, CMPMODE::LE>(branch_mask, src_reg, (T)2.0, branch_mask);

        AscendC::MicroAPI::Duplicate(p_reg, (T)0.0, branch_mask);
        AscendC::MicroAPI::Duplicate(q_reg, (T)0.0, branch_mask);
        // x_factor = x*x - 2
        AscendC::MicroAPI::Mul(x_factor_reg, src_reg, src_reg, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, K0_A[0], branch_mask);

        for (uint16_t j = 1U; j < 10U; ++j) {
            AscendC::MicroAPI::Adds(p_reg, q_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Adds(q_reg, const_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Mul(iter_reg, x_factor_reg, q_reg, branch_mask);
            AscendC::MicroAPI::Sub(iter_reg, iter_reg, p_reg, branch_mask);
            AscendC::MicroAPI::Adds(const_reg, iter_reg, (T)K0_A[j], branch_mask);
        }

        // result_small = 0.5 * (a - p) - log(0.5 * x) * I0(x)
        AscendC::MicroAPI::Sub(small_dst_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(small_dst_reg, small_dst_reg, (T)0.5, branch_mask);
        
        // calculate modified_bessel_I0(x)
        AscendC::MicroAPI::Duplicate(p_reg, (T)0.0, branch_mask);
        AscendC::MicroAPI::Duplicate(q_reg, (T)0.0, branch_mask);
        AscendC::MicroAPI::Abs(abs_x_reg, src_reg, branch_mask);
        AscendC::MicroAPI::Muls(x_factor_reg, abs_x_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, I0_A[0], branch_mask);
        for (uint16_t j = 1U; j < 30U; ++j) {
            AscendC::MicroAPI::Adds(p_reg, q_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Adds(q_reg, const_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Mul(iter_reg, x_factor_reg, q_reg, branch_mask);
            AscendC::MicroAPI::Sub(iter_reg, iter_reg, p_reg, branch_mask);
            AscendC::MicroAPI::Adds(const_reg, iter_reg, (T)I0_A[j], branch_mask);
        }
        AscendC::MicroAPI::Exp(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Sub(I0_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(I0_reg, I0_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Mul(I0_reg, I0_reg, factor_reg, branch_mask);

        // get result
        AscendC::MicroAPI::Muls(factor_reg, src_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Log(factor_reg, factor_reg, branch_mask);
        AscendC::MicroAPI::Mul(factor_reg, factor_reg, I0_reg, branch_mask);
        AscendC::MicroAPI::Sub(small_dst_reg, small_dst_reg, factor_reg, branch_mask);

        // // ===== Large branch: x > 2.0 =====
        AscendC::MicroAPI::Compares<T, CMPMODE::GT>(branch_mask, src_reg, (T)2.0, mask);

        // x_factor = 8/x - 2
        AscendC::MicroAPI::Duplicate(x_factor_reg, (T)8, branch_mask);
        AscendC::MicroAPI::Div(x_factor_reg, x_factor_reg, src_reg, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, (T)K0_B[0], branch_mask);
        for (uint16_t j = 1U; j < 25U; ++j) {
            AscendC::MicroAPI::Adds(p_reg, q_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Adds(q_reg, const_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Mul(iter_reg, x_factor_reg, q_reg, branch_mask);
            AscendC::MicroAPI::Sub(iter_reg, iter_reg, p_reg, branch_mask);
            AscendC::MicroAPI::Adds(const_reg, iter_reg, (T)K0_B[j], branch_mask);
        }

        // result_big = exp(-x) * (0.5 * (b - p)) / sqrt(x)
        AscendC::MicroAPI::Sub(big_dst_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(big_dst_reg, big_dst_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Muls(factor_reg, src_reg, (T)(-1), branch_mask);
        AscendC::MicroAPI::Exp(factor_reg, factor_reg, branch_mask);
        AscendC::MicroAPI::Mul(big_dst_reg, big_dst_reg, factor_reg, branch_mask);
        AscendC::MicroAPI::Sqrt(factor_reg, src_reg, branch_mask);
        AscendC::MicroAPI::Div(big_dst_reg, big_dst_reg, factor_reg, branch_mask);

        AscendC::MicroAPI::Select(dst_reg, big_dst_reg, small_dst_reg, branch_mask);

        // // Store output
        AscendC::MicroAPI::StoreAlign(dst + i * vl_size, dst_reg, mask);
    }
}

template <typename T>
__aicore__ inline void ModifiedBesselK0Extend(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                                           const LocalTensor<uint8_t>& sharedTmpBuffer,
                                           const uint32_t calcount) {
    static_assert(SupportType<T, float>(), "Current data type is  not supported on current device!");
    VF_CALL<ModifiedBesselK0ImplVF<T>>((__ubuf__ T*)dst.GetPhyAddr(),
                                        (__ubuf__ T*)src.GetPhyAddr(),
                                        calcount);
}

#endif  // __ASCENDC_API_REGBASE_MODIFIED_BESSEL_K0_H__

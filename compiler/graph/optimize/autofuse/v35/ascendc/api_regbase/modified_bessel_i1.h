/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_REGBASE_MODIFIED_BESSEL_I1_H__
#define __ASCENDC_API_REGBASE_MODIFIED_BESSEL_I1_H__

constexpr float I1_A[29] = {
    +2.77791411276104639959e-18, -2.11142121435816608115e-17,
    +1.55363195773620046921e-16, -1.10559694773538630805e-15,
    +7.60068429473540693410e-15, -5.04218550472791168711e-14,
    +3.22379336594557470981e-13, -1.98397439776494371520e-12,
    +1.17361862988909016308e-11, -6.66348972350202774223e-11,
    +3.62559028155211703701e-10, -1.88724975172282928790e-09,
    +9.38153738649577178388e-09, -4.44505912879632808065e-08,
    +2.00329475355213526229e-07, -8.56872026469545474066e-07,
    +3.47025130813767847674e-06, -1.32731636560394358279e-05,
    +4.78156510755005422638e-05, -1.61760815825896745588e-04,
    +5.12285956168575772895e-04, -1.51357245063125314899e-03,
    +4.15642294431288815669e-03, -1.05640848946261981558e-02,
    +2.47264490306265168283e-02, -5.29459812080949914269e-02,
    +1.02643658689847095384e-01, -1.76416518357834055153e-01,
    +2.52587186443633654823e-01,
};

constexpr float I1_B[25] = {
    +7.51729631084210481353e-18, +4.41434832307170791151e-18,
    -4.65030536848935832153e-17, -3.20952592199342395980e-17,
    +2.96262899764595013876e-16, +3.30820231092092828324e-16,
    -1.88035477551078244854e-15, -3.81440307243700780478e-15,
    +1.04202769841288027642e-14, +4.27244001671195135429e-14,
    -2.10154184277266431302e-14, -4.08355111109219731823e-13,
    -7.19855177624590851209e-13, +2.03562854414708950722e-12,
    +1.41258074366137813316e-11, +3.25260358301548823856e-11,
    -1.89749581235054123450e-11, -5.58974346219658380687e-10,
    -3.83538038596423702205e-09, -2.63146884688951950684e-08,
    -2.51223623787020892529e-07, -3.88256480887769039346e-06,
    -1.10588938762623716291e-04, -9.76109749136146840777e-03,
    +7.78576235018280120474e-01,
};

template <typename T>
__aicore__ inline void ModifiedBesselI1ImplVF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t calc_cnt) {
    uint32_t vl_size = static_cast<uint32_t>(GetVecLen() / sizeof(T));
    uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(calc_cnt, vl_size));

    AscendC::MicroAPI::RegTensor<T> src_reg, abs_x_reg, factor_reg, x_factor_reg, const_reg, iter_reg;
    AscendC::MicroAPI::RegTensor<T> p_reg, q_reg, small_dst_reg, big_dst_reg, dst_reg;
    AscendC::MicroAPI::MaskReg mask, branch_mask;

    for (uint16_t i = 0U; i < repeat_time; ++i) {
        mask = AscendC::AscendC::MicroAPI::UpdateMask<T>(calc_cnt);
        AscendC::MicroAPI::LoadAlign(src_reg, src + i * vl_size);

        AscendC::MicroAPI::Abs(abs_x_reg, src_reg, mask);

        AscendC::MicroAPI::Compares<T, CMPMODE::LE>(branch_mask, abs_x_reg, (T)8.0, mask);

        // ===== Small branch: |x| <= 8.0 =====
        AscendC::MicroAPI::Duplicate(p_reg, (T)0.0, branch_mask);
        AscendC::MicroAPI::Duplicate(q_reg, (T)0.0, branch_mask);
        // x_factor = |x|/2 - 2
        AscendC::MicroAPI::Muls(x_factor_reg, abs_x_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, I1_A[0], branch_mask);

        for (uint16_t j = 1U; j < 29U; ++j) {
            AscendC::MicroAPI::Adds(p_reg, q_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Adds(q_reg, const_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Mul(iter_reg, x_factor_reg, q_reg, branch_mask);
            AscendC::MicroAPI::Sub(iter_reg, iter_reg, p_reg, branch_mask);
            AscendC::MicroAPI::Adds(const_reg, iter_reg, (T)I1_A[j], branch_mask);
        }

        // result_small = 0.5 * (a - p) * x * exp(|x|)
        AscendC::MicroAPI::Exp(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Sub(small_dst_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(small_dst_reg, small_dst_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Mul(small_dst_reg, small_dst_reg, src_reg, branch_mask);
        AscendC::MicroAPI::Mul(small_dst_reg, small_dst_reg, factor_reg, branch_mask);

        // ===== Large branch: |x| > 8.0 =====
        AscendC::MicroAPI::Compares<T, CMPMODE::GT>(branch_mask, abs_x_reg, (T)8.0, mask);

        // x_factor = 32/|x| - 2
        AscendC::MicroAPI::Duplicate(x_factor_reg, (T)32, branch_mask);
        AscendC::MicroAPI::Div(x_factor_reg, x_factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Adds(x_factor_reg, x_factor_reg, (T)(-2.0), branch_mask);

        AscendC::MicroAPI::Duplicate(const_reg, (T)I1_B[0], branch_mask);
        for (uint16_t j = 1U; j < 25U; ++j) {
            AscendC::MicroAPI::Adds(p_reg, q_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Adds(q_reg, const_reg, (T)0.0, branch_mask);
            AscendC::MicroAPI::Mul(iter_reg, x_factor_reg, q_reg, branch_mask);
            AscendC::MicroAPI::Sub(iter_reg, iter_reg, p_reg, branch_mask);
            AscendC::MicroAPI::Adds(const_reg, iter_reg, (T)I1_B[j], branch_mask);
        }

        // result_big = sign(x) * exp(|x|) * (0.5 * (b - p)) / sqrt(|x|)
        AscendC::MicroAPI::Exp(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Sub(big_dst_reg, const_reg, p_reg, branch_mask);
        AscendC::MicroAPI::Muls(big_dst_reg, big_dst_reg, (T)0.5, branch_mask);
        AscendC::MicroAPI::Mul(big_dst_reg, big_dst_reg, factor_reg, branch_mask);
        AscendC::MicroAPI::Sqrt(factor_reg, abs_x_reg, branch_mask);
        AscendC::MicroAPI::Div(big_dst_reg, big_dst_reg, factor_reg, branch_mask);

        AscendC::MicroAPI::Duplicate(x_factor_reg, (T)1, branch_mask);
        AscendC::MicroAPI::Duplicate(const_reg, (T)(-1), branch_mask);
        AscendC::MicroAPI::Compares<T, CMPMODE::LT>(branch_mask, src_reg, (T)0.0, branch_mask);
        AscendC::MicroAPI::Select(factor_reg, const_reg, x_factor_reg, branch_mask);
        AscendC::MicroAPI::Mul(big_dst_reg, big_dst_reg, factor_reg, mask);

        AscendC::MicroAPI::Compares<T, CMPMODE::GT>(branch_mask, abs_x_reg, (T)8.0, mask);
        AscendC::MicroAPI::Select(dst_reg, big_dst_reg, small_dst_reg, branch_mask);

        // Store output
        AscendC::MicroAPI::StoreAlign(dst + i * vl_size, dst_reg, mask);
    }
}

template <typename T>
__aicore__ inline void ModifiedBesselI1Extend(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                                           const LocalTensor<uint8_t>& sharedTmpBuffer,
                                           const uint32_t calcount) {
    static_assert(SupportType<T, float>(), "Current data type is  not supported on current device!");
    VF_CALL<ModifiedBesselI1ImplVF<T>>((__ubuf__ T*)dst.GetPhyAddr(),
                                        (__ubuf__ T*)src.GetPhyAddr(),
                                        calcount);
}

#endif  // __ASCENDC_API_REGBASE_MODIFIED_BESSEL_I1_H__

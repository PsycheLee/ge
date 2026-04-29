/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include "kernel_tensor.h"
#include "kernel_basic_intf.h"
#include "kernel_pop_stack_buffer.h"
#include "kernel_tiling/kernel_tiling.h"
#include "igammac.h"
// #include "digamma_common_basic_impl.h"
// #include "../../common/check.h"

// ====================NOTE=====================
// Most current device doesn't support Mask Merging Mode
// To avoid this, Copy to tmpReg, after compute, Copy back to dstReg
// ====================NOTE=====================
namespace AscendC {
namespace IGammaInternal{
template <typename T>
__simd_vf__ inline void IgammaImplXgt1p0AndGtA(__ubuf__ T* dstUb, __ubuf__ T* src0Ub, __ubuf__ T* src1Ub,
__ubuf__ float* workUb, const uint32_t calCount)
{
    Reg::MaskReg fullMask, tmpMask, xMask, mask1, mask2;
    Reg::RegTensor<T> src0Reg, src1Reg, dstReg, lgammaReg, powReg, tmpReg;

    uint32_t sreg = calCount;
    fullMask = Reg::UpdateMask<float>(sreg);

    Reg::LoadAlign(src0Reg, src0Ub);
    Reg::LoadAlign(src1Reg, src1Ub);
    Reg::LoadAlign(dstReg, dstUb);
    Reg::LoadAlign(lgammaReg, workUb);
    Reg::LoadAlign(powReg, workUb + 128);
    Reg::LoadAlign(mask1, workUb + 256);

    // x > 1 && x > a
    Reg::Compares<T, CMPMODE::GT>(xMask, src1Reg, 1.0f, fullMask);
    Reg::Compare<T, CMPMODE::GT>(tmpMask, src1Reg, src0Reg, fullMask);
    Reg::And(xMask, xMask, tmpMask, fullMask);

    //      x > 1.1     使用  1-igammac_helper_continued_fraction_float(a, x);
    Reg::Compares<T, CMPMODE::GT>(tmpMask, src1Reg, 1.1f, fullMask);
    Reg::And(mask2, mask1, xMask, fullMask);
    Reg::And(mask2, mask2, tmpMask, fullMask);
    IGammaCInternal::Igammac_helper_continued_fraction_float(tmpReg, src0Reg, src1Reg, lgammaReg, powReg, mask2);
    Reg::Muls(tmpReg, tmpReg, -1.0f, mask2);
    Reg::Adds(tmpReg, tmpReg, 1.0f, mask2);
    Reg::Select(dstReg, tmpReg, dstReg, mask2);

    //      x <= 1.1 使用 1-igammac_helper_series_complement_float(a, x);
    Reg::Not(tmpMask, tmpMask, fullMask);
    Reg::And(mask2, mask1, xMask, fullMask);
    Reg::And(mask2, mask2, tmpMask, fullMask);
    IGammaCInternal::Igammac_helper_series_complement_float(tmpReg, src0Reg, src1Reg, lgammaReg, mask2);
    Reg::Muls(tmpReg, tmpReg, -1.0f, mask2);
    Reg::Adds(tmpReg, tmpReg, 1.0f, mask2);
    Reg::Select(dstReg, tmpReg, dstReg, mask2);

    // store dst
    Reg::StoreAlign(dstUb, dstReg, fullMask);

    // store mask
    Reg::Not(xMask, xMask, fullMask);
    Reg::And(mask1, mask1, xMask, fullMask);
    Reg::StoreAlign(workUb + 256, mask1);
}

template <typename T>
__simd_vf__ inline void IgammaImplXother(__ubuf__ T* dstUb, __ubuf__ T* src0Ub, __ubuf__ T* src1Ub,
    __ubuf__ float* workUb, const uint32_t calCount)
{
    Reg::MaskReg fullMask, mask1, mask2;
    Reg::RegTensor<T> src0Reg, src1Reg, dstReg, lgammaReg, powReg, tmpReg;

    uint32_t sreg = calCount;
    fullMask = Reg::UpdateMask<float>(sreg);

    Reg::LoadAlign(src0Reg, src0Ub);
    Reg::LoadAlign(src1Reg, src1Ub);
    Reg::LoadAlign(dstReg, dstUb);
    Reg::LoadAlign(lgammaReg, workUb);
    Reg::LoadAlign(powReg, workUb + 128);
    Reg::LoadAlign(mask1, workUb + 256);

    IGammaCInternal::Igammac_helper_series_float(tmpReg, src0Reg, src1Reg, lgammaReg, powReg, mask1);
    Reg::Select(dstReg, tmpReg, dstReg, mask1);
    Reg::StoreAlign(dstUb, dstReg, fullMask);
}
} // namespace IGammaInternal

template <typename T>
__aicore__ inline void IgammaExtend(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const LocalTensor<uint8_t>& tmp, const uint32_t calCount)
{
    if ASCEND_IS_AIC {
        return;
    }
    static_assert(SupportType<T, float>(), "current data type is not supported on current device!");

    constexpr float lanczos_g = 6.024680040776729583740234375;
    constexpr uint32_t stride = GetVecLen() / sizeof(float);
    uint16_t repeatTime = calCount / stride;

    uint16_t tailNum = calCount % (GetVecLen() / sizeof(float));
    uint16_t tailCtrl = (tailNum == 0) ? 0 : 1;
    uint16_t offset = (repeatTime == 0) ? 0 : repeatTime;

    __ubuf__ T* dstUb = (__ubuf__ T*)dst.GetPhyAddr();
    __ubuf__ T* src0Ub = (__ubuf__ T*)src0.GetPhyAddr();
    __ubuf__ T* src1Ub = (__ubuf__ T*)src1.GetPhyAddr();
    __ubuf__ float* workUb = (__ubuf__ float*)tmp.GetPhyAddr();

    LocalTensor<float> LgammaLocal = tmp.ReinterpretCast<float>();
    LocalTensor<float> DivLocal = tmp[256].ReinterpretCast<float>();
    LocalTensor<float> PowLocal = tmp[512].ReinterpretCast<float>();
    LocalTensor<float> tmpLocal = tmp[768].ReinterpretCast<float>();

    for (uint16_t i = 0; i < repeatTime; ++i) {
        __ubuf__ T* dstChunkUb = dstUb + i * stride;
        __ubuf__ T* src0ChunkUb = src0Ub + i * stride;
        __ubuf__ T* src1ChunkUb = src1Ub + i * stride;

        Lgamma(LgammaLocal, src0[64 * i], 64);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Adds(tmpLocal, src0[64 * i], lanczos_g - 0.5f, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(DivLocal, src1[64 * i], tmpLocal, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Power(PowLocal, DivLocal, src0[64 * i], 64);
        AscendC::PipeBarrier<PIPE_V>();

        IGammaCInternal::IgammaCImplPreJudge<T, true>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb, 64);
        IGammaCInternal::IgammaCImplAsymptoticMask<T>(src0ChunkUb, src1ChunkUb, workUb, 64);
        IGammaCInternal::IgammaCImplAsymptotic<T, true>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb);
        IGammaInternal::IgammaImplXgt1p0AndGtA<T>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb, 64);
        IGammaInternal::IgammaImplXother<T>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb, 64);
    }

    for (uint16_t i = 0; i < tailCtrl; ++i) {
        __ubuf__ T* dstChunkUb = dstUb + offset * stride;
        __ubuf__ T* src0ChunkUb = src0Ub + offset * stride;
        __ubuf__ T* src1ChunkUb = src1Ub + offset * stride;

        Lgamma(LgammaLocal, src0[64 * offset], tailNum);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Adds(tmpLocal, src0[64 * offset], lanczos_g - 0.5f, tailNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(DivLocal, src1[64 * offset], tmpLocal, tailNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Power(PowLocal, DivLocal, src0[64 * offset], tailNum);
        AscendC::PipeBarrier<PIPE_V>();

        IGammaCInternal::IgammaCImplPreJudge<T, true>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb, tailNum);
        IGammaCInternal::IgammaCImplAsymptoticMask<T>(src0ChunkUb, src1ChunkUb, workUb, tailNum);
        IGammaCInternal::IgammaCImplAsymptotic<T, true>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb);
        IGammaInternal::IgammaImplXgt1p0AndGtA<T>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb, tailNum);
        IGammaInternal::IgammaImplXother<T>(dstChunkUb, src0ChunkUb, src1ChunkUb, workUb, tailNum);
    }
}
} // namespace AscendC

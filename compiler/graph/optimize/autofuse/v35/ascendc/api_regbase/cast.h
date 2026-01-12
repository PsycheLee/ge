/* *
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CAST_H
#define CAST_H
#include "kernel_operator.h"
using namespace AscendC;

template <typename InT, typename OutT>
__simd_callee__ inline constexpr AscendC::RoundMode GetCastRoundMode()
{
    bool getRint = SupportType<Tuple<OutT, InT>, Tuple<half, int16_t>, Tuple<bfloat16_t, float>>();
    bool getTrunc = SupportType<Tuple<OutT, InT>, Tuple<int32_t, bfloat16_t>, Tuple<float, int32_t>,
        Tuple<half, int32_t>, Tuple<float, float>, Tuple<int4x2_t, half>>();

    if (getRint) {
        return AscendC::RoundMode::CAST_RINT;
    }
    if (getTrunc) {
        return AscendC::RoundMode::CAST_TRUNC;
    }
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
    if constexpr (AscendC::IsSameType<InT, int64_t>::value && AscendC::SupportType<OutT, float>()) {
        return AscendC::RoundMode::CAST_RINT;
    }
    return AscendC::RoundMode::CAST_RINT;
}

template <typename InT, typename OutT>
__simd_callee__ inline void GenLoadInstr(MicroAPI::RegTensor<InT> &srcVreg, __ubuf__ InT *srcAddr)
{
    if constexpr (SupportType<InT, int4x2_t>() && sizeof(OutT) == 2) {
        MicroAPI::UnPack<uint16_t, uint8_t>((MicroAPI::RegTensor<uint16_t> &)srcVreg,
            (MicroAPI::RegTensor<uint8_t> &)srcVreg);
        MicroAPI::UnPack<uint32_t, uint16_t>((MicroAPI::RegTensor<uint32_t> &)srcVreg,
            (MicroAPI::RegTensor<uint16_t> &)srcVreg);
    } else if constexpr (sizeof(InT) == 1 && sizeof(OutT) == 2) {
        MicroAPI::DataCopy<InT, MicroAPI::LoadDist::DIST_UNPACK_B8>(srcVreg, srcAddr);
    } else if constexpr (sizeof(InT) == 2 && sizeof(OutT) == 4) {
        MicroAPI::DataCopy<InT, MicroAPI::LoadDist::DIST_UNPACK_B16>(srcVreg, srcAddr);
    } else if constexpr (sizeof(InT) == 1 && sizeof(OutT) == 4) {
        MicroAPI::DataCopy<InT, MicroAPI::LoadDist::DIST_UNPACK4_B8>(srcVreg, srcAddr);
    } else {
        MicroAPI::DataCopy(srcVreg, srcAddr);
    }
}


template <typename InT, typename OutT>
__simd_callee__ inline void GenStoreInstr(__ubuf__ OutT *dstAddr, MicroAPI::RegTensor<OutT> &dstVreg,
    MicroAPI::MaskReg &maskReg)
{
    if constexpr (SupportType<OutT, int4x2_t>() && sizeof(InT) == 2) {
        MicroAPI::Pack<uint16_t, uint32_t>((MicroAPI::RegTensor<uint16_t> &)dstVreg,
            (MicroAPI::RegTensor<uint32_t> &)dstVreg);
        MicroAPI::Pack<uint8_t, uint16_t>((MicroAPI::RegTensor<uint8_t> &)dstVreg,
            (MicroAPI::RegTensor<uint16_t> &)dstVreg);
    } else if constexpr (sizeof(OutT) == 1 && sizeof(InT) == 2) {
        MicroAPI::DataCopy<OutT, MicroAPI::StoreDist::DIST_PACK_B16>(dstAddr, dstVreg, maskReg);
    } else if constexpr (sizeof(OutT) == 2 && sizeof(InT) == 4) {
        MicroAPI::DataCopy<OutT, MicroAPI::StoreDist::DIST_PACK_B32>(dstAddr, dstVreg, maskReg);
    } else if constexpr (sizeof(OutT) == 1 && sizeof(InT) == 4) {
        MicroAPI::DataCopy<OutT, MicroAPI::StoreDist::DIST_PACK4_B32>(dstAddr, dstVreg, maskReg);
    } else {
        MicroAPI::DataCopy(dstAddr, dstVreg, maskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendCommon(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait castTrait0 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, roundMode};
    static constexpr MicroAPI::CastTrait castTrait1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
        MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::MaskReg stMaskReg, exMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        if constexpr (sizeof(InT) < sizeof(OutT)) {
            stMaskReg = MicroAPI::UpdateMask<OutT>(sreg);
        } else {
            stMaskReg = MicroAPI::UpdateMask<InT>(sreg);
        }
        if constexpr ((SupportType<OutT, int4x2_t>() && sizeof(InT) == 2)) {
            MicroAPI::MaskPack(stMaskReg, stMaskReg);
        }
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        if constexpr (std::is_same_v<InT, int32_t> && std::is_same_v<OutT, half>) {
            MicroAPI::Cast<float, InT, castTrait0>((MicroAPI::RegTensor<float> &)dstVreg, srcVreg, exMaskReg);
            MicroAPI::Cast<OutT, float, castTrait0>(dstVreg, (MicroAPI::RegTensor<float> &)dstVreg, exMaskReg);
        } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) {
            MicroAPI::Truncate<InT, roundMode>(dstVreg, srcVreg, exMaskReg);
        } else if constexpr (std::is_same_v<InT, bfloat16_t> && std::is_same_v<OutT, float>) {
            MicroAPI::Cast<OutT, InT, castTrait1>(dstVreg, srcVreg, exMaskReg);
        } else {
            MicroAPI::Cast<OutT, InT, castTrait0>(dstVreg, srcVreg, exMaskReg);
        }
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendB4(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait cast_trait = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, roundMode };

    MicroAPI::MaskReg ldMaskReg, stMaskReg, exMaskReg, dumpMaskReg;
    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        if constexpr (sizeof(InT) < sizeof(OutT)) {
            stMaskReg = MicroAPI::UpdateMask<OutT>(sreg);
            exMaskReg = stMaskReg;
            MicroAPI::MaskPack(ldMaskReg, stMaskReg);
            if constexpr ((SupportType<OutT, int4x2_t>() && sizeof(InT) == 2)) {
                MicroAPI::MaskPack(ldMaskReg, ldMaskReg);
                MicroAPI::MaskUnPack(stMaskReg, ldMaskReg);
                MicroAPI::MaskUnPack(exMaskReg, stMaskReg);
                MicroAPI::MaskInterleave<uint16_t>(stMaskReg, dumpMaskReg, stMaskReg, stMaskReg);
            }
        } else if constexpr (sizeof(InT) > sizeof(OutT)) {
            ldMaskReg = MicroAPI::UpdateMask<InT>(sreg);
            exMaskReg = ldMaskReg;
            MicroAPI::MaskPack(stMaskReg, ldMaskReg);
            if constexpr ((SupportType<OutT, int4x2_t>() && sizeof(InT) == 2)) {
                MicroAPI::MaskPack(stMaskReg, stMaskReg);
            }
        }
        if constexpr (std::is_same_v<InT, int4x2_t>) {
            GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i / 2);
        } else {
            GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        }
        MicroAPI::Cast<OutT, InT, cast_trait>(dstVreg, srcVreg, exMaskReg);
        if constexpr (std::is_same_v<OutT, int4x2_t>) {
            GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i / 2, dstVreg, stMaskReg);
        } else {
            GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
        }
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendB8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait cast_trait_in = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, GetCastRoundMode<InT, half>()};
    static constexpr MicroAPI::CastTrait cast_trait_out = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, GetCastRoundMode<half, OutT>()};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::RegTensor<half> tmpVreg;
    MicroAPI::MaskReg ldMaskReg, stMaskReg, exMaskReg, dumpMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    if constexpr (sizeof(OutT) == sizeof(float)) {
        sreg = sreg * 2;
    }

    for (uint32_t i = 0; i < repeatTimes; i++) {
        stMaskReg = MicroAPI::UpdateMask<half>(sreg);
        GenLoadInstr<InT, half>(srcVreg, srcUb + innerLoopStride * i);
        MicroAPI::Cast<half, InT, cast_trait_in>(tmpVreg, srcVreg, exMaskReg);
        if constexpr (sizeof(half) < sizeof(OutT)) {
            MicroAPI::UnPack<uint32_t, uint16_t>((MicroAPI::RegTensor<uint32_t> &)tmpVreg,
                (MicroAPI::RegTensor<uint16_t> &)tmpVreg);
        }
        MicroAPI::Cast<OutT, half, cast_trait_out>(dstVreg, tmpVreg, exMaskReg);
        if constexpr (SupportType<OutT, int4x2_t>()) {
            GenStoreInstr<half, OutT>(dstUb + innerLoopStride * i / 2, dstVreg, stMaskReg);
        } else {
            GenStoreInstr<half, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
        }
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendInt8ToFloat(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait castTrait = {MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::RegTensor<half> tmpVreg;
    MicroAPI::MaskReg stMaskReg, exMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        stMaskReg = MicroAPI::UpdateMask<OutT>(sreg);
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        MicroAPI::Cast<half, InT, castTrait>(tmpVreg, srcVreg, exMaskReg);
        MicroAPI::Cast<OutT, half, castTrait>(dstVreg, tmpVreg, exMaskReg);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendFloatToInt8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait castTraitFloatToHalf = {MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    static constexpr MicroAPI::CastTrait castTraitHalfToInt8 = {MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::RegTensor<half> tmpVreg;
    MicroAPI::MaskReg stMaskReg, exMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        stMaskReg = MicroAPI::UpdateMask<InT>(sreg);
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        MicroAPI::Cast<half, InT, castTraitFloatToHalf>(tmpVreg, srcVreg, exMaskReg);
        MicroAPI::Cast<OutT, half, castTraitHalfToInt8>(dstVreg, tmpVreg, exMaskReg);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendInt8ToInt16(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait castTrait = {MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::MaskReg stMaskReg, exMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        stMaskReg = MicroAPI::UpdateMask<OutT>(sreg);
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        MicroAPI::Cast<OutT, InT, castTrait>(dstVreg, srcVreg, exMaskReg);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendInt16ToInt8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait castTraitHalfToInt8 = {MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};

    static constexpr MicroAPI::CastTrait castTraitInt16ToHalf = {MicroAPI::RegLayout::UNKNOWN,
        MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::RegTensor<half> tmpVreg;
    MicroAPI::MaskReg stMaskReg, exMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        stMaskReg = MicroAPI::UpdateMask<InT>(sreg);
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        MicroAPI::Cast<half, InT, castTraitInt16ToHalf>(tmpVreg, srcVreg, exMaskReg);
        MicroAPI::Cast<OutT, half, castTraitHalfToInt8>(dstVreg, tmpVreg, exMaskReg);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendInt16ToUint8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait castTrait = {MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    uint32_t sreg = static_cast<uint32_t>(count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::MaskReg stMaskReg, exMaskReg;
    exMaskReg = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();

    for (uint32_t i = 0; i < repeatTimes; i++) {
        stMaskReg = MicroAPI::UpdateMask<InT>(sreg);
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        MicroAPI::Cast<OutT, InT, castTrait>(dstVreg, srcVreg, exMaskReg);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendB64(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait cast_trait = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, roundMode };
    uint32_t sreg = static_cast<uint32_t>(count);
    uint32_t b64_sreg = static_cast<uint32_t>(2 * count);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::RegTensor<uint32_t> zeroVreg, tmpVreg;
    MicroAPI::MaskReg maskReg, b64MaskReg;
    constexpr uint8_t elePerBlkInT = GetDataBlockSizeInBytes() / sizeof(InT);
    constexpr uint8_t elePerBlkOutT = GetDataBlockSizeInBytes() / sizeof(OutT);
    MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(zeroVreg, 0, fullMask);

    for (uint32_t i = 0; i < repeatTimes; i++) {
        maskReg = MicroAPI::UpdateMask<uint32_t>(sreg);
        b64MaskReg = MicroAPI::UpdateMask<uint32_t>(b64_sreg);
        if constexpr (sizeof(OutT) == sizeof(int64_t)) {
            MicroAPI::DataCopy((MicroAPI::RegTensor<uint32_t> &)srcVreg,
                (__ubuf__ uint32_t *&)srcUb + innerLoopStride * i);
            MicroAPI::Interleave((MicroAPI::RegTensor<uint32_t> &)srcVreg, tmpVreg,
                (MicroAPI::RegTensor<uint32_t> &)srcVreg, zeroVreg);
        } else {
            MicroAPI::DataCopy((MicroAPI::RegTensor<uint32_t> &)srcVreg,
                (__ubuf__ uint32_t *&)srcUb + innerLoopStride * i * 2);
        }
        MicroAPI::Cast<OutT, InT, cast_trait>(dstVreg, srcVreg, b64MaskReg);
        if constexpr (sizeof(OutT) == sizeof(int64_t)) {
            // MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_STORE>();
            MicroAPI::DataCopy<uint32_t>((__ubuf__ uint32_t *&)dstUb + innerLoopStride * i * 2,
                (MicroAPI::RegTensor<uint32_t> &)dstVreg, b64MaskReg);
        } else {
            MicroAPI::DeInterleave((MicroAPI::RegTensor<uint32_t> &)dstVreg, tmpVreg,
                (MicroAPI::RegTensor<uint32_t> &)dstVreg, zeroVreg);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_STORE>();
            MicroAPI::DataCopy((__ubuf__ uint32_t *&)dstUb + innerLoopStride * i,
                (MicroAPI::RegTensor<uint32_t> &)dstVreg, b64MaskReg);
        }
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendB64Transfer(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride)
{
    static constexpr MicroAPI::CastTrait cast_trait_in = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, GetCastRoundMode<InT, float>()};
    static constexpr MicroAPI::CastTrait cast_trait_out = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
        MicroAPI::MaskMergeMode::ZEROING, GetCastRoundMode<float, OutT>()};
    uint32_t sreg = static_cast<uint32_t>(count);
    uint32_t b64Sreg = static_cast<uint32_t>(count * 2);
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::RegTensor<float> midVreg;
    MicroAPI::RegTensor<uint32_t> zeroVreg, tmpVreg;
    MicroAPI::MaskReg b64MaskReg, b32MaskReg, maskReg;
    constexpr uint8_t elePerBlkInT = GetDataBlockSizeInBytes() / sizeof(InT);
    constexpr uint8_t elePerBlkOutT = GetDataBlockSizeInBytes() / sizeof(OutT);
    MicroAPI::MaskReg fullPreg = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(zeroVreg, 0, fullPreg);

    for (uint32_t i = 0; i < repeatTimes; i++) {
        b32MaskReg = MicroAPI::UpdateMask<uint32_t>(sreg);
        b64MaskReg = MicroAPI::UpdateMask<uint32_t>(b64Sreg);
        if constexpr (sizeof(InT) < sizeof(float)) {
            MicroAPI::MaskPack(maskReg, b32MaskReg);
            GenLoadInstr<InT, float>(srcVreg, srcUb + innerLoopStride * i);
            MicroAPI::Cast<float, InT, cast_trait_in>(midVreg, srcVreg, b64MaskReg);

            MicroAPI::Interleave((MicroAPI::RegTensor<uint32_t> &)midVreg, tmpVreg,
                (MicroAPI::RegTensor<uint32_t> &)midVreg, zeroVreg);
            MicroAPI::Cast<OutT, float, cast_trait_out>(dstVreg, midVreg, b64MaskReg);
            MicroAPI::DataCopy((__ubuf__ uint32_t *&)dstUb + innerLoopStride * i * 2,
                (MicroAPI::RegTensor<uint32_t> &)dstVreg, b64MaskReg);
        } else {
            MicroAPI::DataCopy((MicroAPI::RegTensor<uint32_t> &)srcVreg,
                (__ubuf__ uint32_t *&)srcUb + innerLoopStride * i * 2);
            MicroAPI::Cast<float, InT, cast_trait_in>(midVreg, srcVreg, b64MaskReg);
            MicroAPI::DeInterleave((MicroAPI::RegTensor<uint32_t> &)midVreg, tmpVreg,
                (MicroAPI::RegTensor<uint32_t> &)midVreg, zeroVreg);

            MicroAPI::MaskPack(maskReg, b64MaskReg);
            MicroAPI::Cast<OutT, float, cast_trait_out>(dstVreg, midVreg, b64MaskReg);
            GenStoreInstr<float, OutT>(dstUb + innerLoopStride * i, dstVreg, maskReg);
        }
    }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
inline __simd_vf__ void CastExtendInT(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride, uint32_t mainBlockCount, uint32_t tailCount, uint32_t offset,
    uint32_t singleMainBlockCtrl)
{
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg;
    MicroAPI::MaskReg mainBlockMask, tailBlockMask;
    mainBlockMask = MicroAPI::UpdateMask<InT>(mainBlockCount);
    tailBlockMask = MicroAPI::UpdateMask<InT>(tailCount);
    for (uint32_t i = 0; i < repeatTimes; i++) {
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, (MicroAPI::RegTensor<OutT> &)srcVreg, mainBlockMask);
        // unroll
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i + offset);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i + offset, (MicroAPI::RegTensor<OutT> &)srcVreg,
            mainBlockMask);
    }
    for (uint16_t j = 0; j < singleMainBlockCtrl; ++j) {
        GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * repeatTimes * 2);
        GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * repeatTimes * 2, (MicroAPI::RegTensor<OutT> &)srcVreg,
            mainBlockMask);
    }
    GenLoadInstr<InT, OutT>(srcVreg,
        srcUb + innerLoopStride * repeatTimes * 2 + singleMainBlockCtrl * innerLoopStride);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * repeatTimes * 2 + singleMainBlockCtrl * innerLoopStride,
        (MicroAPI::RegTensor<OutT> &)srcVreg, tailBlockMask);
}

template <typename InT>
inline __simd_callee__ void ProcessOneFullVecLen(MicroAPI::RegTensor<int16_t> &tmp16Vreg4,
                                                 MicroAPI::RegTensor<int16_t> &tmp16Vreg5, __ubuf__ InT *srcUb,
                                                 uint32_t i, uint32_t innerLoopStride, MicroAPI::MaskReg &fullMask) 
{
    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<int32_t> tmp32Vreg, tmp32Vreg1, tmp32Vreg2, tmp32Vreg3, tmp32Vreg4, tmp32Vreg5, tmp32Vreg6, tmp32Vreg7;
    MicroAPI::RegTensor<int16_t> tmp16Vreg, tmp16Vreg1, tmp16Vreg2, tmp16Vreg3, tmp16Vreg7;
    static constexpr MicroAPI::CastTrait castTrait0 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, 
                                                       MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait castTrait1 = {MicroAPI::RegLayout::ONE, MicroAPI::SatMode::SAT, 
                                                       MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    //s64->s32
    MicroAPI::DataCopy(srcVreg, srcUb + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait0>(tmp32Vreg, srcVreg, fullMask);
    MicroAPI::DataCopy(srcVreg, srcUb + 2 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait1>(tmp32Vreg2, srcVreg, fullMask);
    MicroAPI::Or(tmp32Vreg, tmp32Vreg, tmp32Vreg2, fullMask);

    MicroAPI::DataCopy(srcVreg, srcUb + 1 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait0>(tmp32Vreg1, srcVreg, fullMask);
    MicroAPI::DataCopy(srcVreg, srcUb + 3 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait1>(tmp32Vreg3, srcVreg, fullMask);
    MicroAPI::Or(tmp32Vreg1, tmp32Vreg1, tmp32Vreg3, fullMask);

    MicroAPI::DeInterleave(tmp32Vreg4, tmp32Vreg5, tmp32Vreg, tmp32Vreg1);

    MicroAPI::DataCopy(srcVreg, srcUb + 4 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait0>(tmp32Vreg, srcVreg, fullMask);
    MicroAPI::DataCopy(srcVreg, srcUb + 6 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait1>(tmp32Vreg2, srcVreg, fullMask);
    MicroAPI::Or(tmp32Vreg, tmp32Vreg, tmp32Vreg2, fullMask);   

    MicroAPI::DataCopy(srcVreg, srcUb + 5 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait0>(tmp32Vreg1, srcVreg, fullMask);
    MicroAPI::DataCopy(srcVreg, srcUb + 7 * innerLoopStride + 2 * GetVecLen() * i);
    MicroAPI::Cast<int32_t, InT, castTrait1>(tmp32Vreg3, srcVreg, fullMask);
    MicroAPI::Or(tmp32Vreg1, tmp32Vreg1, tmp32Vreg3, fullMask);  

    MicroAPI::DeInterleave(tmp32Vreg6, tmp32Vreg7, tmp32Vreg, tmp32Vreg1);

    //s32->s16
    MicroAPI::Cast<int16_t, int32_t, castTrait0>(tmp16Vreg, tmp32Vreg4, fullMask);
    MicroAPI::Cast<int16_t, int32_t, castTrait1>(tmp16Vreg1, tmp32Vreg6, fullMask);
    MicroAPI::Or(tmp16Vreg, tmp16Vreg, tmp16Vreg1, fullMask);   

    MicroAPI::Cast<int16_t, int32_t, castTrait0>(tmp16Vreg2, tmp32Vreg5, fullMask);
    MicroAPI::Cast<int16_t, int32_t, castTrait1>(tmp16Vreg3, tmp32Vreg7, fullMask);
    MicroAPI::Or(tmp16Vreg2, tmp16Vreg2, tmp16Vreg3, fullMask);  

    MicroAPI::DeInterleave(tmp16Vreg4, tmp16Vreg5, tmp16Vreg, tmp16Vreg2);
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_vf__ inline void CastExtendS64U8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                        uint32_t repeatTimesUnRoll, uint32_t innerLoopStride, uint32_t tailCount, 
                                        uint32_t repeatTimes, uint32_t tailBlockCtrl)
{
    static constexpr MicroAPI::CastTrait castTrait0 = { MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
        MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait castTrait1 = { MicroAPI::RegLayout::ONE, MicroAPI::SatMode::SAT,
        MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

    MicroAPI::RegTensor<InT> srcVreg;
    MicroAPI::RegTensor<OutT> dstVreg, dstGatherVreg, dstVreg1, dstVreg2, dstVreg3, dstVreg4, dstVreg5;
    MicroAPI::RegTensor<int32_t> tmp32Vreg, tmp32Vreg1, tmp32Vreg2, tmp32Vreg3, tmp32Vreg4, tmp32Vreg5, tmp32Vreg6,
        tmp32Vreg7;
    MicroAPI::RegTensor<int16_t> tmp16Vreg4, tmp16Vreg5, tmp16Vreg6, tmp16Vreg7;

    MicroAPI::MaskReg mainBlockMaskInT, mainBlockMaskOutT, tailBlockMaskOutT, fullMask;
    uint32_t mainBlockCountInT = innerLoopStride;
    uint32_t mainBlockCountOutT = innerLoopStride;
    mainBlockMaskInT = MicroAPI::UpdateMask<InT>(mainBlockCountInT);
    mainBlockMaskOutT = MicroAPI::UpdateMask<OutT>(mainBlockCountOutT);


    fullMask = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
    //Process 2*VL bytes per loop: 16 load, 2 store
    for (uint32_t i = 0; i < repeatTimesUnRoll; i++) {
        ProcessOneFullVecLen(tmp16Vreg4, tmp16Vreg5, srcUb, i, innerLoopStride, fullMask);
        ProcessOneFullVecLen(tmp16Vreg6, tmp16Vreg7, srcUb + GetVecLen(), i, innerLoopStride, fullMask);
        MicroAPI::Cast<uint8_t, int16_t, castTrait0>(dstVreg, tmp16Vreg4, fullMask);
        MicroAPI::Cast<uint8_t, int16_t, castTrait1>(dstVreg1, tmp16Vreg6, fullMask);
        MicroAPI::Or(dstVreg, dstVreg, dstVreg1, fullMask);

        MicroAPI::Cast<uint8_t, int16_t, castTrait0>(dstVreg2, tmp16Vreg5, fullMask);
        MicroAPI::Cast<uint8_t, int16_t, castTrait1>(dstVreg3, tmp16Vreg7, fullMask);
        MicroAPI::Or(dstVreg2, dstVreg2, dstVreg3, fullMask);
        MicroAPI::DeInterleave(dstVreg4, dstVreg5, dstVreg, dstVreg2);
        MicroAPI::DataCopy(dstUb + 2 * GetVecLen() * i, dstVreg4, fullMask);
        MicroAPI::DataCopy(dstUb + 2 * GetVecLen() * i + innerLoopStride * 8, dstVreg5, fullMask);
    }
    for (uint16_t j = 0; j < repeatTimes; ++j) {
        MicroAPI::DataCopy(srcVreg, srcUb + innerLoopStride * j + repeatTimesUnRoll * 2 * GetVecLen());
        MicroAPI::Cast<int32_t, InT, castTrait0>(tmp32Vreg, srcVreg, fullMask);
        MicroAPI::Cast<OutT, int32_t, castTrait0>(dstVreg, tmp32Vreg, fullMask);
        MicroAPI::GatherMask(dstGatherVreg, dstVreg, mainBlockMaskInT);
        MicroAPI::DataCopy(dstUb + innerLoopStride * j + repeatTimesUnRoll * 2 * GetVecLen(), dstGatherVreg, mainBlockMaskOutT);
    }
    for (uint16_t j = 0; j < tailBlockCtrl; ++j) {
        tailBlockMaskOutT = MicroAPI::UpdateMask<OutT>(tailCount);
        MicroAPI::DataCopy(
            srcVreg, srcUb + innerLoopStride * j + repeatTimesUnRoll * 2 * GetVecLen() + innerLoopStride * repeatTimes);
        MicroAPI::Cast<int32_t, InT, castTrait0>(tmp32Vreg, srcVreg, fullMask);
        MicroAPI::Cast<OutT, int32_t, castTrait0>(dstVreg, tmp32Vreg, fullMask);
        MicroAPI::GatherMask(dstGatherVreg, dstVreg, mainBlockMaskInT);
        MicroAPI::DataCopy(
            dstUb + innerLoopStride * j + repeatTimesUnRoll * 2 * GetVecLen() + innerLoopStride * repeatTimes,
            dstGatherVreg, tailBlockMaskOutT);
    }
}

template <auto func, typename InT, typename OutT, AscendC::RoundMode roundMode, uint8_t dim>
__aicore__ inline void CastExtendImpl(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride, const uint32_t (&output_dims)[dim],
    const uint32_t (&output_stride)[dim], const uint32_t (&input_stride)[dim])
{
    static_assert(dim == 1 || dim == 2, "CastExtend dim exceeds maximum 2");
    if constexpr (dim == 1) {
        func(dstUb, srcUb, count, repeatTimes, innerLoopStride);
    } else if constexpr (dim == 2) {
        uint32_t loop_num = uint32_t(output_dims[0]);
        for (uint32_t i = 0; i < loop_num; i++) {
            if constexpr (std::is_same_v<InT, int4x2_t>) {
                func(dstUb + i * output_stride[0], srcUb + i * input_stride[0] / 2, count, repeatTimes,
                    innerLoopStride);
            } else if constexpr (std::is_same_v<OutT, int4x2_t>) {
                func(dstUb + i * output_stride[0] / 2, srcUb + i * input_stride[0], count, repeatTimes,
                    innerLoopStride);
            } else {
                func(dstUb + i * output_stride[0], srcUb + i * input_stride[0], count, repeatTimes, innerLoopStride);
            }
        }
    }
}

template <auto func, typename InT, typename OutT, AscendC::RoundMode roundMode, uint8_t dim>
__aicore__ inline void CastExtendImplOptimize(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
    uint32_t repeatTimes, uint32_t innerLoopStride, const uint32_t (&output_dims)[dim],
    const uint32_t (&output_stride)[dim], const uint32_t (&input_stride)[dim])
{
    static_assert(dim == 1 || dim == 2, "CastExtend dim exceeds maximum 2");
    const uint32_t mainBlockCount = innerLoopStride;
    uint32_t tailCount = count % innerLoopStride;
    uint32_t repeatTime = count / innerLoopStride;
    if (tailCount == 0 && repeatTime > 0) {
        repeatTime--;
        tailCount += innerLoopStride;
    }
    uint32_t repeatTimesUnRoll = repeatTime / 2;
    uint32_t singleMainBlockCtrl = repeatTime % 2;
    uint32_t offset = repeatTimesUnRoll * innerLoopStride;
    if constexpr (dim == 1) {
        func(dstUb, srcUb, count, repeatTimesUnRoll, innerLoopStride, mainBlockCount, tailCount, offset,
            singleMainBlockCtrl);
    } else if constexpr (dim == 2) {
        uint32_t loop_num = uint32_t(output_dims[0]);
        for (uint32_t i = 0; i < loop_num; i++) {
            if constexpr (std::is_same_v<InT, int4x2_t>) {
                func(dstUb + i * output_stride[0], srcUb + i * input_stride[0] / 2, count, repeatTimesUnRoll,
                    innerLoopStride, mainBlockCount, tailCount, offset, singleMainBlockCtrl);
            } else if constexpr (std::is_same_v<OutT, int4x2_t>) {
                func(dstUb + i * output_stride[0] / 2, srcUb + i * input_stride[0], count, repeatTimesUnRoll,
                    innerLoopStride, mainBlockCount, tailCount, offset, singleMainBlockCtrl);
            } else {
                func(dstUb + i * output_stride[0], srcUb + i * input_stride[0], count, repeatTimesUnRoll,
                    innerLoopStride, mainBlockCount, tailCount, offset, singleMainBlockCtrl);
            }
        }
    }
}

template <auto func, typename InT, typename OutT, AscendC::RoundMode roundMode, uint8_t dim>
__aicore__ inline void CastExtendImplOptimizeS64U8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                    uint32_t innerLoopStride, const uint32_t (&output_dims)[dim],
                                                    const uint32_t (&output_stride)[dim], const uint32_t (&input_stride)[dim])
{
    static_assert(dim == 1 || dim == 2, "CastExtend dim exceeds maximum 2");
    const uint32_t mainBlockCount = innerLoopStride;
    uint32_t tailCount = count % innerLoopStride;
    uint32_t repeatTimesUnRoll = count / (2 * GetVecLen());
    uint32_t repeatTimes = (count % (2 * GetVecLen())) / innerLoopStride;
    uint32_t tailBlockCtrl = (tailCount + count -1) / count;
    if constexpr (dim == 1) {
        func(dstUb, srcUb, count, repeatTimesUnRoll, innerLoopStride, tailCount, repeatTimes, tailBlockCtrl);
    } else if constexpr (dim == 2) {
        uint32_t loop_num = uint32_t(output_dims[0]);
        for (uint32_t i = 0; i < loop_num; i++) {
            func(dstUb + i * output_stride[0], srcUb + i * input_stride[0], count, repeatTimesUnRoll, innerLoopStride, tailCount, repeatTimes, tailBlockCtrl);
        }
    }
}

template <typename InT, typename OutT, uint8_t dim>
__aicore__ inline void CastExtend(const AscendC::LocalTensor<OutT> &dst, const AscendC::LocalTensor<InT> &src,
    const uint32_t (&output_dims)[dim], const uint32_t (&output_stride)[dim], const uint32_t (&input_stride)[dim])
{
    constexpr AscendC::RoundMode roundMode = GetCastRoundMode<InT, OutT>();
    __ubuf__ InT *srcUb = (__ubuf__ InT *)src.GetPhyAddr();
    __ubuf__ OutT *dstUb = (__ubuf__ OutT *)dst.GetPhyAddr();

    uint32_t count = output_dims[dim - 1];
    constexpr uint32_t repeatStrideSrc = static_cast<uint32_t>(GetVecLen() / sizeof(InT));
    constexpr uint32_t repeatStrideDst = static_cast<uint32_t>(GetVecLen() / sizeof(OutT));
    uint32_t innerLoopStride = repeatStrideSrc > repeatStrideDst ? repeatStrideDst : repeatStrideSrc;
    uint32_t repeatTimes = static_cast<uint32_t>((count + innerLoopStride - 1) / innerLoopStride);

    constexpr bool b4Cast = SupportType<Tuple<OutT, InT>, Tuple<half, int4x2_t>, Tuple<int4x2_t, half>>();

    constexpr bool b8Cast =
        AscendC::IsSameType<InT, uint8_t>::value && AscendC::SupportType<OutT, float, int32_t, int16_t, int4x2_t>();

    constexpr bool b64Cast = SupportType<Tuple<OutT, InT>, Tuple<float, int64_t>, Tuple<int64_t, float>,
        Tuple<int32_t, int64_t>, Tuple<int64_t, int32_t>>();

    constexpr bool b64CastWithTransfer = SupportType<Tuple<OutT, InT>, Tuple<half, int64_t>, Tuple<int64_t, half>>();

    constexpr bool castWithSameBit = SupportType<Tuple<OutT, InT>, Tuple<uint8_t, int8_t>, Tuple<uint16_t, int16_t>,
        Tuple<int16_t, uint16_t>, Tuple<uint32_t, int32_t>, Tuple<int32_t, uint32_t>,
        Tuple<uint64_t, int64_t>, Tuple<int64_t, uint64_t>>();

    constexpr bool u8s8Cast = SupportType<Tuple<OutT, InT>, Tuple<int8_t, uint8_t>>();
    constexpr bool s64U8Cast = SupportType<Tuple<OutT, InT>, Tuple<uint8_t, int64_t>>();

    if constexpr (b4Cast) {
        constexpr auto func = CastExtendB4<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (b8Cast) {
        if constexpr (AscendC::IsSameType<InT, uint8_t>::value && (AscendC::SupportType<OutT, int4x2_t>())) {
            innerLoopStride = static_cast<uint32_t>(GetVecLen() / sizeof(half));
            repeatTimes = static_cast<uint32_t>((count + innerLoopStride - 1) / innerLoopStride);
        }
        constexpr auto func = CastExtendB8<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (b64CastWithTransfer) {
        constexpr auto func = CastExtendB64Transfer<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (b64Cast) {
        constexpr auto func = CastExtendB64<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (castWithSameBit) {
        constexpr auto func = CastExtendInT<InT, OutT, roundMode>;
        CastExtendImplOptimize<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride, output_dims, 
            output_stride, input_stride);
    } else if constexpr (s64U8Cast) {
        constexpr auto func = CastExtendS64U8<InT, OutT, roundMode>;
        CastExtendImplOptimizeS64U8<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, innerLoopStride, output_dims, 
        output_stride, input_stride);
    } else if constexpr (u8s8Cast) {
        if constexpr (dim == 1) {
            constexpr auto func = CastExtendInT<InT, OutT, roundMode>;
            CastExtendImplOptimize<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes,
                innerLoopStride, output_dims, output_stride, input_stride);
        } else {
            innerLoopStride = static_cast<uint32_t>(GetVecLen() / sizeof(half));
            repeatTimes = static_cast<uint32_t>((count + innerLoopStride - 1) / innerLoopStride);
            constexpr auto func = CastExtendB8<InT, OutT, roundMode>;
            CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
                output_dims, output_stride, input_stride);
        }
    } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<float, int8_t>>()) {
        constexpr auto func = CastExtendInt8ToFloat<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int8_t, float>>()) {
        constexpr auto func = CastExtendFloatToInt8<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int16_t, int8_t>>()) {
        constexpr auto func = CastExtendInt8ToInt16<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int8_t, int16_t>>()) {
        constexpr auto func = CastExtendInt16ToInt8<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<uint8_t, int16_t>>()) {
        constexpr auto func = CastExtendInt16ToUint8<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    } else {
        constexpr auto func = CastExtendCommon<InT, OutT, roundMode>;
        CastExtendImpl<func, InT, OutT, roundMode, dim>(dstUb, srcUb, count, repeatTimes, innerLoopStride,
            output_dims, output_stride, input_stride);
    }
}
#endif
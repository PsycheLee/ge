/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_FLOOR_DIV_H
#define __ASCENDC_API_REGBASE_FLOOR_DIV_H

#include "kernel_operator.h"

template <typename T>
__aicore__ inline void FloorDivImplVF(__ubuf__ T* dst, __ubuf__ T* src1, __ubuf__ T* src2, uint32_t count, uint16_t repeat_time)
{
    constexpr uint32_t oneRepElm = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(T));
    AscendC::MicroAPI::RegTensor<T> srcVreg1;
    AscendC::MicroAPI::RegTensor<T> srcVreg2;
    AscendC::MicroAPI::RegTensor<T> dstVreg;
    AscendC::MicroAPI::MaskReg mask;
    for (uint16_t i = 0; i < repeat_time; i++) {
        mask = AscendC::MicroAPI::UpdateMask<T>(count);
        AscendC::MicroAPI::DataCopy(srcVreg1, src1 + i * oneRepElm);
        AscendC::MicroAPI::DataCopy(srcVreg2, src2 + i * oneRepElm);
        AscendC::MicroAPI::Div(dstVreg, srcVreg1, srcVreg2, mask);
        AscendC::MicroAPI::Truncate<T, AscendC::RoundMode::CAST_FLOOR>(dstVreg, dstVreg, mask);
        AscendC::MicroAPI::DataCopy(dst + i * oneRepElm, dstVreg, mask);
    }
}

template <typename T>
__aicore__ inline void FloorDivExtend(const AscendC::LocalTensor<T>& dst, const AscendC::LocalTensor<T>& src1,
    const AscendC::LocalTensor<T>& src2, const uint32_t size, AscendC::LocalTensor<uint8_t>& tmp_buf)
{
    constexpr uint32_t oneRepElm = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(T));
    uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(size, oneRepElm));
    VF_CALL<FloorDivImplVF<T>>((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)src1.GetPhyAddr(),
        (__ubuf__ T*)src2.GetPhyAddr(), size, repeat_time);
}

#endif  // __ASCENDC_API_REGBASE_FLOOR_DIV_H

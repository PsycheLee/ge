/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REDUCEINIT_H
#define REDUCEINIT_H
#include "kernel_operator.h"
using namespace AscendC;

#ifndef INFINITY
#define INFINITY (1.0f / 0.0f)
#endif

constexpr int32_t kReduceOpMin = 0;
constexpr int32_t kReduceOpMax = 1;
constexpr int32_t kReduceOpSum = 2;
constexpr int32_t kReduceOpProd = 3;
constexpr int32_t kReduceOpAny = 4;
constexpr int32_t kReduceOpAll = 5;
constexpr int32_t kReduceOpMean = 6;

template <typename T, int reduce_type>
inline __aicore__ T GetPaddingValue() {
    T paddingValue = 1;
    if constexpr (reduce_type == kReduceOpMin) {
        paddingValue = INFINITY;
    } else if constexpr (reduce_type == kReduceOpMax) {
        paddingValue = -INFINITY;
    } else if constexpr (reduce_type == kReduceOpSum) {
        paddingValue = T(0);
    } else if constexpr (reduce_type == kReduceOpProd) {
        paddingValue = T(1);
    } else if constexpr (reduce_type == kReduceOpAny) {
        paddingValue = T(0);
    } else if constexpr (reduce_type == kReduceOpAll) {
        paddingValue = T(1);
    } else if constexpr (reduce_type ==kReduceOpMean) {
        paddingValue = T(0);
    }
    return paddingValue;
}

template <typename T>
__aicore__ inline void ReduceInitAlignImpl(__local_mem__ T* dstUb, uint32_t repeatTimesAlign, uint32_t pad_length_total,
                                      uint32_t inner_r_offset, uint32_t stride_element, uint32_t tail_pad_count, uint32_t tail_ctrl,
                                      T padValue, uint32_t dim_a, uint32_t dim_r) {
    MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<T, MicroAPI::MaskPattern::ALL>();
    // align
    MicroAPI::MaskReg mask;
    MicroAPI::RegTensor<T> padReg;
    MicroAPI::Duplicate<T, AscendC::MicroAPI::MaskMergeMode::MERGING>(padReg, padValue, fullMask);

    for (uint32_t j = 0; j < static_cast<uint32_t>(dim_a); ++j) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(repeatTimesAlign); ++i) {
            MicroAPI::DataCopy<T>(dstUb + inner_r_offset + i * stride_element + j * dim_r, padReg, fullMask);
        }
    }

    mask = AscendC::MicroAPI::UpdateMask<T>(tail_pad_count);
    for (uint32_t i = 0; i < static_cast<uint32_t>(tail_ctrl); ++i) {
        for (uint32_t j = 0; j < static_cast<uint32_t>(dim_a); ++j) {
            MicroAPI::DataCopy<T>(dstUb + inner_r_offset + repeatTimesAlign * stride_element + j * dim_r, padReg, mask);
        }
    }
}

template <typename T>
__aicore__ inline void ReduceInitUnalignImpl(__local_mem__ T* dstUb, uint32_t repeatTimesAlign, uint32_t pad_length_total,
                                      uint32_t inner_r_offset, uint32_t stride_element, uint32_t tail_pad_count, uint32_t tail_ctrl,
                                      T padValue, uint32_t dim_a, uint32_t dim_r, uint32_t sreg, uint32_t baseOffset, 
                                      uint32_t inner_r_repeat_times, uint32_t inner_r_up) {
    MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<T> srcVreg;
    MicroAPI::MaskReg preg_pad;
    MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(sreg);
    MicroAPI::MaskNot(preg_pad, preg, fullMask);
    uint32_t copy_out_num = inner_r_up - baseOffset;
    MicroAPI::MaskReg preg_out = AscendC::MicroAPI::UpdateMask<T>(copy_out_num);

    for (uint32_t j = 0; j < static_cast<uint32_t>(dim_a); ++j) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(inner_r_repeat_times); ++i) {
            MicroAPI::DataCopy<T>(srcVreg, dstUb + baseOffset + i * inner_r_up + j * dim_r);
            MicroAPI::Duplicate<T, AscendC::MicroAPI::MaskMergeMode::MERGING>(srcVreg, padValue, preg_pad);
            MicroAPI::DataCopy<T>(dstUb + baseOffset + i * inner_r_up + j * dim_r, srcVreg, preg_out);
        }
    } 
    ReduceInitAlignImpl<T>(dstUb, repeatTimesAlign, pad_length_total, inner_r_offset, stride_element, tail_pad_count, tail_ctrl, padValue, dim_a, dim_r);
}

template <typename T, int32_t ReduceType, bool isTailLast>
__aicore__ inline void ReduceInit(const LocalTensor<T> &dstTensor, const uint32_t dim_a, const uint32_t dim_r,
                                  const uint32_t dim_r_current, const uint32_t inner_r){
    static_assert(SupportType<T, half, float, uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, uint64_t, int64_t>());
    __local_mem__ T* dstUb = (__local_mem__ T*)dstTensor.GetPhyAddr();
    T padValue = GetPaddingValue<T, ReduceType>();
    bool is_inner_r_align = (inner_r * sizeof(T) % AscendC::ONE_BLK_SIZE == 0);
    // unalign 
    uint32_t baseOffset = (inner_r * sizeof(T) / AscendC::ONE_BLK_SIZE) * AscendC::ONE_BLK_SIZE;
    baseOffset = baseOffset / sizeof(T);
    uint32_t sreg = inner_r - baseOffset;
    uint32_t inner_r_up = (inner_r * sizeof(T) + AscendC::ONE_BLK_SIZE - 1) / AscendC::ONE_BLK_SIZE * AscendC::ONE_BLK_SIZE / sizeof(T);
    uint32_t inner_r_repeat_times = dim_r_current / inner_r_up;

    // align
    uint32_t pad_length_tail = dim_r -dim_r_current;
    uint32_t pad_length_head = dim_r_current % inner_r_up;
    uint32_t pad_length_total = pad_length_tail + pad_length_head;
    uint32_t repeatTimesAlign = pad_length_total * sizeof(T) / VECTOR_REG_WIDTH;
    uint32_t inner_r_offset = dim_r_current / inner_r_up * inner_r_up;
    uint32_t stride_element = VECTOR_REG_WIDTH / sizeof(T);
    uint32_t tail_pad_count = pad_length_total % stride_element;
    uint32_t tail_ctrl = (tail_pad_count == 0) ? 0 : 1;

    if (is_inner_r_align) {
        VF_CALL<ReduceInitAlignImpl<T>>(dstUb, repeatTimesAlign, pad_length_total, inner_r_offset, stride_element, tail_pad_count, tail_ctrl, padValue, dim_a, dim_r);
    } else {
        VF_CALL<ReduceInitUnalignImpl<T>>(dstUb, repeatTimesAlign, pad_length_total, inner_r_offset, stride_element, tail_pad_count, tail_ctrl, padValue, dim_a, dim_r, sreg, baseOffset, inner_r_repeat_times, inner_r_up);
    }
}
#endif
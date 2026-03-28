/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_TRUE_DIV_H__
#define __ASCENDC_API_TRUE_DIV_H__

template <typename T, typename U>
inline __aicore__ void TrueDivExtend(const AscendC::LocalTensor<U> &dst, const AscendC::LocalTensor<T> &src1,
                                    const AscendC::LocalTensor<T> &src2, const uint32_t size,
                                    AscendC::LocalTensor<uint8_t> &tmp_buf) {
    constexpr uint32_t tmp_buf_splits = 2U;
    constexpr uint32_t cast_dst_align = 32U;  // 地址32字节对齐
    uint32_t cast_buf_size = tmp_buf.GetSize() / tmp_buf_splits / cast_dst_align * cast_dst_align / sizeof(U);

    LocalTensor<U> cast_src1 = tmp_buf.template ReinterpretCast<U>();
    cast_src1.SetSize(cast_buf_size);
    uint32_t offset = cast_buf_size * sizeof(U);

    LocalTensor<U> cast_src2 = tmp_buf[offset].template ReinterpretCast<U>();
    cast_src2.SetSize(cast_buf_size);

    BinaryRepeatParams repeat_params;
    uint32_t one_block_num = ONE_BLK_SIZE / sizeof(U);
    uint32_t one_repeat_num = ONE_REPEAT_BYTE_SIZE / sizeof(U);
    repeat_params.blockNumber = size / one_block_num;

    uint32_t cal_size = 0;
    uint64_t max_repeat = cast_buf_size / one_repeat_num;
    max_repeat = max_repeat > MAX_REPEAT_TIME ? MAX_REPEAT_TIME : max_repeat;
    const uint32_t max_repeat_size = max_repeat * one_repeat_num;
    for (; cal_size + max_repeat_size < size; cal_size += max_repeat_size) {
        AscendC::Cast(cast_src1, src1[cal_size], RoundMode::CAST_NONE, max_repeat_size);
        AscendC::Cast(cast_src2, src2[cal_size], RoundMode::CAST_NONE, max_repeat_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(dst[cal_size], cast_src1, cast_src2, one_repeat_num, max_repeat, repeat_params);
    }

    if (cal_size + one_repeat_num <= size) {
        uint32_t repeat = (size - cal_size) / one_repeat_num;
        uint32_t repeat_size = repeat * one_repeat_num;
        AscendC::Cast(cast_src1, src1[cal_size], RoundMode::CAST_NONE, repeat_size);
        AscendC::Cast(cast_src2, src2[cal_size], RoundMode::CAST_NONE, repeat_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(dst[cal_size], cast_src1, cast_src2, one_repeat_num, repeat, repeat_params);
        cal_size += repeat_size;
    }

    if (cal_size < size) {
        repeat_params.blockNumber = (size - cal_size + one_block_num - 1) / one_block_num;
        uint32_t left_size = size - cal_size;
        AscendC::Cast(cast_src1, src1[cal_size], RoundMode::CAST_NONE, left_size);
        AscendC::Cast(cast_src2, src2[cal_size], RoundMode::CAST_NONE, left_size);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div(dst[cal_size], cast_src1, cast_src2, repeat_params.blockNumber *one_block_num, 1, repeat_params);
    }
}

template <typename T>
inline __aicore__ void TrueDivExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                    const AscendC::LocalTensor<T> &src2, const uint32_t size) {
    AscendC::Div(dst, src1, src2, size);
}

#endif  // __ASCENDC_API_TRUE_DIV_H__
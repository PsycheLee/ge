/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_COMPARE_V2_H__
#define __ASCENDC_API_COMPARE_V2_H__

#include "kernel_operator.h"

template <typename T, CMPMODE mode>
inline __aicore__ void CompareNormal(const AscendC::LocalTensor<uint8_t> &dst,  // output
                                     const AscendC::LocalTensor<T> &src0,       // input 0 is a tensor
                                     const AscendC::LocalTensor<T> &src1,       // input 1 is a tensor
                                     const uint32_t first_axis, const uint32_t last_axis,
                                     const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride,
                                     AscendC::LocalTensor<uint8_t> &tmp_buf) {
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;  // 由于输出均为uint8_t，所以不用乘类型大小
  const uint8_t src_repeat_stride = input_last_dim_stride * sizeof(T) / ONE_BLK_SIZE;
  const uint8_t repeat_times = first_axis;
  const uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(T);

  // last_axis < 256B, 直接使用first_dim作为repeat_times执行
  // 临时空间不满足一条指令做完
  if (last_axis < elem_in_one_repeat) {
    uint32_t tmp_offset = 0;
    // compare_out用1bit表示1个元素
    LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
    compare_out.SetSize((repeat_times * 256) / 8);  // Compare指令一次处理256个数，所以总体需要repeat * 256个bit的空间
    tmp_offset += (repeat_times * 256) * sizeof(uint8_t) / 8;
    LocalTensor<half> select_out = tmp_buf[KernelUtils::BlkAlign<uint8_t>(tmp_offset)].template ReinterpretCast<half>();
    select_out.SetSize(256 * repeat_times);

    // 由于轴内是连续的， mask直接使用last_axis
    const uint64_t mask = last_axis;
    // compare mask必须是连续的，所以dst_repeat_stride为8
    BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
    AscendC::PipeBarrier<PIPE_V>();
    Compare(compare_out, src0, src1, mode, mask, repeat_times, repeat_params);
    Duplicate<half, true>(select_out, 1, ONE_REPEAT_BYTE_SIZE / sizeof(half), repeat_times, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    repeat_params = {1, 1, 1, 8, 8, 8};
    Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                ONE_REPEAT_BYTE_SIZE / sizeof(uint8_t), repeat_times, repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
    UnaryRepeatParams unary_repeat_params = {1, 1, dst_repeat_stride, 8};
    Cast<uint8_t, half, true>(dst, select_out, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
  } else {  // 如果last_dim轴大于256B，一次repeat做不完，
    uint32_t element_extent = last_axis / elem_in_one_repeat;
    uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;
    if (element_extent <= repeat_times) {
      uint32_t tmp_offset = 0;
      LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
      compare_out.SetSize((repeat_times * elem_in_one_repeat) / 8);
      tmp_offset += (repeat_times * elem_in_one_repeat) * sizeof(uint8_t) / 8;
      LocalTensor<half> select_out =
          tmp_buf[KernelUtils::BlkAlign<uint8_t>(tmp_offset)].template ReinterpretCast<half>();
      select_out.SetSize(ONE_REPEAT_BYTE_SIZE / sizeof(half) * repeat_times);

      for (uint32_t outer_for = 0; outer_for < element_extent; outer_for++) {
        uint32_t mask = elem_in_one_repeat;
        BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
        AscendC::PipeBarrier<PIPE_V>();
        Compare(compare_out, src0[outer_for * elem_in_one_repeat], src1[outer_for * elem_in_one_repeat], mode, mask,
                repeat_times, repeat_params);
        Duplicate<half, true>(select_out, 1, ONE_REPEAT_BYTE_SIZE / sizeof(half), repeat_times, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        repeat_params = {1, 1, 1, 8, 8, 8};
        Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                    ONE_REPEAT_BYTE_SIZE / sizeof(uint8_t), repeat_times, repeat_params);
        UnaryRepeatParams unary_repeat_params = {1, 1, dst_repeat_stride, 8};
        AscendC::PipeBarrier<PIPE_V>();
        Cast<uint8_t, half, true>(dst[outer_for * elem_in_one_repeat], select_out, RoundMode::CAST_NONE, mask,
                                  repeat_times, unary_repeat_params);
      }
      if (element_reminder != 0) {
        uint32_t mask = element_reminder;
        AscendC::PipeBarrier<PIPE_V>();
        BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
        Compare(compare_out, src0[element_extent * elem_in_one_repeat], src1[element_extent * elem_in_one_repeat], mode,
                mask, repeat_times, repeat_params);
        Duplicate<half, true>(select_out, 1, ONE_REPEAT_BYTE_SIZE / sizeof(half), repeat_times, 1, 8);
        repeat_params = {1, 1, 1, 8, 8, 8};
        AscendC::PipeBarrier<PIPE_V>();
        Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                    ONE_REPEAT_BYTE_SIZE / sizeof(uint8_t), repeat_times, repeat_params);
        UnaryRepeatParams unary_repeat_params = {1, 1, dst_repeat_stride, 8};
        AscendC::PipeBarrier<PIPE_V>();
        Cast<uint8_t, half, true>(dst[element_extent * elem_in_one_repeat], select_out, RoundMode::CAST_NONE, mask,
                                  repeat_times, unary_repeat_params);
      }
    } else {
      uint32_t tmp_offset = 0;
      LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
      compare_out.SetSize(KernelUtils::BlkAlign<uint8_t>(last_axis) / 8);
      tmp_offset += (KernelUtils::BlkAlign<uint8_t>(last_axis)) * sizeof(uint8_t) / 8;
      LocalTensor<half> select_out =
          tmp_buf[KernelUtils::BlkAlign<uint8_t>(tmp_offset)].template ReinterpretCast<half>();
      select_out.SetSize(last_axis);
      for (auto outer_for = 0; outer_for < repeat_times; outer_for++) {
        AscendC::PipeBarrier<PIPE_V>();
        Compare(compare_out, src0[outer_for * input_last_dim_stride], src1[outer_for * input_last_dim_stride], mode,
                last_axis);
        Duplicate<half>(select_out, 1, last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        Select<half, uint8_t>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                              last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        Cast<uint8_t, half>(dst[outer_for * output_last_dim_stride], select_out, RoundMode::CAST_NONE, last_axis);
      }
    }
  }
}

inline __aicore__ void CompareExtendInt32Gt(const AscendC::LocalTensor<uint8_t> &dst,   // output
                                            const AscendC::LocalTensor<int32_t> &src0,  // input 0 is a tensor
                                            const AscendC::LocalTensor<int32_t> &src1,  // input 1 is a tensor
                                            const uint32_t first_axis, const uint32_t last_axis,
                                            const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride,
                                            AscendC::LocalTensor<uint8_t> &tmp_buf) {
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;  // 由于输出均为uint8_t，所以不用乘类型大小
  const uint8_t src_repeat_stride = input_last_dim_stride * sizeof(int32_t) / ONE_BLK_SIZE;
  const uint8_t repeat_times = first_axis;
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int32_t);
  LocalTensor<int32_t> inter_buf = tmp_buf.ReinterpretCast<int32_t>();
  LocalTensor<int16_t> int16_buf = inter_buf.ReinterpretCast<int16_t>();
  LocalTensor<half> half_buf = inter_buf.ReinterpretCast<half>();

  // last_axis < 256B, 直接使用first_dim作为repeat_times执行
  // 临时空间不满足一条指令做完
  if (last_axis < elem_in_one_repeat) {
    const uint64_t mask = last_axis;
    BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(inter_buf, src0, src1, mask, repeat_times, repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
    UnaryRepeatParams unary_repeat_params = {1, 1, 8, 8};
    AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, mask, repeat_times, unary_repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(inter_buf, inter_buf, (int32_t)1, mask, repeat_times, unary_repeat_params);
    unary_repeat_params = {1, 1, 4, 8};
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
    unary_repeat_params = {1, 1, 4, 4};
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
    unary_repeat_params = {1, 1, dst_repeat_stride, 4};
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dst, half_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
  } else {  // 如果last_dim轴大于256B，一次repeat做不完，
    uint32_t element_extent = last_axis / elem_in_one_repeat;
    uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;
    if (element_extent <= repeat_times) {
      for (uint32_t outer_for = 0; outer_for < element_extent; outer_for++) {
        constexpr uint32_t mask = elem_in_one_repeat;
        BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(inter_buf, src0[outer_for * elem_in_one_repeat], src1[outer_for * elem_in_one_repeat], mask,
                     repeat_times, repeat_params);
        UnaryRepeatParams unary_repeat_params = {1, 1, 8, 8};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, mask, repeat_times, unary_repeat_params);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(inter_buf, inter_buf, (int32_t)1, mask, repeat_times, unary_repeat_params);
        unary_repeat_params = {1, 1, 4, 8};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
        unary_repeat_params = {1, 1, 4, 4};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
        unary_repeat_params = {1, 1, dst_repeat_stride, 4};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst[outer_for * elem_in_one_repeat], half_buf, RoundMode::CAST_NONE, mask, repeat_times,
                      unary_repeat_params);
      }
      if (element_reminder != 0) {
        uint32_t mask = element_reminder;
        BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(inter_buf, src0[element_extent * elem_in_one_repeat], src1[element_extent * elem_in_one_repeat],
                     mask, repeat_times, repeat_params);
        UnaryRepeatParams unary_repeat_params = {1, 1, 8, 8};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, mask, repeat_times, unary_repeat_params);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(inter_buf, inter_buf, (int32_t)1, mask, repeat_times, unary_repeat_params);
        unary_repeat_params = {1, 1, 4, 8};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
        unary_repeat_params = {1, 1, 4, 4};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
        unary_repeat_params = {1, 1, dst_repeat_stride, 4};
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst[element_extent * elem_in_one_repeat], half_buf, RoundMode::CAST_NONE, mask, repeat_times,
                      unary_repeat_params);
      }
    } else {
      for (auto outer_for = 0; outer_for < repeat_times; outer_for++) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(inter_buf, src0[outer_for * input_last_dim_stride], src1[outer_for * input_last_dim_stride],
                     last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(inter_buf, inter_buf, (int32_t)1, last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, last_axis);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst[outer_for * output_last_dim_stride], half_buf, RoundMode::CAST_NONE, last_axis);
      }
    }
  }
}

template <typename T, CMPMODE mode>
inline __aicore__ void CompareExtend(const AscendC::LocalTensor<uint8_t> &dst,  // output
                                     const AscendC::LocalTensor<T> &src0,       // input 0 is a tensor
                                     const AscendC::LocalTensor<T> &src1,       // input 1 is a tensor
                                     const uint32_t first_axis, const uint32_t last_axis,
                                     const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride,
                                     AscendC::LocalTensor<uint8_t> &tmp_buf) {
  if constexpr (AscendC::IsSameType<T, int32_t>::value && mode == CMPMODE::GT) {
    CompareExtendInt32Gt(dst, src0, src1, first_axis, last_axis, input_last_dim_stride, output_last_dim_stride,
                         tmp_buf);
  } else {
    CompareNormal<T, mode>(dst, src0, src1, first_axis, last_axis, input_last_dim_stride, output_last_dim_stride,
                           tmp_buf);
  }
}
#endif  // __ASCENDC_API_COMPARE_V2_H__
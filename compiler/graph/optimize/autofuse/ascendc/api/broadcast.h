/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCEND_API_BROADCAST_H__
#define __ASCEND_API_BROADCAST_H__

#include "kernel_operator.h"

template <typename T>
inline __aicore__ void BroadcastFirstDim(const LocalTensor<T> &dst, const LocalTensor<T> &src, const uint32_t src_m,
                                 const uint32_t src_k, const uint32_t src_z, const uint32_t dst_m, const uint32_t dst_k,
                                 const uint32_t dst_z, LocalTensor<uint8_t> &tmp_buf) {
  uint32_t inner_offset = src_z == 0 ? 1 : src_z;
  uint32_t dst_inner_offset = dst_k * inner_offset;
  constexpr uint32_t one_blk_num = ONE_BLK_SIZE / sizeof(T);
  constexpr uint32_t outer_dim_max_loop = MAX_REPEAT_NUM * one_blk_num;
  const uint32_t src_inner_offset = src_k * inner_offset;
  if (src_inner_offset >= outer_dim_max_loop) {
    for (uint32_t i = 0; i < dst_m; i++) {
      AscendC::DataCopy(dst[i * dst_inner_offset], src, dst_inner_offset);
    }
    AscendC::PipeBarrier<PIPE_V>();
  } else {
    AscendC::Duplicate(tmp_buf.ReinterpretCast<uint16_t>(), (uint16_t)0, ONE_BLK_SIZE / sizeof(uint16_t));
    AscendC::PipeBarrier<PIPE_V>();
    int32_t dtype_count = 1;
    if constexpr (sizeof(T) == sizeof(float)) {
      dtype_count = 2;
    }
    uint32_t loop_cnt = dst_m / 8;
    uint32_t rpt = dst_inner_offset / one_blk_num;
    AscendC::SetMaskNorm();
    AscendC::SetVectorMask<uint16_t, MaskMode::NORMAL>(128);
    uint8_t dst_blk_stride = dst_inner_offset * dtype_count / 16;
    BinaryRepeatParams binary_params(dst_blk_stride, 0, 0, 1, 1, 0);
    uint32_t dst_offset = 0;
    for (uint32_t i = 0; i < loop_cnt; i++) {
      AscendC::Or<uint16_t, false>(dst[dst_offset].template ReinterpretCast<uint16_t>(),
        src.template ReinterpretCast<uint16_t>(), tmp_buf.template ReinterpretCast<uint16_t>(),
        MASK_PLACEHOLDER, rpt, binary_params);
        dst_offset += dst_inner_offset * 8;
    }
    uint32_t loop_tail = dst_m - loop_cnt * 8;
    if (loop_tail > 0) {
      AscendC::SetMaskNorm();
      AscendC::SetVectorMask<uint16_t, MaskMode::NORMAL>(loop_tail * 16);
      AscendC::Or<uint16_t, false>(
        dst[dst_offset].template ReinterpretCast<uint16_t>(), src.template ReinterpretCast<uint16_t>(),
        tmp_buf.template ReinterpretCast<uint16_t>(), MASK_PLACEHOLDER, rpt, binary_params);
    }
    AscendC::SetMaskNorm();
    AscendC::ResetMask();
  }
}

template <typename T>
__aicore__ inline void BrcbSrcToOneBlock(const LocalTensor<T> &srcLocal, const uint32_t first_dim,
    uint32_t oneBlockElementNum, LocalTensor<T> &brcbOneBlockTempBuffer)
{
    const uint32_t brcbRepeatTime = (first_dim + BRCB_ONE_SIZE - 1) / BRCB_ONE_SIZE;
    uint32_t brcbMaxRepeateTimes = BRCB_HALF_MAX_REPEATE_TIMES;
    if constexpr (sizeof(T) == sizeof(float)) {
        brcbMaxRepeateTimes = BRCB_FLOAT_MAX_REPEATE_TIMES;
    }
    const uint32_t brcbCount = brcbRepeatTime / brcbMaxRepeateTimes;
    const uint32_t tailBrcbRepeateTime = brcbRepeatTime % brcbMaxRepeateTimes;
    uint32_t brcbSrcOffset = 0;
    uint32_t brcbOneBlockTempBufferOffset = 0;
    for (uint32_t i = 0; i < brcbCount; i++) {
        Brcb(brcbOneBlockTempBuffer[brcbOneBlockTempBufferOffset],
            srcLocal[brcbSrcOffset],
            brcbMaxRepeateTimes,
            {1, DEFAULT_REPEAT_STRIDE});
        brcbOneBlockTempBufferOffset += brcbMaxRepeateTimes * oneBlockElementNum * BRCB_ONE_SIZE;
        brcbSrcOffset += brcbMaxRepeateTimes * BRCB_ONE_SIZE;
    }
    if (tailBrcbRepeateTime != 0) {
        Brcb(brcbOneBlockTempBuffer[brcbOneBlockTempBufferOffset],
            srcLocal[brcbSrcOffset],
            tailBrcbRepeateTime,
            {1, DEFAULT_REPEAT_STRIDE});
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void TwoDimBroadCastLastDimAlign(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal,
    LocalTensor<T> &tmpBuffer, const uint32_t first_dim, const uint32_t blockDim)
{
    constexpr uint32_t oneBlockElementNum = ONE_BLK_SIZE / sizeof(T);
    BrcbSrcToOneBlock(srcLocal, first_dim, oneBlockElementNum, tmpBuffer);
    SetVectorMask<T, MaskMode::COUNTER>(blockDim);
    const CopyRepeatParams copyRepeatParams = {1, 0, (uint16_t)(blockDim / oneBlockElementNum), 1};  // overflow check
    uint32_t CopyCounts = first_dim / MAX_REPEAT_TIMES;
    uint32_t dstOffset = 0;
    uint32_t brcbOneBlockTempBufferOffset = 0;
    for (uint32_t i = 0; i < CopyCounts; i++) {
        Copy<T, false>(dstLocal[dstOffset],
            tmpBuffer[brcbOneBlockTempBufferOffset],
            MASK_PLACEHOLDER,
            MAX_REPEAT_TIMES,
            copyRepeatParams);
        dstOffset += MAX_REPEAT_TIMES * blockDim;
        brcbOneBlockTempBufferOffset += MAX_REPEAT_TIMES * oneBlockElementNum;
    }
    uint32_t tailsCopyRepeateTimes = first_dim % MAX_REPEAT_TIMES;
    if (tailsCopyRepeateTimes != 0) {
        Copy<T, false>(dstLocal[dstOffset],
            tmpBuffer[brcbOneBlockTempBufferOffset],
            MASK_PLACEHOLDER,
            tailsCopyRepeateTimes,
            copyRepeatParams);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void TwoDimBroadCastLastDimNotAlign(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal,
    LocalTensor<T> &tmpBuffer, const uint32_t first_dim, const uint32_t blockDim)
{
    constexpr uint32_t oneBlockElementNum = ONE_BLK_SIZE / sizeof(T);
    BrcbSrcToOneBlock(srcLocal, first_dim, oneBlockElementNum, tmpBuffer);
    const uint32_t blockDimAlignBlockNum = (blockDim + oneBlockElementNum - 1) / oneBlockElementNum;
    const uint32_t blockDimAlign = blockDimAlignBlockNum * oneBlockElementNum;
    SetVectorMask<T, MaskMode::COUNTER>(blockDimAlign);
    const CopyRepeatParams copyRepeatParams = {1, 0, (uint16_t)blockDimAlignBlockNum, 1};
    uint32_t copy_counts = first_dim / MAX_REPEAT_TIMES;
    uint32_t dstOffset = 0;
    uint32_t brcbOneBlockTempBufferOffset = 0;
    auto copyTempBuffer = tmpBuffer[first_dim * oneBlockElementNum];
    for (uint32_t i = 0; i < copy_counts; i++) {
        Copy<T, false>(copyTempBuffer[dstOffset],
            tmpBuffer[brcbOneBlockTempBufferOffset],
            MASK_PLACEHOLDER,
            MAX_REPEAT_TIMES,
            copyRepeatParams);
        dstOffset += MAX_REPEAT_TIMES * blockDimAlign;
        brcbOneBlockTempBufferOffset += MAX_REPEAT_TIMES * oneBlockElementNum;
    }
    uint32_t tailsCopyRepeateTimes = first_dim % MAX_REPEAT_TIMES;
    if (tailsCopyRepeateTimes != 0) {
        Copy<T, false>(copyTempBuffer[dstOffset],
            tmpBuffer[brcbOneBlockTempBufferOffset],
            MASK_PLACEHOLDER,
            tailsCopyRepeateTimes,
            copyRepeatParams);
    }
    PipeBarrier<PIPE_V>();
    const GatherMaskParams gatherMaskParams = {
        1, (uint16_t)first_dim, (uint16_t)blockDimAlignBlockNum, 0};  // uint32 cast to uint16
    uint64_t rsvdCnt = 0;
    GatherMask(dstLocal, copyTempBuffer, GATHER_MASK_PATTERN, true, blockDim, gatherMaskParams, rsvdCnt);
    SetMaskCount();
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void GetBrcAlignLoopNumbers(const uint32_t first_dim, const uint32_t blockDim,
    const uint32_t tmpBufferSize, uint32_t &one_repeat_size, uint32_t &rangeM, uint32_t &tailM)
{
    constexpr uint32_t oneBlockElementNum = ONE_BLK_SIZE / sizeof(T);
    constexpr uint32_t minBrcbTempBufferSize = oneBlockElementNum * oneBlockElementNum + oneBlockElementNum;
    constexpr uint32_t minTmpBufferSize = minBrcbTempBufferSize;
    ASCENDC_ASSERT((tmpBufferSize >= minTmpBufferSize), {
        KERNEL_LOG(KERNEL_ERROR,
            "tmpBufferSize can't smaller than minTmpBufferSize, tmpBufferSize is %u, minTmpBufferSize is %u!",
            tmpBufferSize,
            minTmpBufferSize);
    });
    one_repeat_size = tmpBufferSize / minTmpBufferSize * oneBlockElementNum;
    rangeM = first_dim / one_repeat_size;
    tailM = first_dim - one_repeat_size * rangeM;
}

template <typename T>
__aicore__ inline void GetBrcNotAlignLoopNumbers(const uint32_t first_dim, const uint32_t blockDim,
    const uint32_t tmpBufferSize, uint32_t &one_repeat_size, uint32_t &rangeM, uint32_t &tailM)
{
    constexpr uint32_t oneBlockElementNum = ONE_BLK_SIZE / sizeof(T);
    constexpr uint32_t minBrcbTempBufferSize = oneBlockElementNum * oneBlockElementNum + oneBlockElementNum;
    const uint32_t blockDimAlignBlockNum = (blockDim + oneBlockElementNum - 1) / oneBlockElementNum;
    const uint32_t blockDimAlign = blockDimAlignBlockNum * oneBlockElementNum;
    const uint32_t minCopyTempBufferSize = oneBlockElementNum * blockDimAlign;
    const uint32_t minTmpBufferSize = minBrcbTempBufferSize + minCopyTempBufferSize;
    ASCENDC_ASSERT((tmpBufferSize >= minTmpBufferSize), {
        KERNEL_LOG(KERNEL_ERROR,
            "tmpBufferSize can't smaller than minTmpBufferSize, tmpBufferSize is %u, minTmpBufferSize is %u!",
            tmpBufferSize,
            minTmpBufferSize);
    });
    one_repeat_size = tmpBufferSize / minTmpBufferSize * oneBlockElementNum;
    rangeM = first_dim / one_repeat_size;
    tailM = first_dim - one_repeat_size * rangeM;
}

template <typename T>
inline __aicore__ void GetSrcTensorWithoutStride(const LocalTensor<T> &tmp_src, const LocalTensor<T> &src,
  const uint32_t cal_cnt, const uint32_t offset)
{
  uint64_t src_offset = 0;
  for (uint32_t i = 0; i < cal_cnt; i++) {
    tmp_src.SetValue(i, src.GetValue(src_offset));
    src_offset += offset;
  }
}

template <typename T>
inline __aicore__ void BroadcastWithStride(const LocalTensor<T> &dst, const LocalTensor<T> &src, const uint32_t src_m,
    const uint32_t src_k, const uint32_t src_z, const uint32_t dst_m, const uint32_t dst_k,
    const uint32_t dst_z, LocalTensor<T> &tmp_buf)
{
  uint32_t one_repeat_size = 0;
  uint32_t range_m = 0;
  uint32_t tail_m = 0;
  uint64_t dst_offset = 0;
  uint64_t src_offset = 0;
  event_t event_id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
  if (dst_k * sizeof(T) % ONE_BLK_SIZE == 0) {
      GetBrcAlignLoopNumbers<T>(dst_m, dst_k, tmp_buf.GetSize(), one_repeat_size, range_m, tail_m);
      LocalTensor<T> tmp_src = tmp_buf;
      tmp_src.SetSize(one_repeat_size);
      LocalTensor<T> brcb_buf = tmp_buf[one_repeat_size];
      for (uint32_t i = 0; i < range_m; i++) {
        GetSrcTensorWithoutStride(tmp_src, src[src_offset], one_repeat_size, src_k);
        AscendC::SetFlag<HardEvent::S_V>(event_id);
        AscendC::WaitFlag<HardEvent::S_V>(event_id);
        TwoDimBroadCastLastDimAlign(dst[dst_offset], tmp_src, brcb_buf, one_repeat_size, dst_k);
        dst_offset += one_repeat_size * dst_k;
        src_offset += one_repeat_size * src_k;
      }

      if (tail_m != 0) {
        GetSrcTensorWithoutStride(tmp_src, src[src_offset], tail_m, src_k);
        AscendC::SetFlag<HardEvent::S_V>(event_id);
        AscendC::WaitFlag<HardEvent::S_V>(event_id);
        TwoDimBroadCastLastDimAlign(dst[dst_offset], tmp_src, brcb_buf, tail_m, dst_k);
      }
  } else {
      GetBrcNotAlignLoopNumbers<T>(dst_m, dst_k, tmp_buf.GetSize(), one_repeat_size, range_m, tail_m);
      LocalTensor<T> tmp_src = tmp_buf;
      tmp_src.SetSize(one_repeat_size);
      LocalTensor<T> brcb_buf = tmp_buf[one_repeat_size];
      for (uint32_t i = 0; i < range_m; i++) {
        GetSrcTensorWithoutStride(tmp_src, src[src_offset], one_repeat_size, src_k);
        AscendC::SetFlag<HardEvent::S_V>(event_id);
        AscendC::WaitFlag<HardEvent::S_V>(event_id);
        TwoDimBroadCastLastDimNotAlign(dst[dst_offset], tmp_src, brcb_buf, one_repeat_size, dst_k);
        dst_offset += one_repeat_size * dst_k;
        src_offset += one_repeat_size * src_k;
      }
      if (tail_m != 0) {
        GetSrcTensorWithoutStride(tmp_src, src[src_offset], tail_m, src_k);
        AscendC::SetFlag<HardEvent::S_V>(event_id);
        AscendC::WaitFlag<HardEvent::S_V>(event_id);
        TwoDimBroadCastLastDimNotAlign(dst[dst_offset], tmp_src, brcb_buf, tail_m, dst_k);
      }
  }
}

template <typename T>
inline __aicore__ void BroadcastCommon(const LocalTensor<T> &dst, const LocalTensor<T> &src, const uint32_t src_m,
    const uint32_t src_k, const uint32_t src_z, const uint32_t dst_m, const uint32_t dst_k,
    const uint32_t dst_z, LocalTensor<uint8_t> &tmp_buf, const uint32_t last_dim_stride = 1) {
  uint32_t inner_offset = src_z == 0 ? 1 : src_z;
  uint32_t dst_inner_offset = dst_k * inner_offset;
  if (src_m == 1 && src_k == dst_k && src_z == dst_z) {  //(1,B) ->(A,B) or (1,B,C) ->(A,B,C)
    BroadcastFirstDim(dst, src, src_m, src_k, src_z, dst_m, dst_k, dst_z, tmp_buf);
  } else if (src_k == 1 && src_m == dst_m && src_z == dst_z) {
    if (src_z == 0) {  // (A,1) -> (A,B)
      if (last_dim_stride > 1) {
        LocalTensor<T> tmp_t_buf = tmp_buf.template ReinterpretCast<T>();
        AscendC::SetMaskCount();
        BroadcastWithStride(dst, src, src_m, last_dim_stride, src_z, dst_m, dst_k, dst_z, tmp_t_buf);
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
      } else {
        const uint32_t dst_shape[2] { dst_m, dst_k };
        const uint32_t src_shape[2] { src_m, src_k };
        AscendC::Broadcast<T, 2, 1>(dst, src, dst_shape, src_shape, tmp_buf);
      }
    } else {  // (A,1,C) -> (A,B,C)
      for (int i = 0; i < src_m; i++) {
        BroadcastFirstDim(dst[i * dst_inner_offset], src[i * src_z], src_k, src_z, 0,  dst_k, dst_z, 0, tmp_buf);
      }
    }
  } else if (src_k == 1 && src_m == 1 && src_z == 0 && dst_z == 0) {  // (1,1) -> (A,B)
    const uint32_t dst_shape[2] { dst_m, dst_k };
    const uint32_t src_shape[2] { src_m, src_k };
    AscendC::Broadcast<T, 2, 1>(dst, src, dst_shape, src_shape, tmp_buf);
  } else if (src_k == 1 && src_m == 1 && src_z == dst_z) { // (1, 1, C) -> (A, B, C)
    const uint32_t dst_shape[2] { uint32_t(dst_m * dst_k), dst_z };
    const uint32_t src_shape[2] { uint32_t(src_m * src_k), src_z };
    AscendC::Broadcast<T, 2, 0>(dst, src, dst_shape, src_shape, tmp_buf);
  } else if (src_m == dst_m && src_k == 1 && src_z == 1) { // (A, 1, 1) -> (A, B, C)
    uint32_t dst_offset = dst_k * dst_z;
    for (int i = 0; i < src_m; i++) {
      const T scalarVlue = src.GetValue(i);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Duplicate(dst[i * dst_offset], scalarVlue, dst_offset);
    }
  } else {
    ASSERT(false && "Broadcast size not support.");
  }
}

template <typename T>
inline __aicore__ void BroadcastWithCast(const LocalTensor<T> &dst, const LocalTensor<T> &src,
  const uint32_t src_m, const uint32_t src_k, const uint32_t src_z, const uint32_t dst_m, const uint32_t dst_k,
   const uint32_t dst_z, LocalTensor<uint8_t> &tmp_buf, const uint32_t last_dim_stride = 1) {
  if (src_z != dst_z) {
    ASSERT(false && "Broadcast inner_axis mismatch is not supported.");
  }
  LocalTensor<half> dup_tmp = tmp_buf.template ReinterpretCast<half>();
  if (src_m == 1 && src_k == dst_k) {  //(1,B) ->(A,B) or (1,B,C) ->(A,B,C)
    uint32_t inner_offset = src_z == 0 ? 1 : src_z;
    uint32_t dst_inner_offset = dst_k * inner_offset;
    AscendC::Cast(dup_tmp, src, AscendC::RoundMode::CAST_NONE, dst_inner_offset);
    AscendC::PipeBarrier<PIPE_V>();
    for (int i = 0; i < dst_m; i++) {
      AscendC::Cast(dst[i * dst_inner_offset], dup_tmp, AscendC::RoundMode::CAST_NONE, dst_inner_offset);
    }
  } else if (src_k == 1 && src_m == dst_m) {
    if (src_z == 0) {
      AscendC::Cast(dup_tmp, src, AscendC::RoundMode::CAST_NONE, src_m);
      AscendC::PipeBarrier<PIPE_V>();
      auto offset = KernelUtils::BlkAlign<half>(src_m);
      for (int i = 0; i < src_m; i++) {
        AscendC::Duplicate(dup_tmp[offset], dup_tmp.GetValue(i), dst_k);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dst[i * dst_k], dup_tmp[offset], AscendC::RoundMode::CAST_NONE, dst_k);
        AscendC::PipeBarrier<PIPE_V>();
      }
    } else {
      const uint8_t scalar = 0.0;
      const uint32_t dst_shape[2] { dst_k, dst_z };
      const uint32_t src_shape[2] { src_k, src_z };
      uint32_t inner_offset = src_z == 0 ? 1 : src_z;
      uint32_t dst_inner_offset = dst_k * inner_offset;
      for (int i = 0; i < src_m; i++) {
        AscendC::Broadcast<T, 2, 0>(dst[i * dst_inner_offset], src[i * inner_offset],
          dst_shape, src_shape, tmp_buf);
      }
    }
  } else if (src_k == 1 && src_m == 1 && src_z == 0 && dst_z == 0) {  // (1,1) -> (A,B) 
    const uint32_t dst_shape[2] { dst_m, dst_k };
    const uint32_t src_shape[2] { src_m, src_k };
    AscendC::Broadcast<T, 2, 1>(dst, src, dst_shape, src_shape, tmp_buf);
  } else {
    ASSERT(false && "Broadcast size not support.");
  }
}

template <typename T>
inline __aicore__ void BroadcastInt64(const LocalTensor<T> &dst, const LocalTensor<T> &src,
  const uint32_t src_m, const uint32_t src_k, const uint32_t src_z, const uint32_t dst_m,
  const uint32_t dst_k, const uint32_t dst_z, LocalTensor<uint8_t> &tmp_buf, const uint32_t last_dim_stride = 1) {
  if (src_z != dst_z) {
    ASSERT(false && "Broadcast inner_axis mismatch is not supported.");
  }
  LocalTensor<int32_t> dst_int32 = dst.template ReinterpretCast<int32_t>();
  LocalTensor<int32_t> src_int32 = src.template ReinterpretCast<int32_t>();
  const uint32_t k_repeat_size = ONE_REPEAT_BYTE_SIZE / sizeof(int32_t);
  uint32_t inner_offset = src_z == 0 ? 1 : src_z;
  uint32_t dst_inner_offset = dst_k * inner_offset;
  uint32_t kRatio = sizeof(T) / sizeof(int32_t);
  if (src_m == 1 && src_k == dst_k) {  //(1,B) ->(A,B) or (1,B,C) ->(A,B,C)
    if (src_z == 0) {
      const int32_t scalar = 0.0;
      const uint32_t one_max_rpt_calc_m = MAX_REPEAT_NUM * k_repeat_size / dst_inner_offset;
      const uint32_t max_cnt = one_max_rpt_calc_m * dst_inner_offset;
      const uint32_t rpt_loop_num = dst_m / one_max_rpt_calc_m;
      uint32_t dst_offset = 0;
      uint32_t dst_rpt_stride = (dst_inner_offset * sizeof(T)) / ONE_BLK_SIZE;
      if (dst_rpt_stride < 256) {
        AscendC::SetMaskCount();
        AscendC::SetVectorMask<int32_t, MaskMode::COUNTER>(max_cnt);
        for (int32_t idx = 0; idx < rpt_loop_num; idx++) {
          AscendC::Adds<int32_t, false>(dst_int32[dst_offset],
            src_int32, scalar, MASK_PLACEHOLDER, MAX_REPEAT_NUM, {1, 1, (uint8_t)dst_rpt_stride, 0});
          dst_offset += max_cnt;
        }
        uint32_t tail_cnt = dst_m - rpt_loop_num * one_max_rpt_calc_m;
        AscendC::SetVectorMask<int32_t, MaskMode::COUNTER>(tail_cnt * dst_inner_offset * kRatio);
        if (tail_cnt != 0) {
          uint32_t tail_rpt = (tail_cnt * dst_inner_offset * sizeof(T) + ONE_REPEAT_BYTE_SIZE - 1) /
            ONE_REPEAT_BYTE_SIZE;
          AscendC::Adds<int32_t, false>(dst_int32[dst_offset],
            src_int32, scalar, MASK_PLACEHOLDER, tail_rpt, {1, 1, (uint8_t)dst_rpt_stride, 0});
        }
        AscendC::SetMaskNorm();
        AscendC::ResetMask();
      } else {
        for (int i = 0; i < dst_m; i++) {
          AscendC::Adds(dst_int32[i * dst_inner_offset * kRatio], src_int32, scalar, dst_inner_offset * kRatio);
        }
      }
    } else {
      for (int i = 0; i < dst_m; i++) {
        DataCopy(dst_int32[i * dst_inner_offset * kRatio], src_int32, dst_inner_offset * kRatio);
      }
    }
  } else if (src_k == 1 && src_m == dst_m) {
    if (src_z == 0) {  // (A,1) -> (A,B)
      for (int i = 0; i < src_m; i++) {
        Duplicate(dst[i * dst_k], src.GetValue(i), dst_k, tmp_buf);
      }
    } else {  // (A,1,C) -> (A,B,C)
      const int32_t scalar = 0.0;
      for (int i = 0; i < src_m; i++) {
        const int32_t scalar = 0.0;
        uint32_t dst_rpt_stride = (dst_z * sizeof(T)) / ONE_BLK_SIZE;
        if (dst_rpt_stride >= 256) {
          for (int j = 0; j < dst_k; ++j) {
            AscendC::Adds(dst_int32[(i * dst_inner_offset + inner_offset * j) * kRatio],
              src_int32[i * inner_offset * kRatio], scalar, inner_offset * kRatio);
          }
        } else {
          const uint32_t one_max_rpt_calc_k = MAX_REPEAT_NUM * k_repeat_size / dst_z;
          const uint32_t max_cnt = dst_z * one_max_rpt_calc_k;
          const uint32_t rpt_loop_num = dst_k / one_max_rpt_calc_k;
          uint32_t dst_offset = i * dst_inner_offset * kRatio;
          AscendC::SetMaskCount();
          AscendC::SetVectorMask<int32_t, MaskMode::COUNTER>(max_cnt);
          for (int32_t idx = 0; idx < rpt_loop_num; idx++) {
            AscendC::Adds<int32_t, false>(dst_int32[dst_offset], src_int32[i * inner_offset * kRatio], scalar,
              MASK_PLACEHOLDER, MAX_REPEAT_NUM, {1, 1, (uint8_t)dst_rpt_stride, 0});
            dst_offset += max_cnt;
          }
          uint32_t tail_cnt = dst_k - rpt_loop_num * one_max_rpt_calc_k;
          AscendC::SetVectorMask<int32_t, MaskMode::COUNTER>(tail_cnt * dst_z * kRatio);
          if (tail_cnt != 0) {
            uint32_t tail_rpt = (tail_cnt * dst_z  * sizeof(T) + ONE_REPEAT_BYTE_SIZE - 1) / ONE_REPEAT_BYTE_SIZE;
            AscendC::Adds<int32_t, false>(dst_int32[dst_offset], src_int32[i * inner_offset * kRatio],
              scalar, MASK_PLACEHOLDER, tail_rpt, {1, 1, (uint8_t)dst_rpt_stride, 0});
          }
          AscendC::SetMaskNorm();
          AscendC::ResetMask();
        }
      }
    }
  } else if (src_k == 1 && src_m == 1 && src_z == 0 && dst_z == 0) {  // (1,1) -> (A,B)
    const T scalarVlue = src.GetValue(0);
    AscendC::PipeBarrier<PIPE_V>();
    Duplicate(dst[0], scalarVlue, dst_m * dst_k, tmp_buf);
  } else {
    ASSERT(false && "Broadcast size not support.");
  }
}

template <typename T>
inline __aicore__ void Broadcast(const LocalTensor<T> &dst, const LocalTensor<T> &src, const uint32_t src_m,
  const uint32_t src_k, const uint32_t src_z, const uint32_t dst_m, const uint32_t dst_k, const uint32_t dst_z,
  LocalTensor<uint8_t> &tmp_buf, const uint32_t last_dim_stride = 1)
{
  if constexpr (AscendC::SupportType<T, int64_t>()) {
    BroadcastInt64(dst, src, src_m, src_k, src_z, dst_m, dst_k, dst_z, tmp_buf, last_dim_stride);
  } else if constexpr (AscendC::SupportType<T, uint8_t, int8_t>()) {
    BroadcastWithCast(dst, src, src_m, src_k, src_z, dst_m, dst_k, dst_z, tmp_buf, last_dim_stride);
  } else if constexpr (AscendC::SupportType<T, int16_t, half, float, int32_t>()) {
    BroadcastCommon(dst, src, src_m, src_k, src_z, dst_m, dst_k, dst_z, tmp_buf, last_dim_stride);
  } else {
    ASSERT(false && "Broadcast type not support.");
  }
}
#endif // __ASCEND_API_BROADCAST_H__

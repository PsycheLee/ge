/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_GATHER_H__
#define __ASCENDC_API_REGBASE_GATHER_H__

template <typename T1, typename T2>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void GatherSimt(__local_mem__ T1 *dst, __gm__ T1 *src0, __gm__ T2 *src1,
                                                                uint32_t param_last_axis_size,
                                                                uint32_t vectorized_axis_size) {
  for (uint32_t indicesIndex = static_cast<uint32_t>(AscendC::Simt::GetThreadIdx());
       indicesIndex < vectorized_axis_size; indicesIndex += static_cast<uint32_t>(AscendC::Simt::GetThreadNum<0>())) {
    int64_t indicesValueI = static_cast<int64_t>(src1[indicesIndex]);
    if (indicesValueI < 0) {
      indicesValueI += static_cast<int64_t>(param_last_axis_size);
    }
    if (indicesValueI < 0 || indicesValueI >= static_cast<int64_t>(param_last_axis_size)) {
      dst[indicesIndex] = 0;
    } else {
      dst[indicesIndex] = src0[indicesValueI];
    }
  }
}

template <typename T1, typename T2>
inline __aicore__ void GatherExtend(const LocalTensor<T1> &dst, const GlobalTensor<T1> &src0,
                                    const GlobalTensor<T2> &src1, uint32_t param_last_axis_size,
                                    uint32_t vectorized_axis_size, LocalTensor<uint8_t> &tmp_buf) {
  __local_mem__ T1 *dstAddr = (__local_mem__ T1 *)(dst.GetPhyAddr());
  __gm__ T1 *src0Addr = (__gm__ T1 *)(src0.GetPhyAddr());
  __gm__ T2 *src1Addr = (__gm__ T2 *)(src1.GetPhyAddr());
  int32_t event_id_v_to_mte3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
  AscendC::Simt::VF_CALL<GatherSimt<T1, T2>>(AscendC::Simt::Dim3(512), dstAddr, src0Addr, src1Addr,
                                             param_last_axis_size, vectorized_axis_size);
  AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
}

template <typename T1, typename T2>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void GatherSimtNonTail(__local_mem__ T1 *dst, __gm__ T1 *src0,
                                                                       __gm__ T2 *src1, const uint32_t y_index_base,
                                                                       uint32_t gather_size, uint32_t outer_size,
                                                                       uint32_t inner_size, uint32_t gather_dim_size,
                                                                       uint32_t vectorized_axis_size, uint32_t m0,
                                                                       uint32_t shift0, uint32_t m1, uint32_t shift1) {
  for (uint32_t index = static_cast<uint32_t>(Simt::GetThreadIdx()); index < vectorized_axis_size;
       index += static_cast<uint32_t>(Simt::GetThreadNum<0>())) {
    uint32_t yIndex = y_index_base + index;
    uint32_t tmp = Simt::UintDiv(yIndex, m0, shift0);
    uint32_t outerI = Simt::UintDiv(tmp, m1, shift1);
    uint32_t gatherI = tmp - outerI * gather_size;
    uint32_t innerI = yIndex - tmp * inner_size;

    int64_t indicesValue = static_cast<int64_t>(src1[gatherI]);
    if (indicesValue < 0) {
      indicesValue += static_cast<int64_t>(gather_dim_size);
    }

    bool idxOutOfBound = indicesValue < 0 || indicesValue >= static_cast<int64_t>(gather_dim_size);
    if (unlikely(idxOutOfBound)) {
      dst[index] = 0;
    } else {
      auto xIndex =
          (static_cast<uint64_t>(outerI) * gather_dim_size + static_cast<uint64_t>(indicesValue)) * inner_size + innerI;
      auto xValue = src0[xIndex];
      dst[index] = xValue;
    }
  }
}

template <typename T1, typename T2>
inline __aicore__ void GatherSimtNonTailExtend(const LocalTensor<T1> &dst, const GlobalTensor<T1> &src0,
                                               const GlobalTensor<T2> &src1, const uint32_t y_index_base,
                                               uint32_t gather_size, uint32_t outer_size, uint32_t inner_size,
                                               uint32_t gather_dim_size, uint32_t vectorized_axis_size) {
  __local_mem__ T1 *dstAddr = (__local_mem__ T1 *)(dst.GetPhyAddr());
  __gm__ T1 *src0Addr = (__gm__ T1 *)(src0.GetPhyAddr());
  __gm__ T2 *src1Addr = (__gm__ T2 *)(src1.GetPhyAddr());

  uint32_t m0{0};
  uint32_t m1{0};

  uint32_t shift0{0};
  uint32_t shift1{0};

  AscendC::GetUintDivMagicAndShift(m0, shift0, inner_size);
  AscendC::GetUintDivMagicAndShift(m1, shift1, gather_size);
  int32_t event_id_v_to_mte3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));

  AscendC::Simt::VF_CALL<GatherSimtNonTail<T1, T2>>(AscendC::Simt::Dim3(512), dstAddr, src0Addr, src1Addr, y_index_base,
                                                    gather_size, outer_size, inner_size, gather_dim_size,
                                                    vectorized_axis_size, m0, shift0, m1, shift1);
  AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
}

constexpr int32_t CASE1 = 0;  // 只有一根轴
constexpr int32_t CASE2 = 1;  // 对首轴gather
constexpr int32_t CASE3 = 2;  // 对尾轴gather
constexpr int32_t CASE4 = 3;   // 对中间轴gather

template <typename T1, typename T2, int32_t CASE, int32_t VECTORIZED_AXIS_SIZE>
__simt_vf__ __aicore__ LAUNCH_BOUND(2048) inline void GatherSimt1(__ubuf__ T1 *dst, uint32_t ub_actual_size,
  __gm__ T1 *x1_gm, __gm__ T2 *x2_gm, uint32_t offset,uint32_t x1_gather_dim_size,
  uint32_t x2_tensor_size_m, uint32_t x2_tensor_size_shift, uint32_t x2_tensor_size,
  uint32_t x1_gather_dim_stride_m, uint32_t x1_gather_dim_stride_shift, uint32_t x1_gather_dim_stride,
  uint32_t vectorized_axis_0_size_m, uint32_t vectorized_axis_0_size_shift, uint32_t vectorized_axis_0_size,
  uint32_t vectorized_axis_0_stride, uint32_t y_vectorized_axis_0_size_stride,
  uint32_t vectorized_axis_1_size_m, uint32_t vectorized_axis_1_size_shift, uint32_t vectorized_axis_1_size,
  uint32_t vectorized_axis_1_stride, uint32_t y_vectorized_axis_1_size_stride,
  uint32_t vectorized_axis_2_size_m, uint32_t vectorized_axis_2_size_shift, uint32_t vectorized_axis_2_size,
  uint32_t vectorized_axis_2_stride, uint32_t y_vectorized_axis_2_size_stride,
  uint32_t vectorized_axis_3_size_m, uint32_t vectorized_axis_3_size_shift, uint32_t vectorized_axis_3_size,
  uint32_t vectorized_axis_3_stride, uint32_t y_vectorized_axis_3_size_stride,
  uint32_t vectorized_axis_4_size_m, uint32_t vectorized_axis_4_size_shift, uint32_t vectorized_axis_4_size,
  uint32_t vectorized_axis_4_stride, uint32_t y_vectorized_axis_4_size_stride,
  uint32_t vectorized_axis_5_size_m, uint32_t vectorized_axis_5_size_shift, uint32_t vectorized_axis_5_size,
  uint32_t vectorized_axis_5_stride, uint32_t y_vectorized_axis_5_size_stride,
  uint32_t vectorized_axis_6_size_m, uint32_t vectorized_axis_6_size_shift, uint32_t vectorized_axis_6_size,
  uint32_t vectorized_axis_6_stride, uint32_t y_vectorized_axis_6_size_stride,
  uint32_t vectorized_axis_7_size_m, uint32_t vectorized_axis_7_size_shift, uint32_t vectorized_axis_7_size,
  uint32_t vectorized_axis_7_stride, uint32_t y_vectorized_axis_7_size_stride){
    for (uint32_t i = Simt::GetThreadIdx(); i < ub_actual_size; i += Simt::GetThreadNum<0>()) {
      auto y_offset = offset;
      auto v_offset = i;
      uint32_t dst_p = 0;
      if constexpr(VECTORIZED_AXIS_SIZE >= 1) {
        auto tmp0 = Simt::UintDiv(v_offset, vectorized_axis_0_size_m, vectorized_axis_0_size_shift);
        auto tmp00 = (v_offset -  tmp0 * vectorized_axis_0_size);
        y_offset += tmp00 * y_vectorized_axis_0_size_stride;
        dst_p += tmp00 * vectorized_axis_0_stride;
        v_offset = tmp0;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 2) {
        auto tmp1 = Simt::UintDiv(v_offset, vectorized_axis_1_size_m, vectorized_axis_1_size_shift);
        auto tmp11 = (v_offset - tmp1 * vectorized_axis_1_size);
        y_offset += tmp11 * y_vectorized_axis_1_size_stride;
        dst_p += tmp11 * vectorized_axis_1_stride;
        v_offset = tmp1;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 3) {
        auto tmp2 = Simt::UintDiv(v_offset, vectorized_axis_2_size_m, vectorized_axis_2_size_shift);
        auto tmp22 = (v_offset - tmp2 * vectorized_axis_2_size);
        y_offset += tmp22 * y_vectorized_axis_2_size_stride;
        dst_p += tmp22 * vectorized_axis_2_stride;
        v_offset = tmp2;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 4) {
        auto tmp3 = Simt::UintDiv(v_offset, vectorized_axis_3_size_m, vectorized_axis_3_size_shift);
        auto tmp33 = (v_offset - tmp3 * vectorized_axis_3_size);
        y_offset += tmp33 * y_vectorized_axis_3_size_stride;
        dst_p += tmp33 * vectorized_axis_3_stride;
        v_offset = tmp3;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 5) {
        auto tmp4 = Simt::UintDiv(v_offset, vectorized_axis_4_size_m, vectorized_axis_4_size_shift);
        auto tmp44 = (v_offset - tmp4 * vectorized_axis_4_size);
        y_offset += tmp44 * y_vectorized_axis_4_size_stride;
        dst_p += tmp44 * vectorized_axis_4_stride;
        v_offset = tmp4;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 6) {
        auto tmp5 = Simt::UintDiv(v_offset, vectorized_axis_5_size_m, vectorized_axis_5_size_shift);
        auto tmp55 = (v_offset - tmp5 * vectorized_axis_5_size);
        y_offset += tmp55 * y_vectorized_axis_5_size_stride;
        dst_p += tmp55 * vectorized_axis_5_stride;
        v_offset = tmp5;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 7) {
        auto tmp6 = Simt::UintDiv(v_offset, vectorized_axis_6_size_m, vectorized_axis_6_size_shift);
        auto tmp66 = (v_offset - tmp6 * vectorized_axis_6_size);
        y_offset += tmp66 * y_vectorized_axis_6_size_stride;
        dst_p += tmp66 * vectorized_axis_6_stride;
        v_offset = tmp6;
      }
      if constexpr(VECTORIZED_AXIS_SIZE >= 8) {
        auto tmp7 = Simt::UintDiv(v_offset, vectorized_axis_7_size_m, vectorized_axis_7_size_shift);
        auto tmp77 = (v_offset - tmp7 * vectorized_axis_7_size);
        y_offset += tmp77 * y_vectorized_axis_7_size_stride;
        dst_p += tmp77 * vectorized_axis_7_stride;
        v_offset = tmp7;
      }
      if constexpr (CASE == CASE1) {
        T2 param_offset = x2_gm[y_offset];
        if (param_offset < 0) {
          param_offset += x1_gather_dim_size;
        }
        dst[dst_p] = param_offset >= 0 ? x1_gm[param_offset] : 0;
      }
      else if constexpr(CASE == CASE2) {
        uint32_t index_idx = Simt::UintDiv(y_offset, x1_gather_dim_stride_m, x1_gather_dim_stride_shift);
        T2 index_value = x2_gm[index_idx];
        if (index_value < 0) {
          index_value += x1_gather_dim_size;
        }
        auto param_offset = index_value * x1_gather_dim_stride + (y_offset - index_idx * x1_gather_dim_stride);
        dst[dst_p] = index_value >= 0 ? x1_gm[param_offset]:0;
      }
      else if constexpr(CASE == CASE3) {
        uint32_t tmp = Simt::UintDiv(y_offset, x2_tensor_size_m, x2_tensor_size_shift);
        uint32_t index_idx = y_offset - tmp * x2_tensor_size;
        T2 index_value = x2_gm[index_idx];
        if (index_value < 0) {
          index_value += x1_gather_dim_size;
        }
        auto param_offset = tmp * x1_gather_dim_size + index_value;
        dst[dst_p] = index_value >= 0 ?x1_gm[param_offset]:0;
      }
      else if constexpr(CASE == CASE4) {
        uint32_t tmp = Simt::UintDiv(y_offset, x1_gather_dim_stride_m, x1_gather_dim_stride_shift);
        uint32_t tmp1 = Simt::UintDiv(tmp, x2_tensor_size_m, x2_tensor_size_shift);
        uint32_t index_idx = tmp - tmp1 * x2_tensor_size;
        T2 index_value = x2_gm[index_idx];
        if (index_value < 0) {
          index_value += x1_gather_dim_size;
        }
        auto param_offset =  tmp1 * x1_gather_dim_size * x1_gather_dim_stride + index_value * \
							 x1_gather_dim_stride + (y_offset - tmp * x1_gather_dim_stride);
        dst[dst_p] = index_value >= 0 ?x1_gm[param_offset]:0;
      }
    }
}


template <typename T1, typename T2, int32_t CASE, int32_t VECTORIZED_AXIS_SIZE>
inline __aicore__ void Gather(AscendC::LocalTensor<T1> &dst, uint32_t ub_actual_size,
  const AscendC::GlobalTensor<T1> &src1, const AscendC::GlobalTensor<T2> &src2, uint32_t offset,
  uint32_t x2_tensor_size, uint32_t x1_gather_dim_size, uint32_t x1_gather_dim_stride,
  uint32_t vectorized_axis_0_size, uint32_t vectorized_axis_0_stride, uint32_t y_vectorized_axis_0_size_stride,
  uint32_t vectorized_axis_1_size = 0, uint32_t vectorized_axis_1_stride = 0, uint32_t y_vectorized_axis_1_size_stride = 0,
  uint32_t vectorized_axis_2_size = 0, uint32_t vectorized_axis_2_stride = 0, uint32_t y_vectorized_axis_2_size_stride = 0,
  uint32_t vectorized_axis_3_size = 0, uint32_t vectorized_axis_3_stride = 0, uint32_t y_vectorized_axis_3_size_stride = 0,
  uint32_t vectorized_axis_4_size = 0, uint32_t vectorized_axis_4_stride = 0, uint32_t y_vectorized_axis_4_size_stride = 0,
  uint32_t vectorized_axis_5_size = 0, uint32_t vectorized_axis_5_stride = 0, uint32_t y_vectorized_axis_5_size_stride = 0,
  uint32_t vectorized_axis_6_size = 0, uint32_t vectorized_axis_6_stride = 0, uint32_t y_vectorized_axis_6_size_stride = 0,
  uint32_t vectorized_axis_7_size = 0, uint32_t vectorized_axis_7_stride = 0, uint32_t y_vectorized_axis_7_size_stride = 0
  ) {
  __gm__ T1 *x1_gm = (__gm__ T1*)(src1.GetPhyAddr());
  __gm__ T2 *x2_gm = (__gm__ T2*)(src2.GetPhyAddr());
  __ubuf__ T1 *dst_p = (__ubuf__ T1*)(dst.GetPhyAddr());
  uint32_t vectorized_axis_0_size_m {0};
  uint32_t vectorized_axis_0_size_shift {0};
  uint32_t vectorized_axis_1_size_m {0};
  uint32_t vectorized_axis_1_size_shift {0};
  uint32_t vectorized_axis_2_size_m {0};
  uint32_t vectorized_axis_2_size_shift {0};
  uint32_t vectorized_axis_3_size_m {0};
  uint32_t vectorized_axis_3_size_shift {0};
  uint32_t vectorized_axis_4_size_m {0};
  uint32_t vectorized_axis_4_size_shift {0};
  uint32_t vectorized_axis_5_size_m {0};
  uint32_t vectorized_axis_5_size_shift {0};
  uint32_t vectorized_axis_6_size_m {0};
  uint32_t vectorized_axis_6_size_shift {0};
  uint32_t vectorized_axis_7_size_m {0};
  uint32_t vectorized_axis_7_size_shift {0};
  uint32_t x1_gather_dim_stride_m {0};
  uint32_t x1_gather_dim_stride_shift {0};
  uint32_t x2_tensor_size_m {0};
  uint32_t x2_tensor_size_shift {0};
  if constexpr(CASE == CASE2) {
    AscendC::GetUintDivMagicAndShift(x1_gather_dim_stride_m, x1_gather_dim_stride_shift, x1_gather_dim_stride);
  }
  else if constexpr(CASE == CASE3) {
    AscendC::GetUintDivMagicAndShift(x2_tensor_size_m, x2_tensor_size_shift, x2_tensor_size);
  }
  else if constexpr(CASE == CASE4) {
    AscendC::GetUintDivMagicAndShift(x1_gather_dim_stride_m, x1_gather_dim_stride_shift, x1_gather_dim_stride);
    AscendC::GetUintDivMagicAndShift(x2_tensor_size_m, x2_tensor_size_shift, x2_tensor_size);
  }
  AscendC::GetUintDivMagicAndShift(vectorized_axis_0_size_m, vectorized_axis_0_size_shift, vectorized_axis_0_size);
  if constexpr(VECTORIZED_AXIS_SIZE >= 2) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_1_size_m, vectorized_axis_1_size_shift, vectorized_axis_1_size);
  }
  if constexpr(VECTORIZED_AXIS_SIZE >= 3) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_2_size_m, vectorized_axis_2_size_shift, vectorized_axis_2_size);
  }
  if constexpr(VECTORIZED_AXIS_SIZE >= 4) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_3_size_m, vectorized_axis_3_size_shift, vectorized_axis_3_size);
  }
  if constexpr(VECTORIZED_AXIS_SIZE >= 5) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_4_size_m, vectorized_axis_4_size_shift, vectorized_axis_4_size);
  }
  if constexpr(VECTORIZED_AXIS_SIZE >= 6) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_5_size_m, vectorized_axis_5_size_shift, vectorized_axis_5_size);
  }
  if constexpr(VECTORIZED_AXIS_SIZE >= 7) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_6_size_m, vectorized_axis_6_size_shift, vectorized_axis_6_size);
  }
  if constexpr(VECTORIZED_AXIS_SIZE >= 8) {
    AscendC::GetUintDivMagicAndShift(vectorized_axis_7_size_m, vectorized_axis_7_size_shift, vectorized_axis_7_size);
  }
  int32_t event_id_v_to_mte3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
  AscendC::Simt::VF_CALL<GatherSimt1<T1, T2, CASE, VECTORIZED_AXIS_SIZE>>(AscendC::Simt::Dim3(2048),
  dst_p, ub_actual_size, x1_gm, x2_gm, offset,x1_gather_dim_size,
  x2_tensor_size_m, x2_tensor_size_shift, x2_tensor_size,
  x1_gather_dim_stride_m, x1_gather_dim_stride_shift, x1_gather_dim_stride,
  vectorized_axis_0_size_m, vectorized_axis_0_size_shift, vectorized_axis_0_size,
  vectorized_axis_0_stride, y_vectorized_axis_0_size_stride,
  vectorized_axis_1_size_m, vectorized_axis_1_size_shift, vectorized_axis_1_size,
  vectorized_axis_1_stride, y_vectorized_axis_1_size_stride,
  vectorized_axis_2_size_m, vectorized_axis_2_size_shift, vectorized_axis_2_size,
  vectorized_axis_2_stride, y_vectorized_axis_2_size_stride,
  vectorized_axis_3_size_m, vectorized_axis_3_size_shift, vectorized_axis_3_size,
  vectorized_axis_3_stride, y_vectorized_axis_3_size_stride,
  vectorized_axis_4_size_m, vectorized_axis_4_size_shift, vectorized_axis_4_size,
  vectorized_axis_4_stride, y_vectorized_axis_4_size_stride,
  vectorized_axis_5_size_m, vectorized_axis_5_size_shift, vectorized_axis_5_size,
  vectorized_axis_5_stride, y_vectorized_axis_5_size_stride,
  vectorized_axis_6_size_m, vectorized_axis_6_size_shift, vectorized_axis_6_size,
  vectorized_axis_6_stride, y_vectorized_axis_6_size_stride,
  vectorized_axis_7_size_m, vectorized_axis_7_size_shift, vectorized_axis_7_size,
  vectorized_axis_7_stride, y_vectorized_axis_7_size_stride);
  AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
}

#endif  // __ASCENDC_API_GATHER_REGBASE_H__
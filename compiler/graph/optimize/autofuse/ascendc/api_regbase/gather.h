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

#include "kernel_operator.h"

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

#endif  // __ASCENDC_API_GATHER_REGBASE_H__
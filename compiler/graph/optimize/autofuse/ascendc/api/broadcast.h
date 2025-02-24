#include "kernel_operator.h"

template <typename T>
inline __aicore__ void Broadcast(const LocalTensor<T> &dst, const LocalTensor<T> &src, const uint16_t src_m,
                                 const uint16_t src_k, const uint16_t src_z, const uint16_t dst_m, const uint16_t dst_k,
                                 const uint16_t dst_z, LocalTensor<uint8_t> &tmp_buf) {
  AscendC::TEventID event_id = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event_id);
  const uint16_t k_repeat_size = ONE_REPEAT_BYTE_SIZE / sizeof(T);
  uint16_t inner_offset = src_z == 0 ? 1 : src_z;
  uint16_t dst_inner_offset = dst_k * inner_offset;
  if (src_m == 1 && src_k == dst_k && src_z == dst_z) {  //(1,B) ->(A,B) or (1,B,C) ->(A,B,C)
    const T scalar = 0.0;
    for (int i = 0; i < dst_m; i++) {
      if (i == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
        pipe_barrier(PIPE_V);
      }
      AscendC::Adds(dst[i * dst_inner_offset], src[0], scalar, dst_inner_offset);
      pipe_barrier(PIPE_V);
    }
  } else if (src_k == 1 && src_m == dst_m && src_z == dst_z) {
    if (src_z == 0) {  // (A,1) -> (A,B)
      for (int i = 0; i < src_m; i++) {
        if (i == 0) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
          GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
          pipe_barrier(PIPE_V);
        }
        Duplicate(dst[i * dst_k], src.GetValue(i), dst_k);
        pipe_barrier(PIPE_V);
      }
    } else {  // (A,1,C) -> (A,B,C)
      const T scalar = 0.0;
      for (int i = 0; i < src_m; i++) {
        if (i == 0) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
          GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
          pipe_barrier(PIPE_V);
        }
        for (int j = 0; j < dst_k; ++j) {
          AscendC::Adds(dst[i * dst_inner_offset + inner_offset * j], src[i * inner_offset], scalar, inner_offset);
          pipe_barrier(PIPE_V);
        }
      }
    }
  } else if (src_k == 1 && src_m == 1 && src_z == 0 && dst_z == 0) {  // (1,1) -> (A,B)
    LocalTensor<T> dup_tmp;
    dup_tmp.SetAddrWithOffset(tmp_buf, 0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
    pipe_barrier(PIPE_V);
    const T scalarVlue = src.GetValue(0);
    Duplicate(dup_tmp[0], scalarVlue, dst_k);
    pipe_barrier(PIPE_V);
    T scalar = 0.0;
    for (int i = 0; i < dst_m; i++) {
      AscendC::Adds(dst[i * dst_k], dup_tmp[0], scalar, dst_k);
      pipe_barrier(PIPE_V);
    }
  } else if (src_k == 1 && src_m == 1 && src_z == dst_z) {
    const T scalar = 0.0;
    for (int i = 0; i < (dst_m * dst_k); i++) {
      if (i == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
        pipe_barrier(PIPE_V);
      }
      AscendC::Adds(dst[i * inner_offset], src[0], scalar, inner_offset);
      pipe_barrier(PIPE_V);
    }
  } else if (src_m == dst_m && src_k == 1 && src_z == 1) {
    uint16_t dst_offset = dst_k * dst_z;
    for (int i = 0; i < src_m; i++) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
      GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
      pipe_barrier(PIPE_V);
      const T scalarVlue = src.GetValue(i);
      Duplicate(dst[i * dst_offset], scalarVlue, dst_offset);
      pipe_barrier(PIPE_V);
      event_id = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
      AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event_id);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
  } else {
    ASSERT(false && "Broadcast size not support.");
  }
}

inline __aicore__ void Broadcast(const LocalTensor<uint8_t> &dst, const LocalTensor<uint8_t> &src, const uint16_t src_m,
                                 const uint16_t src_k, const uint16_t src_z, const uint16_t dst_m, const uint16_t dst_k,
                                 const uint16_t dst_z, LocalTensor<uint8_t> &tmp_buf) {
  AscendC::TEventID event_id = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event_id);
  const uint16_t k_repeat_size = ONE_REPEAT_BYTE_SIZE / sizeof(uint8_t);
  if (src_z != dst_z) {
    ASSERT(false && "Broadcast inner_axis mismatch is not supported.");
  }
  uint16_t inner_offset = src_z == 0 ? 1 : src_z;
  uint16_t dst_inner_offset = dst_k * inner_offset;
  LocalTensor<half> dup_tmp;
  dup_tmp.SetAddrWithOffset(tmp_buf, 0);
  if (src_m == 1 && src_k == dst_k) {  //(1,B) ->(A,B) or (1,B,C) ->(A,B,C)
    const uint8_t scalar = 0.0;
    for (int i = 0; i < dst_m; i++) {
      if (i == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
        pipe_barrier(PIPE_V);
      }
      Cast(dup_tmp[0], src[0], RoundMode::CAST_NONE, dst_inner_offset);
      pipe_barrier(PIPE_V);
      Cast(dst[i * dst_inner_offset], dup_tmp[0], RoundMode::CAST_NONE, dst_inner_offset);
      pipe_barrier(PIPE_V);
    }
  } else if (src_k == 1 && src_m == dst_m) {
    if (src_z == 0) {  // (A,1) -> (A,B)
      Cast(dup_tmp[0], src[0], RoundMode::CAST_NONE, src_m);
      pipe_barrier(PIPE_V);
      for (int i = 0; i < src_m; i++) {
        if (i == 0) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
          GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
          pipe_barrier(PIPE_V);
        }
        auto offset = KernelUtils::BlkAlign<half>(src_m);
        Duplicate(dup_tmp[offset], dup_tmp.GetValue(i), dst_k);
        pipe_barrier(PIPE_V);
        Cast(dst[i * dst_k], dup_tmp[offset], RoundMode::CAST_NONE, dst_k);
        pipe_barrier(PIPE_V);
      }
    } else {  // (A,1,C) -> (A,B,C)
      const uint8_t scalar = 0.0;
      for (int i = 0; i < src_m; i++) {
        if (i == 0) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
          GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
          pipe_barrier(PIPE_V);
        }
        for (int j = 0; j < dst_k; ++j) {
          Cast(dup_tmp[0], src[i * inner_offset], RoundMode::CAST_NONE, inner_offset);
          pipe_barrier(PIPE_V);
          Cast(dst[i * dst_inner_offset + inner_offset * j], dup_tmp[0], RoundMode::CAST_NONE, inner_offset);
          pipe_barrier(PIPE_V);
        }
      }
    }
  } else if (src_k == 1 && src_m == 1 && src_z == 0 && dst_z == 0) {  // (1,1) -> (A,B) 
    Cast(dup_tmp[0], src[0], RoundMode::CAST_NONE, 1);
    pipe_barrier(PIPE_V);
    Duplicate(dup_tmp[0], dup_tmp.GetValue(0), dst_k);
    pipe_barrier(PIPE_V);

    uint8_t scalar = 0.0;
    for (int i = 0; i < dst_m; i++) {
      if (i == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
        pipe_barrier(PIPE_V);
      }
      Cast(dst[i * dst_k], dup_tmp[0], RoundMode::CAST_NONE, dst_k);
      pipe_barrier(PIPE_V);
    }
  } else {
    ASSERT(false && "Broadcast size not support.");
  }
}

inline __aicore__ void Broadcast(const LocalTensor<int64_t> &dst, const LocalTensor<int64_t> &src,
                                 const uint16_t src_m, const uint16_t src_k, const uint16_t src_z, const uint16_t dst_m,
                                 const uint16_t dst_k, const uint16_t dst_z, LocalTensor<uint8_t> &tmp_buf) {
  AscendC::TEventID event_id = GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE2_S>();
  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event_id);
  const uint16_t k_repeat_size = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  if (src_z != dst_z) {
    ASSERT(false && "Broadcast inner_axis mismatch is not supported.");
  }
  LocalTensor<int32_t> dst_int32 = dst.ReinterpretCast<int32_t>();
  LocalTensor<int32_t> src_int32 = src.ReinterpretCast<int32_t>();
  uint16_t inner_offset = src_z == 0 ? 1 : src_z;
  uint16_t dst_inner_offset = dst_k * inner_offset;
  uint16_t kRatio = sizeof(int64_t) / sizeof(int32_t);
  if (src_m == 1 && src_k == dst_k) {  //(1,B) ->(A,B) or (1,B,C) ->(A,B,C)
    const int32_t scalar = 0.0;
    for (int i = 0; i < dst_m; i++) {
      if (i == 0) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
        pipe_barrier(PIPE_V);
      }
      AscendC::Adds(dst_int32[i * dst_inner_offset * kRatio], src_int32[0], scalar, dst_inner_offset * kRatio);
      pipe_barrier(PIPE_V);
    }
  } else if (src_k == 1 && src_m == dst_m) {
    if (src_z == 0) {  // (A,1) -> (A,B)
      for (int i = 0; i < src_m; i++) {
        if (i == 0) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
          GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
          pipe_barrier(PIPE_V);
        }
        Duplicate(dst[i * dst_k], src.GetValue(i), dst_k, tmp_buf);
        pipe_barrier(PIPE_V);
      }
    } else {  // (A,1,C) -> (A,B,C)
      const int32_t scalar = 0.0;
      for (int i = 0; i < src_m; i++) {
        if (i == 0) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
          GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
          pipe_barrier(PIPE_V);
        }
        for (int j = 0; j < dst_k; ++j) {
          AscendC::Adds(dst_int32[(i * dst_inner_offset + inner_offset * j) * kRatio],
                        src_int32[i * inner_offset * kRatio], scalar, inner_offset * kRatio);
          pipe_barrier(PIPE_V);
        }
      }
    }
  } else if (src_k == 1 && src_m == 1 && src_z == 0 && dst_z == 0) {  // (1,1) -> (A,B)
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id);
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE2_S>(event_id);
    pipe_barrier(PIPE_V);
    const int64_t scalarVlue = src.GetValue(0);
    Duplicate(dst[0], scalarVlue, dst_k, tmp_buf);
    pipe_barrier(PIPE_V);
    int32_t scalar = 0.0;
    for (int i = 0; i < dst_m; i++) {
      AscendC::Adds(dst_int32[i * dst_k * kRatio], dst_int32[0], scalar, dst_k * kRatio);
      pipe_barrier(PIPE_V);
    }
  } else {
    ASSERT(false && "Broadcast size not support.");
  }
}

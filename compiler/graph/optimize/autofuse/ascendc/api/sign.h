#include "kernel_operator.h"

template <typename T>
inline __aicore__ void SignExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src,
                                  const uint32_t size, AscendC::LocalTensor<uint8_t> &tmp_buf) {
  if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
    // AscendApi 支持 half/float类型直接调用
    AscendC::Sign(dst, src, tmp_buf, size);
    return;
  }

  // int16/int32/int64 转换成float类型 再调用AscendC::Sign

  uint32_t offset = tmp_buf.GetSize() / 2;

  // Prepare float type tensor for src
  AscendC::LocalTensor<float> float_src = tmp_buf[0].template ReinterpretCast<float>();
  float_src.SetSize(offset / sizeof(float));

  // Prepare float type tensor for dst
  AscendC::LocalTensor<float> float_dst = tmp_buf[offset].template ReinterpretCast<float>();
  float_dst.SetSize((tmp_buf.GetSize() - offset) / sizeof(float));

  int calc_size = 0;

  // Calc when size > max_repeat
  int max_repeat = float_src.GetSize() / (AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(float));
  max_repeat = max_repeat > AscendC::MAX_REPEAT_NUM ? AscendC::MAX_REPEAT_NUM : max_repeat;
  const int max_repeat_calc_size = max_repeat * AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(float);
  for (; calc_size + max_repeat_calc_size < size; calc_size += max_repeat_calc_size) {
    AscendC::Cast(float_src[0], src[calc_size], AscendC::RoundMode::CAST_ROUND, max_repeat_calc_size);
    AscendC::Sign(float_dst[0], float_src[0], max_repeat_calc_size);
    AscendC::Cast(dst[calc_size], float_dst[0], AscendC::RoundMode::CAST_ROUND, max_repeat_calc_size);
  }

  // Calc max_repeat > size > one_repeat
  constexpr int one_repeat_calc_size = AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(float);
  if (calc_size + one_repeat_calc_size <= size) {
    const int repeat = (size - calc_size) / one_repeat_calc_size;
    AscendC::Cast(float_src[0], src[calc_size], AscendC::RoundMode::CAST_ROUND, repeat * one_repeat_calc_size);
    AscendC::Sign(float_dst[0], float_src[0], repeat * one_repeat_calc_size);
    AscendC::Cast(dst[calc_size], float_dst[0], AscendC::RoundMode::CAST_ROUND, repeat * one_repeat_calc_size);
    calc_size += repeat * one_repeat_calc_size;
  }

  // Calc when one_repeat > size
  if (calc_size < size) {
    AscendC::Cast(float_src[0], src[calc_size], AscendC::RoundMode::CAST_ROUND, size - calc_size);
    AscendC::Sign(float_dst[0], float_src[0], size - calc_size);
    AscendC::Cast(dst[calc_size], float_dst[0], AscendC::RoundMode::CAST_ROUND, size - calc_size);
    }
}

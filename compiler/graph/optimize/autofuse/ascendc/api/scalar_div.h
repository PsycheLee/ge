#include "kernel_operator.h"

template <typename T>
inline __aicore__ void ScalarDiv(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T constant_x, const uint32_t cal_cnt, LocalTensor<uint8_t>& tmp_buf)
{
  const uint16_t max_size = 8192;
  const uint16_t max_cnt = max_size / sizeof(T);
  const int32_t loop_num = cal_cnt / max_cnt;

  LocalTensor<T> tmp = tmp_buf[0].template ReinterpretCast<T>();

  int32_t cnt = 0;
  pipe_barrier(PIPE_V);
  Duplicate(tmp[0], constant_x, max_cnt);
  for (int loop = 0; loop < loop_num; loop++) {
    pipe_barrier(PIPE_V);
    Div(dst[cnt], tmp[0], src[cnt], max_cnt);
    pipe_barrier(PIPE_V);
    cnt += max_cnt;
  }
  int32_t tail_cnt = cal_cnt - cnt;
  if (tail_cnt > 0) {
    pipe_barrier(PIPE_V);
    Duplicate(tmp[0], constant_x, tail_cnt);
    pipe_barrier(PIPE_V);
    Div(dst[cnt], tmp[0], src[cnt], tail_cnt);
    pipe_barrier(PIPE_V);
  }
}

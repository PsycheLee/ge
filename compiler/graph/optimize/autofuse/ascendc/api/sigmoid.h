#include "kernel_operator.h"

template <typename T>
inline __aicore__ void SigmoidExtend(const LocalTensor<T>& dst, const LocalTensor<T>& src, const uint32_t cal_cnt, LocalTensor<uint8_t>& tmp_buf)
{
  const uint16_t max_cnt = 8192 / sizeof(T);
  const int32_t loop_num = cal_cnt / max_cnt;
  int32_t cnt = 0;

  for (int loop = 0; loop < loop_num; loop++) {
    pipe_barrier(PIPE_V);
    Sigmoid(dst[cnt], src[cnt], tmp_buf, max_cnt);
    cnt += max_cnt;
  }
  int32_t tail_cnt = cal_cnt - cnt;
  if (tail_cnt > 0) {
    pipe_barrier(PIPE_V);
    Sigmoid(dst[cnt], src[cnt], tmp_buf, tail_cnt);
  }
}

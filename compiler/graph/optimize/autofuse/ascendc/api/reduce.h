#include "kernel_operator.h"

template<typename T>
inline __aicore__ void WholeReduceSumAdapt(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                         const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                         const int32_t srcRepStride, ReduceOrder order, const int32_t k) {
    WholeReduceSum(dstLocal, srcLocal, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride);
}

template<typename T>
inline __aicore__ void WholeReduceMaxAdapt(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                         const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                         const int32_t srcRepStride, ReduceOrder order, const int32_t k) {
    WholeReduceMax(dstLocal, srcLocal, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, order);
}

template<typename T>
inline __aicore__ void WholeReduceMinAdapt(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                         const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                         const int32_t srcRepStride, ReduceOrder order, const int32_t k) {
    WholeReduceMin(dstLocal, srcLocal, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride, order);
}

template<typename T>
inline __aicore__ void WholeReduceMeanAdapt(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                         const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                         const int32_t srcRepStride, ReduceOrder order, const int32_t k) {
    WholeReduceSum(dstLocal, srcLocal, mask, repeatTimes, dstRepStride, srcBlkStride, srcRepStride);
    Muls(dstLocal, dstLocal, static_cast<T>(static_cast<float>(1) / static_cast<float>(k)), repeatTimes);
}

template <typename T,
          void (*WholeReduceFunc)(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal, const int32_t mask,
                                  const int32_t repeatTimes, const int32_t dstRepStride, const int32_t srcBlkStride,
                                  const int32_t srcRepStride, ReduceOrder order, const int32_t k),
          void (*BinaryFunc)(const LocalTensor<T> &dstLocal, const LocalTensor<T> &src0Local,
                             const LocalTensor<T> &src1Local, const int32_t &calCount)>
inline __aicore__ void ReduceLast(const LocalTensor<T> &dst, const LocalTensor<T> &src, const int32_t m, const int32_t k, const int32_t stride, LocalTensor<uint8_t>& tmp_buf) {
    const uint16_t k_repeat_size = ONE_REPEAT_BYTE_SIZE / sizeof(T);
    const uint16_t m_repeat_size = MAX_REPEAT_TIMES * sizeof(T) / ONE_BLK_SIZE * ONE_BLK_SIZE / sizeof(T);
    int32_t srcRepStride = KernelUtils::BlkNum<T>(stride);
    if (m <= m_repeat_size && k <= k_repeat_size && (stride % KernelUtils::BlkSize<T>() == 0)) {
      WholeReduceFunc(dst, src, k, m, 1, 1, srcRepStride, ReduceOrder::ORDER_ONLY_VALUE, k);
    } else if (m > m_repeat_size && k <= k_repeat_size && (stride % KernelUtils::BlkSize<T>() == 0)) {
      for (int i = 0; i < m; i += m_repeat_size) {
        WholeReduceFunc(dst[i], src[i*k], k, KernelUtils::Min(m - i, m_repeat_size), 1, 1, srcRepStride, ReduceOrder::ORDER_ONLY_VALUE, k);
      }
    } else if (m < m_repeat_size && k > k_repeat_size && (stride % KernelUtils::BlkSize<T>() == 0)) {
      LocalTensor<T> tmp_tensor = tmp_buf[0].template ReinterpretCast<T>();
      pipe_barrier(PIPE_V);
      WholeReduceFunc(dst, src, k_repeat_size, m, 1, 1, srcRepStride, ReduceOrder::ORDER_ONLY_VALUE, k);
      for (int i = k_repeat_size; i < k; i += k_repeat_size) {
        pipe_barrier(PIPE_V);
        WholeReduceFunc(tmp_tensor, src[i], i + k_repeat_size < k ? k_repeat_size : k - i, m, 1, 1, srcRepStride, ReduceOrder::ORDER_ONLY_VALUE, k);
        pipe_barrier(PIPE_V);
        BinaryFunc(dst, dst, tmp_tensor, m);
      }
    } else {
      ASSERT(false && "Reduce k size not support.");
    }
}

__aicore__ inline int64_t GetCacheID(const int64_t idx) {
  return bcnt1(idx ^ (idx + 1)) - 1;
}

template <typename T, 
          void (*operatorFunc)(const LocalTensor<T> &, const LocalTensor<T> &, const LocalTensor<T> &, const int32_t &)>
__aicore__ inline void CacheUpdate(const LocalTensor<T> &dst, const LocalTensor<T> &src, int64_t index, int64_t dim_a) {
  int64_t align_num = ONE_BLK_SIZE / sizeof(T);
  int64_t dim_a_align = (dim_a + align_num - 1) / align_num * align_num;
  int64_t cache_id = GetCacheID(index);
  int64_t cache_offset = cache_id * dim_a_align;
  for (uint64_t i = 0; i < cache_id; i++) {
    operatorFunc(src, dst[i * dim_a_align], src, dim_a);
    pipe_barrier(PIPE_V);
  }
  pipe_barrier(PIPE_V);
  DataCopy(dst[cache_offset], src, dim_a_align);
}

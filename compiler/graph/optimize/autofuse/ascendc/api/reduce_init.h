#include "kernel_operator.h"

constexpr int32_t kReduceOpMin = 0;
constexpr int32_t kReduceOpMax = 1;
constexpr int32_t kReduceOpSum = 2;
constexpr int32_t kReduceOpProd = 3;
constexpr int32_t kReduceOpAny = 4;
constexpr int32_t kReduceOpAll = 5;
constexpr int32_t kReduceOpMean = 6;

template <typename T, bool isReuseSource = false, int32_t operatorType = 0>
inline __aicore__ void AREntireTailFold(const LocalTensor<T> &dst, const LocalTensor<T> &src0,
                                        const LocalTensor<T> &src1, const int32_t dim_a, const int32_t total_dim_r) {
  if constexpr (isReuseSource) {
    if constexpr (operatorType == kReduceOpSum || operatorType == kReduceOpMean) {
      Add(src0, src0, src1, dim_a * total_dim_r);
    } else if constexpr (operatorType == kReduceOpProd) {
      Mul(src0, src0, src1, dim_a * total_dim_r);
    }
  } else {
    if constexpr (operatorType == kReduceOpSum || operatorType == kReduceOpMean) {
      Add(dst, src0, src1, dim_a * total_dim_r);
    } else if constexpr (operatorType == kReduceOpProd) {
      Mul(dst, src0, src1, dim_a * total_dim_r);
    }
  }
}

template <typename T, bool isReuseSource = false, int32_t operatorType = 0>
inline __aicore__ void RAEntireTailFold(const LocalTensor<T> &dst, const LocalTensor<T> &src0,
                                        const LocalTensor<T> &src1, const int32_t dim_a, const int32_t total_dim_r,
                                        const int32_t tail_dim_r) {
  if constexpr (isReuseSource) {
    if constexpr (operatorType == kReduceOpSum || operatorType == kReduceOpMean) {
      Add(src0, src0, src1, tail_dim_r * dim_a);
    } else if constexpr (operatorType == kReduceOpProd) {
      Mul(src0, src0, src1, tail_dim_r * dim_a);
    }
  } else {
    if constexpr (operatorType == kReduceOpSum || operatorType == kReduceOpMean) {
      Add(dst, src0, src1, tail_dim_r * dim_a);
      if (total_dim_r > tail_dim_r) {
        DataCopy(dst[tail_dim_r * dim_a], src0[tail_dim_r * dim_a], (total_dim_r - tail_dim_r) * dim_a);
      }
    } else if constexpr (operatorType == kReduceOpProd) {
      Mul(dst, src0, src1, tail_dim_r * dim_a);
      if (total_dim_r > tail_dim_r) {
        DataCopy(dst[tail_dim_r * dim_a], src0[tail_dim_r * dim_a], (total_dim_r - tail_dim_r) * dim_a);
      }
    }
  }
}

template <typename T, bool isReuseSource = false, bool isAr = false, int32_t operatorType = 0>
inline __aicore__ void EntireTailFold(const LocalTensor<T> &dst, const LocalTensor<T> &src0, const LocalTensor<T> &src1,
                                      const int32_t dim_a, const int32_t total_dim_r, const int32_t tail_dim_r) {
  if constexpr (isAr) {
    return AREntireTailFold<T, isReuseSource, operatorType>(dst, src0, src1, dim_a, total_dim_r);
  } else {
    return RAEntireTailFold<T, isReuseSource, operatorType>(dst, src0, src1, dim_a, total_dim_r, tail_dim_r);
  }
}
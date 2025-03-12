#include "kernel_operator.h"

namespace {

constexpr inline __aicore__ unsigned int Ceiling(float num) {
  int ceil_num = (int)num;
  return (num == (float)ceil_num) ? ceil_num : (ceil_num + 1);
}

constexpr inline __aicore__ unsigned int Ceiling(unsigned int num) {
  return num;
}

constexpr inline __aicore__ float Rational(float a, float b) {
  return (a / b);
}

}
namespace KernelUtils {
constexpr inline __aicore__ int Ceil(float num) {
int ceil_num = (int)num;
return num == (float)ceil_num ? ceil_num : (ceil_num + 1);
}

template <typename T>
constexpr inline __aicore__ T Min(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Min(const T a, const Ts... ts) {
  return a > Min(ts...) ? Min(ts...) : a;
}


template <typename T>
constexpr inline __aicore__ T Max(const T a) {
  return a;
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Max(const T a, const Ts... ts) {
  return a > Max(ts...) ? a : Max(ts...);
}

template <typename T, typename... Ts>
constexpr inline __aicore__ T Sum(const T a, const Ts... ts) {
  return (a + ... + ts);
}

template<typename DataType>
constexpr inline __aicore__ uint16_t BlkSize() {
  return ONE_BLK_SIZE / sizeof(DataType);
}

template<typename DataType>
constexpr inline __aicore__ uint32_t BlkNum(uint32_t size) {
  return size / BlkSize<DataType>();
}

template<typename DataType>
constexpr inline __aicore__ uint16_t RptSize() {
  return ONE_REPEAT_BYTE_SIZE / sizeof(DataType);
}

template<typename DataType>
constexpr inline __aicore__ uint32_t RptNum(uint32_t size) {
  return size / RptSize<DataType>();
}

template<typename DataType>
constexpr inline __aicore__ uint32_t MaxRptSize() {
  return MAX_REPEAT_NUM * RptSize<DataType>();
}

template<typename DataType>
constexpr inline __aicore__ uint32_t BlkAlign(uint32_t size) {
  return (size * sizeof(DataType) + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE / sizeof(DataType);
}

constexpr inline __aicore__ uint32_t SizeAlign(uint32_t size, uint32_t align_size) {
  return (size + align_size - 1) / align_size * align_size;
}

template <typename T, typename T1>
inline __aicore__ LocalTensor<T> NewTensor(LocalTensor<T1> &tmp_buf, uint32_t offset, uint32_t cnt) {
  AscendC::LocalTensor<T> alloc_buf;
  alloc_buf.SetAddrWithOffset(tmp_buf, offset);
  alloc_buf.SetSize(cnt);
  return alloc_buf;
}

template <std::size_t N>
__aicore__ inline void GetAxesIndices(int64_t (&axesIndices)[N], int64_t prodIdx, const int64_t (&totalDims)[N],
                                      int64_t totalProduct) {
  for (int64_t idx = 0; idx < N; idx++) {
    totalProduct = totalProduct / totalDims[idx];
    int64_t curIdx = prodIdx / totalProduct;
    axesIndices[idx] = curIdx;
    prodIdx = prodIdx - curIdx * totalProduct;
  }
  return;
}

template <std::size_t N>
__aicore__ inline void UpdateAxesIndices(int64_t (&axesIndices)[N], const int64_t (&totalDims)[N]) {
  axesIndices[N - 1]++;
  for (int64_t idx = N - 1; idx >= 0; idx--) {
    if (axesIndices[idx] == totalDims[idx]) {
      axesIndices[idx] = 0;
      axesIndices[idx - 1]++;
    }
  }

  return;
}

template <std::size_t N>
__aicore__ inline int64_t GetGmOffset(const int64_t (&axesIndices)[N], const int64_t (&totalStrides)[N]) {
  int64_t gmOffset = 0;
  for (int64_t idx = 0; idx < N; idx++) {
    gmOffset += axesIndices[idx] * totalStrides[idx];
  }
  return gmOffset;
}

}  // namespace KernelUtils

#include "kernel_operator.h"

template <typename T>
inline __aicore__ void DataCopyExtend(const AscendC::GlobalTensor<T> &dst,
                                      const AscendC::LocalTensor<T> &src,
                                      uint32_t size) {
  AscendC::DataCopyExtParams param(1, size * sizeof(T), 0, 0, 0);
  AscendC::DataCopyPad(dst, src, param);
}

/**
 * @brief 将[srcM, srcN]拷贝到[dstM, dstN]
 * 等价为: dst[:dstM, :dstN] = src[:srcM, :srcN]
 */
template <typename T>
inline __aicore__ void DataCopyExtend(const AscendC::GlobalTensor<T> &dst,
                                      const AscendC::LocalTensor<T> &src,
                                      uint32_t dstM, uint32_t dstN,
                                      uint32_t srcM, uint32_t srcN) {
  if (srcN == dstN) {
    DataCopyExtend(dst, src, srcM * srcN);
    return;
  }

  ASSERT((srcN % KernelUtils::BlkSize<T>() == 0) && "DataCopyExtend need local tensor align to block len.");
  ASSERT((dstM >= srcM) && "DataCopyExtend only support stride on GlobalTensor");
  uint32_t srcStride = 0;
  uint32_t dstStride = 0;
  uint32_t blockLen = 0;
  if (srcN >= dstN) {
    blockLen = dstN * sizeof(T);
    srcStride = (srcN - dstN) * sizeof(T) / 32;
  } else {
    blockLen = srcN * sizeof(T);
    dstStride = (dstN - srcN) * sizeof(T);
  }

  for (int i = 0; i < srcM / MAX_REPEAT_TIMES; i++) {
    AscendC::DataCopyExtParams param(MAX_REPEAT_TIMES, blockLen, srcStride, dstStride, 0);
    AscendC::DataCopyPad(dst[i * MAX_REPEAT_TIMES * dstN],
                         src[i * MAX_REPEAT_TIMES * srcN],
                         param);
  }

  if (srcM % MAX_REPEAT_TIMES > 0) {
    AscendC::DataCopyExtParams param(srcM % MAX_REPEAT_TIMES, blockLen, srcStride, dstStride, 0);
    AscendC::DataCopyPad(dst[srcM / MAX_REPEAT_TIMES * MAX_REPEAT_TIMES * dstN],
                         src[srcM / MAX_REPEAT_TIMES * MAX_REPEAT_TIMES * srcN],
                         param);
  }
}

template <typename T>
inline __aicore__ void DataCopyExtend(const AscendC::LocalTensor<T> &dst,
                                      const AscendC::GlobalTensor<T> &src,
                                      uint32_t size) {
  AscendC::DataCopyExtParams param(1, size * sizeof(T), 0, 0, 0);
  AscendC::DataCopyPad(dst, src, param, AscendC::DataCopyPadExtParams<T>());
}

/**
 * @brief 将[srcM, srcN]拷贝到[dstM, dstN]
 * 等价为: dst[:dstM, :dstN] = src[:srcM, :srcN]
 */
template <typename T>
inline __aicore__ void DataCopyExtend(const AscendC::LocalTensor<T> &dst,
                                      const AscendC::GlobalTensor<T> &src,
                                      uint32_t dstM, uint32_t dstN,
                                      uint32_t srcM, uint32_t srcN) {
  if (dstN == srcN) {
    DataCopyExtend(dst, src, srcM * srcN);
    return;
  }

  ASSERT((dstN % KernelUtils::BlkSize<T>() == 0) && "DataCopyExtend need local tensor align to block len.");
  ASSERT((srcM >= dstM) && "DataCopyExtend only support stride on GlobalTensor");
  uint32_t srcStride = 0;
  uint32_t dstStride = 0;
  uint32_t blockLen = 0;
  if (srcN >= dstN) {
    blockLen = dstN * sizeof(T);
    srcStride = (srcN - dstN) * sizeof(T);
  } else {
    blockLen = srcN * sizeof(T);
    dstStride = (dstN - srcN) * sizeof(T) / 32;
  }

  for (int i = 0; i < dstM / MAX_REPEAT_TIMES; i++) {
    AscendC::DataCopyExtParams param(MAX_REPEAT_TIMES, blockLen, srcStride, dstStride, 0);
    AscendC::DataCopyPad(dst[i * MAX_REPEAT_TIMES * dstN],
                         src[i * MAX_REPEAT_TIMES * srcN],
                         param, AscendC::DataCopyPadExtParams<T>());
  }

  if (dstM % MAX_REPEAT_TIMES > 0) {
    AscendC::DataCopyExtParams param(dstM % MAX_REPEAT_TIMES, blockLen, srcStride, dstStride, 0);
    AscendC::DataCopyPad(dst[dstM / MAX_REPEAT_TIMES * MAX_REPEAT_TIMES * dstN],
                         src[dstM / MAX_REPEAT_TIMES * MAX_REPEAT_TIMES * srcN],
                         param, AscendC::DataCopyPadExtParams<T>());
  }
}

template <typename T>
inline __aicore__ void DataCopyPadExtend(const AscendC::GlobalTensor<T> &dst,
                                      const AscendC::LocalTensor<T> &src,
                                      uint32_t block_count, uint32_t block_len, uint32_t src_stride,
                                      uint32_t dst_stride) {
  uint32_t align_num = ONE_BLK_SIZE / sizeof(T);
  AscendC::DataCopyExtParams param;
  param.blockCount = block_count;
  param.blockLen = block_len * sizeof(T);
  param.srcStride = src_stride / align_num;
  param.dstStride = dst_stride * sizeof(T);

  AscendC::DataCopyPad(dst, src, param);
}
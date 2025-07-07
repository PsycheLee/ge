/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_TRANSPOSE_H__
#define __ASCENDC_API_TRANSPOSE_H__

#include "kernel_operator.h"

namespace codegen {

struct ConfusionTranspose3DTiling {
  uint32_t height;
  uint32_t width;
  uint32_t channel;
  uint32_t highBlock;
  uint32_t stride;
  uint32_t blockSize;
  uint32_t repeat;
};

struct ConfusionTranspose4DTiling {
  uint32_t height;
  uint32_t width;
  uint32_t channel;
  uint32_t batch;
  uint32_t highBlock;
  uint32_t stride;
  uint32_t blockSize;
  uint32_t repeat;
};

struct ConfusionTransposeNLast3DTiling {
  uint32_t blockLen;
  uint32_t blockCount;
  uint32_t srcStride;
  uint32_t dstStride;
  uint32_t thirdDimSrcStride;
  uint32_t thirdDimDstStride;
  uint32_t thirdDimCnt;
};

struct ConfusionTransposeNLast4DTiling {
  uint32_t blockLen;
  uint32_t blockCount;
  uint32_t srcStride;
  uint32_t dstStride;
  uint32_t thirdDimSrcStride;
  uint32_t thirdDimDstStride;
  uint32_t thirdDimCnt;
  uint32_t fourthDimSrcStride;
  uint32_t fourthDimDstStride;
  uint32_t fourthDimCnt;
};

/* 3维非尾轴转置场景，尾轴较小时，需要进行UB重排，UB内使用DataCopy重排 */
template <typename T>
__aicore__ inline void ConfusionTransposeNLast3DCompute(const LocalTensor<T> &dstTensor,
                                                        const LocalTensor<T> &srcTensor,
                                                        const ConfusionTransposeNLast3DTiling &tiling) {
  AscendC::DataCopyParams dataCopyParams;

  dataCopyParams.blockCount = tiling.blockCount;
  dataCopyParams.blockLen = tiling.blockLen;
  dataCopyParams.srcStride = tiling.srcStride;
  dataCopyParams.dstStride = tiling.dstStride;

  for (int32_t i = 0; i < tiling.thirdDimCnt; i++) {
    AscendC::DataCopy(dstTensor[i * tiling.thirdDimDstStride], srcTensor[i * tiling.thirdDimSrcStride], dataCopyParams);
  }
}

/* 4维非尾轴转置场景，尾轴较小时，需要进行UB重拍，UB内使用DataCopy重排*/
template <typename T>
__aicore__ inline void ConfusionTransposeNLast4DCompute(const LocalTensor<T> &dstTensor,
                                                        const LocalTensor<T> &srcTensor,
                                                        const ConfusionTransposeNLast4DTiling &tiling) {
  AscendC::DataCopyParams dataCopyParams;

  dataCopyParams.blockCount = tiling.blockCount;
  dataCopyParams.blockLen = tiling.blockLen;
  dataCopyParams.srcStride = tiling.srcStride;
  dataCopyParams.dstStride = tiling.dstStride;

  for (int32_t i = 0; i < tiling.fourthDimCnt; i++) {
    for (int32_t j = 0; j < tiling.thirdDimCnt; j++) {
      AscendC::DataCopy(dstTensor[i * tiling.fourthDimDstStride + j * tiling.thirdDimDstStride],
                        srcTensor[i * tiling.fourthDimSrcStride + j * tiling.thirdDimSrcStride], dataCopyParams);
    }
  }
}

/* 3维尾轴转置场景，需要进行UB重拍，UB内使用TransDataTo5HD重排   021 */
template <typename T>
__aicore__ inline void ConfusionTranspose021Compute(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                    const ConfusionTranspose3DTiling &tiling) {
  uint64_t dstLocalList[NCHW_CONV_ADDR_LIST_SIZE];
  uint64_t srcLocalList[NCHW_CONV_ADDR_LIST_SIZE];

  AscendC::TransDataTo5HDParams transDataTo5HdParams;
  transDataTo5HdParams.repeatTimes = tiling.repeat;
  transDataTo5HdParams.srcRepStride = transDataTo5HdParams.repeatTimes > 1 ? 1 : 0;
  transDataTo5HdParams.dstRepStride = transDataTo5HdParams.repeatTimes > 1 ? tiling.stride : 0;
  for (int32_t c = 0; c < tiling.channel; c++) {
    for (int32_t i = 0; i < tiling.highBlock; i++) {
      if constexpr (sizeof(T) == sizeof(half)) {
        for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m++) {
          dstLocalList[m] =
              (uint64_t)dstTensor[c * tiling.width * tiling.height + i * BLOCK_CUBE + tiling.height * m].GetPhyAddr();
        }
        for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
          srcLocalList[n] =
              (uint64_t)srcTensor[c * tiling.width * tiling.height + i * tiling.width * BLOCK_CUBE + tiling.width * n]
                  .GetPhyAddr();
        }
        TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataTo5HdParams);
      } else if constexpr (sizeof(T) == sizeof(float)) {
        for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m += 2) {
          dstLocalList[m] =
              (uint64_t)dstTensor[c * tiling.width * tiling.height + i * BLOCK_CUBE + tiling.height * (m / 2)]
                  .GetPhyAddr();
          dstLocalList[m + 1] = (uint64_t)dstTensor[c * tiling.width * tiling.height + i * BLOCK_CUBE +
                                                    tiling.height * (m / 2) + tiling.blockSize]
                                    .GetPhyAddr();
        }
        for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
          srcLocalList[n] =
              (uint64_t)srcTensor[c * tiling.width * tiling.height + i * tiling.width * BLOCK_CUBE + tiling.width * n]
                  .GetPhyAddr();
        }
        TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataTo5HdParams);
      }
    }
  }
}

/* 3维尾轴转置场景，需要进行UB重拍，UB内使用TransDataTo5HD重排   210 */
template <typename T>
__aicore__ inline void ConfusionTranspose210Compute(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                    const ConfusionTranspose3DTiling &tiling) {
  uint64_t dstLocalList[NCHW_CONV_ADDR_LIST_SIZE];
  uint64_t srcLocalList[NCHW_CONV_ADDR_LIST_SIZE];

  AscendC::TransDataTo5HDParams transDataTo5HdParams;
  transDataTo5HdParams.repeatTimes = tiling.repeat;
  transDataTo5HdParams.srcRepStride = transDataTo5HdParams.repeatTimes > 1 ? 1 : 0;
  transDataTo5HdParams.dstRepStride = transDataTo5HdParams.repeatTimes > 1 ? tiling.stride : 0;
  for (int32_t h = 0; h < tiling.height; h++) {
    for (int32_t i = 0; i < tiling.highBlock; i++) {
      if constexpr (sizeof(T) == sizeof(half)) {
        for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m++) {
          dstLocalList[m] =
              (uint64_t)dstTensor[h * tiling.channel + i * BLOCK_CUBE + tiling.height * tiling.channel * m]
                  .GetPhyAddr();
        }
        for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
          srcLocalList[n] = (uint64_t)srcTensor[h * tiling.width + i * tiling.height * tiling.width * BLOCK_CUBE +
                                                tiling.height * tiling.width * n]
                                .GetPhyAddr();
        }
        TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataTo5HdParams);
      } else if constexpr (sizeof(T) == sizeof(float)) {
        for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m += 2) {
          dstLocalList[m] =
              (uint64_t)dstTensor[h * tiling.channel + i * BLOCK_CUBE + tiling.height * tiling.channel * (m / 2)]
                  .GetPhyAddr();
          dstLocalList[m + 1] = (uint64_t)dstTensor[h * tiling.channel + i * BLOCK_CUBE +
                                                    tiling.height * tiling.channel * (m / 2) + tiling.blockSize]
                                    .GetPhyAddr();
        }
        for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
          srcLocalList[n] = (uint64_t)srcTensor[h * tiling.width + i * tiling.height * tiling.width * BLOCK_CUBE +
                                                tiling.height * tiling.width * n]
                                .GetPhyAddr();
        }
        TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataTo5HdParams);
      }
    }
  }
}

/* 4维尾轴转置场景，需要进行UB重拍，UB内使用TransDataTo5HD重排   0321 */
template <typename T>
struct AddressSetupParams {
  const LocalTensor<T> &dstTensor;
  const LocalTensor<T> &srcTensor;
  const ConfusionTranspose4DTiling &tiling;
  int32_t b;
  int32_t h;
  int32_t i;
};

template <typename T>
__aicore__ inline void SetupDstAddresses(uint64_t dstLocalList[], const AddressSetupParams<T> &params) {
  if constexpr (sizeof(T) == sizeof(half)) {
    for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m++) {
      dstLocalList[m] = (uint64_t)params
                            .dstTensor[params.b * params.tiling.channel * params.tiling.height * params.tiling.width +
                                       params.h * params.tiling.channel + params.i * BLOCK_CUBE +
                                       params.tiling.height * params.tiling.channel * m]
                            .GetPhyAddr();
    }
  } else if constexpr (sizeof(T) == sizeof(float)) {
    for (int32_t m = 0; m < NCHW_CONV_ADDR_LIST_SIZE; m += 2) {
      dstLocalList[m] = (uint64_t)params
                            .dstTensor[params.b * params.tiling.channel * params.tiling.height * params.tiling.width +
                                       params.h * params.tiling.channel + params.i * BLOCK_CUBE +
                                       params.tiling.height * params.tiling.channel * (m / 2)]
                            .GetPhyAddr();
      dstLocalList[m + 1] =
          (uint64_t)params
              .dstTensor[params.b * params.tiling.channel * params.tiling.height * params.tiling.width +
                         params.h * params.tiling.channel + params.i * BLOCK_CUBE +
                         params.tiling.height * params.tiling.channel * (m / 2) + params.tiling.blockSize]
              .GetPhyAddr();
    }
  }
}

template <typename T>
__aicore__ inline void SetupSrcAddresses(uint64_t srcLocalList[], const AddressSetupParams<T> &params) {
  for (int32_t n = 0; n < NCHW_CONV_ADDR_LIST_SIZE; n++) {
    srcLocalList[n] = (uint64_t)params
                          .srcTensor[params.b * params.tiling.channel * params.tiling.height * params.tiling.width +
                                     params.h * params.tiling.width +
                                     params.i * params.tiling.height * params.tiling.width * BLOCK_CUBE +
                                     params.tiling.height * params.tiling.width * n]
                          .GetPhyAddr();
  }
}

template <typename T>
__aicore__ inline void ConfusionTranspose0321Compute(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                     const ConfusionTranspose4DTiling &tiling) {
  uint64_t dstLocalList[NCHW_CONV_ADDR_LIST_SIZE];
  uint64_t srcLocalList[NCHW_CONV_ADDR_LIST_SIZE];

  AscendC::TransDataTo5HDParams transDataTo5HdParams;
  transDataTo5HdParams.repeatTimes = tiling.repeat;
  transDataTo5HdParams.srcRepStride = transDataTo5HdParams.repeatTimes > 1 ? 1 : 0;
  transDataTo5HdParams.dstRepStride = transDataTo5HdParams.repeatTimes > 1 ? tiling.stride : 0;

  AddressSetupParams<T> params = {.dstTensor = dstTensor, .srcTensor = srcTensor, .tiling = tiling};

  for (params.b = 0; params.b < tiling.batch; params.b++) {
    for (params.h = 0; params.h < tiling.height; params.h++) {
      for (params.i = 0; params.i < tiling.highBlock; params.i++) {
        SetupDstAddresses(dstLocalList, params);
        SetupSrcAddresses(srcLocalList, params);
        TransDataTo5HD<T>(dstLocalList, srcLocalList, transDataTo5HdParams);
      }
    }
  }
}

/* scene7：{ shape:[s0,s1], format:"ND"} -->{ shape:[s1, s0], format:"ND"} */
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd10(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                 ConfusionTransposeOnlyTiling &tiling) {
  AscendC::ConfusionTransposeOnlyCompute(dstTensor, srcTensor, tiling);
}

/* scene8：{ shape:[s0,s1,s2], format:"ND"} -->{ shape:[s1, s0, s2], format:"ND"} */
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd102(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                  const ConfusionTransposeNLast3DTiling &tiling) {
  ConfusionTransposeNLast3DCompute(dstTensor, srcTensor, tiling);
}

/* scene9：{ shape:[s0,s1,s2,s3], format:"ND"} -->{ shape:[s0,s2,s1,s3], format:"ND"}*/
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd0213(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                   const ConfusionTransposeNLast4DTiling &tiling) {
  ConfusionTransposeNLast4DCompute(dstTensor, srcTensor, tiling);
}

/*scene10：{ shape:[s0,s1,s2,s3], format:"ND"} -->{ shape:[s2,s1,s0,s3], format:"ND"}*/
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd2103(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                   const ConfusionTransposeNLast4DTiling &tiling) {
  ConfusionTransposeNLast4DCompute(dstTensor, srcTensor, tiling);
}

/*scene11：{ shape:[s0,s1,s2], format:"ND"} -->{ shape:[s0, s2, s1], format:"ND"}*/
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd021(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                  const ConfusionTranspose3DTiling &tiling) {
  ConfusionTranspose021Compute(dstTensor, srcTensor, tiling);
}

/*scene12：{ shape:[s0,s1,s2], format:"ND"} -->{ shape:[s2, s1, s0], format:"ND"}*/
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd210(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                  const ConfusionTranspose3DTiling &tiling) {
  ConfusionTranspose210Compute(dstTensor, srcTensor, tiling);
}

/*scene13：{ shape:[s0,s1,s2,s3], format:"ND"} -->{ shape:[s0,s3,s2,s1], format:"ND"}*/
template <typename T>
__aicore__ inline void ConfusionTransposeNd2Nd0321(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                                   const ConfusionTranspose4DTiling &tiling) {
  ConfusionTranspose0321Compute(dstTensor, srcTensor, tiling);
}

template <typename T>
__aicore__ inline void ConfusionTransposeImpl(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                              const LocalTensor<uint8_t> &sharedTmpBuffer,
                                              AutoFuseTransposeType transposeType,
                                              ConfusionTransposeTiling &tiling) {
  if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_ONLY) {
    ConfusionTransposeNd2Nd10(dstTensor, srcTensor, reinterpret_cast<ConfusionTransposeOnlyTiling &>(tiling));
  } else if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_102) {
    ConfusionTransposeNd2Nd102(dstTensor, srcTensor, reinterpret_cast<ConfusionTransposeNLast3DTiling &>(tiling));
  } else if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_0213) {
    ConfusionTransposeNd2Nd0213(dstTensor, srcTensor, reinterpret_cast<ConfusionTransposeNLast4DTiling &>(tiling));
  } else if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_2103) {
    ConfusionTransposeNd2Nd2103(dstTensor, srcTensor, reinterpret_cast<ConfusionTransposeNLast4DTiling &>(tiling));
  } else if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_021) {
    ConfusionTransposeNd2Nd021(dstTensor, srcTensor, reinterpret_cast<ConfusionTranspose3DTiling &>(tiling));
  } else if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_210) {
    ConfusionTransposeNd2Nd210(dstTensor, srcTensor, reinterpret_cast<ConfusionTranspose3DTiling &>(tiling));
  } else if (transposeType == AutoFuseTransposeType::TRANSPOSE_ND2ND_0321) {
    ConfusionTransposeNd2Nd0321(dstTensor, srcTensor, reinterpret_cast<ConfusionTranspose4DTiling &>(tiling));
  }
}

template <typename T>
__aicore__ inline void ConfusionTranspose(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                          const LocalTensor<uint8_t> &sharedTmpBuffer,
                                          AutoFuseTransposeType transposeType, ConfusionTransposeTiling &tiling) {
  ConfusionTransposeImpl<T>(dstTensor, srcTensor, sharedTmpBuffer, transposeType, tiling);
}

template <typename T>
__aicore__ inline void ConfusionTranspose(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor,
                                          AutoFuseTransposeType transposeType, ConfusionTransposeTiling &tiling) {
  LocalTensor<uint8_t> tmpBuffer;
  bool res = PopStackBuffer<uint8_t, TPosition::LCM>(tmpBuffer);
  ASCENDC_ASSERT(res, { KERNEL_LOG(KERNEL_ERROR, "PopStackBuffer Error!"); });

  ConfusionTransposeImpl<T>(dstTensor, srcTensor, tmpBuffer, transposeType, tiling);
}

}  // namespace codegen

#endif  // __ASCENDC_API_TRANSPOSE_H__
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_BROADCAST_H
#define __ASCENDC_API_REGBASE_BROADCAST_H

#if defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)

// #include "broadcast_impl.h"
// #include "broadcast_gather_impl.h"
namespace AscendC{
template <typename T, int32_t constRank>
__aicore__ inline void BroadcastExtendCompute(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, const uint32_t* dstShape, const uint32_t* dstStride,
    const uint32_t* srcStride, int32_t dim, uint32_t srcSize, uint32_t dstSize, uint32_t loopNum)
{
    BroadcastInternal::DstShapeCheck(dstShape, dim);
    using BrcType = typename AscendC::BroadcastInternal::ExtractUnsignedTypeBySize<sizeof(T)>::T;
    __ubuf__ BrcType* dstUb = (__ubuf__ BrcType*)dst.GetPhyAddr();
    __ubuf__ BrcType* srcUb = (__ubuf__ BrcType*)src.GetPhyAddr();
    bool isReduceBranch = false;
    if (srcSize == dstSize) {
        const uint32_t alignSize = ONE_BLK_SIZE / sizeof(T);
        DataCopy(dst, src, AlignUp(dstSize, alignSize));
    } else if (srcSize == 1) {
        BroadcastInternal::BrcDuplicate<BrcType>(dstUb, srcUb, dstSize);
    } else {
        if (srcStride[dim - 1] == 0) {
            if constexpr (constRank == 2) {
                BroadcastInternal::BrcLastWrapperForTwoDimExtend<BrcType, constRank>(dstUb, srcUb, dstShape);
            } else if constexpr (constRank == 3) {
                BroadcastInternal::BrcLastWrapperForThreeDimExtend<BrcType, constRank>(dstUb, srcUb, dstShape, srcStride);
            } else if constexpr (constRank == 4) {
                BroadcastInternal::BrcLastWrapperForFourDimExtend<BrcType, constRank>(dstUb, srcUb, dstShape, srcStride);
            } else {
                if (dim == 2) {
                    isReduceBranch = BroadcastInternal::BrcLastWrapperForTwoDimExtend<BrcType>(dstUb, srcUb, dstShape);
                } else if (dim == 3) {
                    isReduceBranch =
                        BroadcastInternal::BrcLastWrapperForThreeDimExtend<BrcType>(dstUb, srcUb, dstShape, srcStride);
                } else if (dim == 4) {
                    isReduceBranch =
                        BroadcastInternal::BrcLastWrapperForFourDimExtend<BrcType>(dstUb, srcUb, dstShape, srcStride);
                } else if (dim > 4) {
                    isReduceBranch = true;
                }
            }
        } else {
            if constexpr (constRank == 2) {
                if constexpr (sizeof(T) == sizeof(uint64_t)) {
                    if (dim != constRank) {
                        BroadcastInternal::BrcNlastWrapperForThreeDimExtend<BrcType, constRank>(
                            dstUb, srcUb, dstShape, srcStride);
                    } else {
                        BroadcastInternal::BrcNlastWrapperForTwoDimExtend<BrcType, constRank>(dstUb, srcUb, dstShape);
                    }
                } else {
                    BroadcastInternal::BrcNlastWrapperForTwoDimExtend<BrcType, constRank>(dstUb, srcUb, dstShape);
                }
            } else if constexpr (constRank == 3) {
                if constexpr (sizeof(T) == sizeof(uint64_t)) {
                    if (dim != constRank) {
                        BroadcastInternal::BrcNlastWrapperForFourDimExtend<BrcType, constRank>(
                            dstUb, srcUb, dstShape, srcStride);
                    } else {
                        BroadcastInternal::BrcNlastWrapperForThreeDimExtend<BrcType, constRank>(
                            dstUb, srcUb, dstShape, srcStride);
                    }
                } else {
                    BroadcastInternal::BrcNlastWrapperForThreeDimExtend<BrcType, constRank>(
                        dstUb, srcUb, dstShape, srcStride);
                }
            } else if constexpr (constRank == 4) {
                if constexpr (sizeof(T) == sizeof(uint64_t)) {
                    if (dim != constRank) {
                        BroadcastInternal::BrcNlastWrapperForMoreDimExtend<BrcType>(
                            dstUb, srcUb, dstShape, dstStride, srcStride);
                    } else {
                        BroadcastInternal::BrcNlastWrapperForFourDimExtend<BrcType, constRank>(
                            dstUb, srcUb, dstShape, srcStride);
                    }
                } else {
                    BroadcastInternal::BrcNlastWrapperForFourDimExtend<BrcType, constRank>(dstUb, srcUb, dstShape, srcStride);
                }
            } else {
                if (dim == 2) {
                    isReduceBranch = BroadcastInternal::BrcNlastWrapperForTwoDimExtend<BrcType>(dstUb, srcUb, dstShape);
                } else if (dim == 3) {
                    isReduceBranch =
                        BroadcastInternal::BrcNlastWrapperForThreeDimExtend<BrcType>(dstUb, srcUb, dstShape, srcStride);
                } else if (dim == 4) {
                    isReduceBranch =
                        BroadcastInternal::BrcNlastWrapperForFourDimExtend<BrcType>(dstUb, srcUb, dstShape, srcStride);
                } else if (dim > 4) {
                    isReduceBranch = true;
                }
            }
        }
        if (isReduceBranch) {
            loopNum = loopNum == 0 ? 1 : loopNum;
            __ubuf__ BrcType* dstUbTmp = dstUb;
            __ubuf__ BrcType* srcUbTmp = srcUb;
            for (uint16_t h = 0; h < loopNum; ++h) {
                dstUb = dstUbTmp + h * dstStride[0] * dstShape[0];
                srcUb = srcUbTmp + h * srcStride[9];
                if (srcStride[dim - 1] == 0) {
                    BroadcastInternal::BrcLastWrapperForMoreDimDynamicShapeExtend<BrcType, constRank>(
                        dstUb, srcUb, dim, dstShape, dstStride, srcStride);
                } else {
                    BroadcastInternal::BrcNlastWrapperForMoreDimDynamicShapeExtend<BrcType, constRank>(
                        dstUb, srcUb, dim, dstShape, dstStride, srcStride);
                }
            }
        }
    }
}

template <
    typename T, int constRank = -1, uint32_t* constDstShape = nullptr, uint32_t* constSrcShape = nullptr,
    bool constSrcInnerPad = false>
__aicore__ inline void BroadcastExtendImpl(
    const LocalTensor<T>& dst, const LocalTensor<T>& src, const uint32_t* dstShape, const uint32_t* srcShape,
    BroadcastTiling* tiling)
{
    CheckTensorPos<T>(dst, Hardware::UB, "dstTensor", "VECIN / VECCALC / VECOUT", "Broadcast");
    CheckTensorPos<T>(src, Hardware::UB, "srcTensor", "VECIN / VECCALC / VECOUT", "Broadcast");
    static_assert(
        (constRank == -1) || (constRank <= 9 && constRank > 0),
        "constRank only supports -1 and the range between 1 and 9");
    static_assert(SupportBytes<T, 1, 2, 4, 8>(), "Broadcast only supports type b8/b16/b32/b64 on current device");
    ASCENDC_ASSERT((tiling != nullptr), "BroadcastTiling could not be empty!");
    if constexpr (constRank != -1) {
        ASCENDC_ASSERT((tiling->oriRank == constRank), {
            KERNEL_LOG(KERNEL_ERROR, "Tilling original rank and constRank should be equal!");
        });
    }
    BroadcastInternal::ShapeCheck(tiling->oriDstShape, dstShape, tiling->oriRank);
    BroadcastInternal::ShapeCheck(tiling->oriSrcShape, srcShape, tiling->oriRank);

    uint32_t srcSize = tiling->srcSize;
    uint32_t dstSize = tiling->dstSize;
    uint32_t loopNum = tiling->loopNum;
    uint32_t* dstStride = tiling->dstStride;
    uint32_t* srcStride = tiling->srcStride;
    uint32_t* newDstShape = tiling->dstShape;
    int32_t dim = tiling->rank;

    BroadcastExtendCompute<T, constRank>(dst, src, newDstShape, dstStride, srcStride, dim, srcSize, dstSize, loopNum);
}



template <typename T, int constRank = -1>
inline __aicore__ void BroadcastExtend(const LocalTensor<T> &dst, const LocalTensor<T> &src, const uint32_t *dst_shape,
                                       const uint32_t *src_shape) {
  AscendC::BroadcastTiling runningTiling;
  AscendC::GetBroadcastTilingInfo<T>(constRank, dst_shape, src_shape, false, runningTiling);
  BroadcastExtendImpl<T>(dst, src, dst_shape, src_shape, &runningTiling);
}
} // namespace AscendC
#endif

#endif  // __ASCENDC_API_REGBASE_BROADCAST_H

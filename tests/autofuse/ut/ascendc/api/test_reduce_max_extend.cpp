/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
#include <cmath>
#include <cstdlib>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace AscendC;

#include "test_api_utils.h"
#include "utils.h"
#include "reduce_max.h"

namespace AscendC {

template <typename T, bool isReuse, bool isAr>
class KernelReduceMaxExtend {
public:
__aicore__ inline KernelReduceMaxExtend() {}

__aicore__ inline void Init(GM_ADDR srcGm, GM_ADDR dstGm, uint32_t firstAxis, uint32_t lastAxis)
{
    first = firstAxis;
    last = lastAxis;
    constexpr uint32_t elePerBlk = ONE_BLK_SIZE / sizeof(T);  // 8 for int32_t
    padLast = (last + elePerBlk - 1) / elePerBlk * elePerBlk;
    // Minimum buffer size for BrcbReduceToSingle (72 elements = 288 bytes)
    constexpr uint32_t BRCB_MIN_SIZE = 72;

    if constexpr (isAr) {
        // AR pattern: reduce along last axis
        // tmpBuffer: rowResults (first * elePerBlk) + workBuffer (BRCB_MIN_SIZE + elePerBlk)
        uint32_t workBufferSize = first * elePerBlk + BRCB_MIN_SIZE + elePerBlk;
        tmpBufferSize = workBufferSize * sizeof(T);
        srcSize = padLast * first;
        dstSize = first * elePerBlk;  // each row result needs 8 elements (32B aligned)
    } else {
        // RA pattern: reduce along first axis
        // tmpBuffer needs to hold first * padLast elements + BRCB_MIN_SIZE
        uint32_t workBufferSize = first * padLast + BRCB_MIN_SIZE;
        tmpBufferSize = workBufferSize * sizeof(T);
        srcSize = padLast * first;
        dstSize = padLast;  // output is padded last axis
    }

    srcGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(srcGm), srcSize * sizeof(T));
    dstGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(dstGm), dstSize * sizeof(T));

    pipe.InitBuffer(inQueue, 1, srcSize * sizeof(T));
    pipe.InitBuffer(outQueue, 1, dstSize * sizeof(T));
    pipe.InitBuffer(tbuf, tmpBufferSize);
}

__aicore__ inline void Process()
{
    CopyIn();
    Compute();
    CopyOut();
}

private:
__aicore__ inline void CopyIn()
{
    LocalTensor<T> srcLocal = inQueue.AllocTensor<T>();
    constexpr uint32_t elePerBlk = ONE_BLK_SIZE / sizeof(T);

    // Use DataCopyPad to copy only valid data and pad with INT32_MIN
    // blockCount = first (number of rows)
    // blockLen = last * sizeof(T) (valid data per row in bytes)
    DataCopyExtParams extParam = {static_cast<uint16_t>(first), static_cast<uint32_t>(last * sizeof(T)), 0, 0, 0};
    // rightPadding = (padLast - last) elements, padded with INT32_MIN
    DataCopyPadExtParams<T> padParam = {true, 0, static_cast<uint8_t>(padLast - last), static_cast<T>(INT32_MIN)};
    DataCopyPad(srcLocal, srcGlobal, extParam, padParam);
    inQueue.EnQue(srcLocal);
}

__aicore__ inline void Compute()
{
    LocalTensor<T> dstLocal = outQueue.AllocTensor<T>();
    LocalTensor<T> srcLocal = inQueue.DeQue<T>();
    uint32_t shape[] = { first, last };

    LocalTensor<uint8_t> tmp = tbuf.Get<uint8_t>();
    if constexpr (isAr) {
        ReduceMaxExtend<T, AscendC::Pattern::Reduce::AR, isReuse>(dstLocal, srcLocal, tmp, shape, true);
    } else {
        ReduceMaxExtend<T, AscendC::Pattern::Reduce::RA, isReuse>(dstLocal, srcLocal, tmp, shape, true);
    }
    outQueue.EnQue<T>(dstLocal);
    inQueue.FreeTensor(srcLocal);
}

__aicore__ inline void CopyOut()
{
    LocalTensor<T> dstLocal = outQueue.DeQue<T>();
    constexpr uint32_t elePerBlk = ONE_BLK_SIZE / sizeof(T);

    if constexpr (isAr) {
        // AR: output first elements (one max per row, stored at offset 0, elePerBlk, 2*elePerBlk, ...)
        // Copy all padded results
        DataCopy(dstGlobal, dstLocal, first * elePerBlk);
    } else {
        // RA: output padLast elements (padded last axis)
        DataCopy(dstGlobal, dstLocal, padLast);
    }
    outQueue.FreeTensor(dstLocal);
}

private:
    GlobalTensor<T> srcGlobal;
    GlobalTensor<T> dstGlobal;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueue;
    TQue<TPosition::VECOUT, 1> outQueue;
    TBuf<> tbuf;
    uint32_t tmpBufferSize = 0;
    uint32_t srcSize = 0;
    uint32_t dstSize = 0;
    uint32_t padLast = 0;
    uint32_t first = 0;
    uint32_t last = 0;
};

} // namespace AscendC

template <typename T, bool isReuse>
__global__ __aicore__ void MainReduceMaxExtend(__gm__ uint8_t* dstGm, __gm__ uint8_t* srcGm,
                                               uint32_t first, uint32_t last, bool isAr)
{
    if (isAr) {
        AscendC::KernelReduceMaxExtend<T, isReuse, true> op;
        op.Init(srcGm, dstGm, first, last);
        op.Process();
    } else {
        AscendC::KernelReduceMaxExtend<T, isReuse, false> op;
        op.Init(srcGm, dstGm, first, last);
        op.Process();
    }
}

struct ReduceMaxExtendTestParams {
    int32_t typeSize;
    int32_t first;
    int32_t last;
    bool isAr;
    bool isReuse;
    void (*cal_func)(uint8_t*, uint8_t*, uint32_t, uint32_t, bool);
};

class ReduceMaxExtendTestsuite : public testing::Test, public testing::WithParamInterface<ReduceMaxExtendTestParams> {
protected:
    void SetUp()
    {
        AscendC::SetGCoreType(2);  // AIV core
    }

    void TearDown()
    {
        AscendC::SetGCoreType(0);
    }
};

INSTANTIATE_TEST_CASE_P(TEST_OPERATION_REDUCE_MAX_EXTEND, ReduceMaxExtendTestsuite,
    ::testing::Values(
        // isReuse=false, AR pattern
        ReduceMaxExtendTestParams { 4, 8, 32, true, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 8, 16, true, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 4, 8, true, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 7, 1, true, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 1, 8, true, false, MainReduceMaxExtend<int32_t, false> },
        // isReuse=false, RA pattern
        ReduceMaxExtendTestParams { 4, 8, 32, false, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 8, 16, false, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 4, 64, false, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 16, 7, false, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 1, 16, false, false, MainReduceMaxExtend<int32_t, false> },
        ReduceMaxExtendTestParams { 4, 16, 1, false, false, MainReduceMaxExtend<int32_t, false> }
    ));

TEST_P(ReduceMaxExtendTestsuite, ReduceMaxExtendOpTestCase)
{
    auto param = GetParam();
    auto first = param.first;
    auto last = param.last;
    constexpr uint32_t BLK_SIZE = 32;
    constexpr uint32_t ELE_PER_BLK = 8;  // int32_t: 32 bytes / 4 bytes = 8 elements

    auto padLast = (last * param.typeSize + BLK_SIZE - 1) / BLK_SIZE * BLK_SIZE;

    // Source memory: first * last elements (without padding, DataCopyPad will pad)
    std::vector<int32_t> srcHost(first * last);
    // Initialize with random values
    for (int32_t i = 0; i < first * last; i++) {
        srcHost[i] = static_cast<int32_t>((i % 200) - 50);  // Range: -50 to 149
    }

    // Compute expected results
    std::vector<int32_t> expected;
    if (param.isAr) {
        // AR: max along each row
        for (int32_t row = 0; row < first; row++) {
            int32_t maxVal = srcHost[row * last];
            for (int32_t col = 0; col < last; col++) {
                maxVal = std::max(maxVal, srcHost[row * last + col]);
            }
            expected.push_back(maxVal);
        }
    } else {
        // RA: max along each column
        for (int32_t col = 0; col < last; col++) {
            int32_t maxVal = srcHost[col];
            for (int32_t row = 0; row < first; row++) {
                maxVal = std::max(maxVal, srcHost[row * last + col]);
            }
            expected.push_back(maxVal);
        }
    }

    // Destination memory
    uint32_t dstLen = param.isAr ? first * ELE_PER_BLK : padLast / param.typeSize;
    std::vector<int32_t> dstHost(dstLen, 0);

    // Execute the kernel
    param.cal_func(reinterpret_cast<uint8_t*>(dstHost.data()),
                   reinterpret_cast<uint8_t*>(srcHost.data()),
                   first, last, param.isAr);

    // Verify results
    if (param.isAr) {
        // AR: results are at positions 0, ELE_PER_BLK, 2*ELE_PER_BLK, ...
        for (int32_t i = 0; i < first; i++) {
            EXPECT_EQ(dstHost[i * ELE_PER_BLK], expected[i])
                << "AR mismatch at row " << i << ": got " << dstHost[i * ELE_PER_BLK]
                << ", expected " << expected[i];
        }
    } else {
        // RA: results are contiguous at the beginning
        for (int32_t i = 0; i < last; i++) {
            EXPECT_EQ(dstHost[i], expected[i])
                << "RA mismatch at col " << i << ": got " << dstHost[i]
                << ", expected " << expected[i];
        }
    }
}

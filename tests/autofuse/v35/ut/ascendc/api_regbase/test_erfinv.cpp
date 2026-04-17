/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <random>
#include <algorithm>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_api_utils.h"
#include "api_regbase/erfinv.h"

using namespace AscendC;

namespace ge {

template <typename T>
struct TensorInputParam {
    T *dst{};
    T exp[] = {0, -2.326758, 0.47693628};
    T src[] = {0, 0.999, 0.5};
    int32_t size{0};
};

class TestApiErfinv :public testing::Test {
protected:
    template <typename T>
    static void InvokeTensorKernel(TensorInputParam<T> &param) {
        TPipe tpipe;
        TBuf<TPosition::VECCALC> srcBuf, dstBuf;
        tpipe.InitBuffer(srcBuf, sizeof(T) * param.size);
        tpipe.InitBuffer(dstBuf, sizeof(T) * param.size);

        LocalTensor<T> l_src = srcBuf.Get<T>();
        LocalTensor<T> l_dst = dstBuf.Get<T>();

        GmToUb(l_src, param.src, param.size);
        AscendC::Erfinv<T>(l_dst, l_src, param.size);
        param.dst = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        UbToGm(param.dst, l_dst, param.size);
    }

    template <typename T>
    static void CreateTensorInput(TensorInputParam<T> &param) {
        // 构造测试输入和预期结果
        param.dst = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
        param.src = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

        std::mt19937 eng(1);

        auto distr = []() {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
                return std::uniform_real_distribution<float>(-1.0f, 1.0f);
            }
        }();

        for (int i = 0; i < param.size; i++) {
            T input = static_cast<T>(distr(eng));
            param.src[i] = input;
            param.exp[i] = 0;
        }
    }

    template <typename T>
    static uint32_t Valid(T *dst, T *exp, size_t comp_size) {
        uint32_t diff_count = 0;
        for (uint32_t i = 0; i < comp_size; i++) {
            std::cout << "Test_Erfinv result, dst[" << i << "] result : " << dst[i] << std::endl;
            if (std::abs(dst[i] - exp[i]) > 1e-4) {
                diff_count++;
            }
        }
        return diff_count;
    }

    template <typename T>
    static void MainTest(const int32_t size) {
        TensorInputParam<T> param{};
        param.size = size;
        // 构造输入数据CreateTensorInput(param);

        // 构造Api调用函数
        auto kernel = [&param] { InvokeTensorKernel(param); };

        // 调用kernel
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(kernel, 1);

        // 验证结果
        uint32_t diff_count = Valid<T>(param.dst, param.exp, param.size);
        EXPECT_EQ(diff_count, 0);
    }
};

TEST_F(TestApiErfinv, Erfinv_Float_Success) {
    MainTest<float>(3);
}

TEST_F(TestApiErfinv, Erfinv_Half_Success) {
    MainTest<half>(3);
}

}  // namespace ge
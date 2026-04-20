/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cmath>
#include <random>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_api_utils.h"
#include "api_regbase/Igammac.h"

using namespace AscendC;

namespace ge {

template <typename T>
struct IgammacInputParam {
  T *y{};
  T *a{};
  T *x{};
  T *exp{};
  uint32_t size{};
};

inline float ComputeIgammac(float a, float x) {
  constexpr int maxiter = 25;
  
  float fac = 1.0f;
  float sum = 0.0f;
  
  for (int n = 1; n < maxiter; ++n) {
    fac *= -x / n;
    float term = fac / (a + n);
    sum += term;
  }
  
  float logx = std::log(x);
  float lgamma_a = std::lgamma(a);
  float lgamma_a1 = std::log(a) + lgamma_a;
  
  float tmp = 1.0f - std::exp(a * logx - lgamma_a1);
  float tmp1 = std::exp(a * logx - lgamma_a) * sum;
  
  return tmp - tmp1;
}

class TestApiIgammacUT : public testing::Test {
 protected:
  template <typename T>
  static void InvokeTensorTensorKernel(IgammacInputParam<T> &param) {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> abuf, xbuf, ybuf, tmp;
    tpipe.InitBuffer(abuf, sizeof(T) * param.size);
    tpipe.InitBuffer(xbuf, sizeof(T) * param.size);
    tpipe.InitBuffer(ybuf, sizeof(T) * AlignUp(param.size, ONE_BLK_SIZE / sizeof(T)));
    tpipe.InitBuffer(tmp, TMP_UB_SIZE);

    LocalTensor<T> l_a = abuf.Get<T>();
    LocalTensor<T> l_x = xbuf.Get<T>();
    LocalTensor<T> l_y = ybuf.Get<T>();
    LocalTensor<uint8_t> l_tmp = tmp.Get<uint8_t>();

    GmToUb(l_a, param.a, param.size);
    GmToUb(l_x, param.x, param.size);
    IgammacExtend(l_y, l_a, l_x, l_tmp, param.size);
    UbToGm(param.y, l_y, param.size);
  }

  template <typename T>
  static void CreateTensorInput(IgammacInputParam<T> &param) {
    param.y = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.a = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.x = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

    std::mt19937 eng(1);

    for (uint32_t i = 0; i < param.size; i++) {
      std::uniform_real_distribution<float> a_distr(0.5f, 10.0f);
      std::uniform_real_distribution<float> x_distr(0.1f, 15.0f);
      param.a[i] = static_cast<T>(a_distr(eng));
      param.x[i] = static_cast<T>(x_distr(eng));
      param.exp[i] = static_cast<T>(ComputeIgammac(static_cast<float>(param.a[i]), static_cast<float>(param.x[i])));
    }
  }

  template <typename T>
  static uint32_t Valid(IgammacInputParam<T> &param) {
    uint32_t diff_count = 0;
    for (uint32_t i = 0; i < param.size; i++) {
      const float atol = 1e-2f;
      const float rtol = 5e-2f;
      float y_val = static_cast<float>(param.y[i]);
      float exp_val = static_cast<float>(param.exp[i]);
      float diff = std::fabs(y_val - exp_val);
      float threshold = atol + rtol * std::fabs(exp_val);
      if (diff > threshold) {
        diff_count++;
      }
    }
    return diff_count;
  }

  template <typename T>
  static void IgammacTensorTensorTest(uint32_t size) {
    IgammacInputParam<T> param{};
    param.size = size;
    CreateTensorInput(param);

    auto kernel = [&param] { InvokeTensorTensorKernel(param); };

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    uint32_t diff_count = Valid(param);
    EXPECT_EQ(diff_count, 0);
  }
};

TEST_F(TestApiIgammacUT, Igammac_TensorTensor_Test) {
  IgammacTensorTensorTest<float>(64);
  IgammacTensorTensorTest<float>(128);
  IgammacTensorTensorTest<float>(256);
}

}  // namespace ge
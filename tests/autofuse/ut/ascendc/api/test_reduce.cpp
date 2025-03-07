#include "gtest/gtest.h"

#include "tikicpulib.h"
#include "kernel_operator.h"
using namespace AscendC;

#include "utils.h"
#include "test_api_utils.h"
#include "reduce.h"

class TestApiReduceLast : public testing::Test, public testing::WithParamInterface<std::vector<int>> {
};

TEST_P(TestApiReduceLast, Test_reduce_min_ab_to_a1) {
  // 构造测试输入和预期结果
  int a = this->GetParam()[0];
  int b = this->GetParam()[1];
  int stride = this->GetParam()[2];
  auto *x = (half*)AscendC::GmAlloc(sizeof(half) * a * stride);
  auto *y = (half*)AscendC::GmAlloc(sizeof(half) * a * 1);
  half expect[a];

  for (int i = 0; i < a; i++) {
    expect[i] = (double)(i * b);
    for (int j = 0; j < stride; j++) {
      x[i * stride + j] = (double)(i * b + j);
    }
  }

  // 构造Api调用函数
  auto kernel = [](int32_t a, int32_t b, int32_t stride, half *x, half *y) {
    // 1. 分配内存
    TPipe tpipe;
    TBuf<TPosition::VECCALC> xbuf, ybuf, tmp;
    tpipe.InitBuffer(xbuf, sizeof(half) * a * stride);
    tpipe.InitBuffer(ybuf, sizeof(half) * a * 1);
    tpipe.InitBuffer(tmp, 8 * 1024);

    auto l_x = xbuf.Get<half>();
    auto l_y = ybuf.Get<half>();
    auto l_tmp = tmp.Get<uint8_t>();

    GmToUb(l_x, x, a * stride);
    GmToUb(l_y, y, a);

    ReduceLast<half, WholeReduceMinAdapt, Min>(l_y, l_x, a, b, stride, l_tmp);

    UbToGm(y, l_y, a);
  };

  // 调用kernel
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1, a, b, stride, x, y);

  // 验证结果
  int diff_count = 0;
  for (int i = 0; i < a; i++) {
      auto diff = (double)(y[i] - expect[i]);
      if (diff < -1e-5 || diff > 1e-5) {
        diff_count++;
      }
  }

  EXPECT_EQ(diff_count, 0);
}

TEST_P(TestApiReduceLast, Test_reduce_mean_ab_to_a1) {
  // 构造测试输入和预期结果
  int a = this->GetParam()[0];
  int b = this->GetParam()[1];
  int stride = this->GetParam()[2];
  auto *x = (float*)AscendC::GmAlloc(sizeof(float) * a * stride);
  auto *y = (float*)AscendC::GmAlloc(sizeof(float) * a * 1);
  float expect[a];

  for (int i = 0; i < a; i++) {
    expect[i] = 0;
    for (int j = 0; j < stride; j++) {
      x[i * stride + j] = (double)(i * b + j);
      if (j < b) {
        expect[i] += x[i * stride + j];
      }
    }
    expect[i] /= b;
  }

  // 构造Api调用函数
  auto kernel = [](int32_t a, int32_t b, int32_t stride, float *x, float *y) {
    // 1. 分配内存
    TPipe tpipe;
    TBuf<TPosition::VECCALC> xbuf, ybuf, tmp;
    tpipe.InitBuffer(xbuf, sizeof(float) * a * stride);
    tpipe.InitBuffer(ybuf, sizeof(float) * a * 1);
    tpipe.InitBuffer(tmp, 8 * 1024);

    auto l_x = xbuf.Get<float>();
    auto l_y = ybuf.Get<float>();
    auto l_tmp = tmp.Get<uint8_t>();

    GmToUb(l_x, x, a * stride);
    GmToUb(l_y, y, a);

    ReduceLast<float, WholeReduceMeanAdapt, Add>(l_y, l_x, a, b, stride, l_tmp);

    UbToGm(y, l_y, a);
  };

  // 调用kernel
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1, a, b, stride, x, y);

  // 验证结果
  int diff_count = 0;
  for (int i = 0; i < a; i++) {
    auto diff = (double)(y[i] - expect[i]);
    if (diff < -1e-5 || diff > 1e-5) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, TestApiReduceLast,
    ::testing::Values(std::vector<int>{32, 32, 32},
                      std::vector<int>{300, 32, 32},
                      std::vector<int>{32, 128, 128},
                      std::vector<int>{1, 50, 64}));
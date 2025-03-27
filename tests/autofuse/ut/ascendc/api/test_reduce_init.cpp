#include "gtest/gtest.h"

#include "tikicpulib.h"
#include "kernel_operator.h"
using namespace AscendC;

#include "utils.h"
#include "test_api_utils.h"
#include "reduce_init.h"

class TestApiReduceInit : public testing::Test, public testing::WithParamInterface<std::vector<int>> {};

TEST_P(TestApiReduceInit, Test_ar_reduce_fold) {
  // 构造测试输入和预期结果
  int32_t dim_a = this->GetParam()[0];
  int32_t total_dim_r = this->GetParam()[1];
  int32_t tail_dim_r = this->GetParam()[2];
  auto *x0 = (float *)AscendC::GmAlloc(sizeof(float) * dim_a * total_dim_r);
  auto *x1 = (float *)AscendC::GmAlloc(sizeof(float) * dim_a * total_dim_r);
  auto *y = (float *)AscendC::GmAlloc(sizeof(float) * dim_a * total_dim_r);
  float expect[dim_a * total_dim_r];

  for (int i = 0; i < dim_a; i++) {
    for (int j = 0; j < total_dim_r; j++) {
      expect[i * total_dim_r + j] = (float)((i * total_dim_r + j) * 2);
      x0[i * total_dim_r + j] = (float)(i * total_dim_r + j);
      x1[i * total_dim_r + j] = (float)(i * total_dim_r + j);
    }
  }

  // 构造Api调用函数
  auto kernel = [](int32_t dim_a, int32_t total_dim_r, int32_t tail_dim_r, float *x0, float *x1, float *y) {
    // 1. 分配内存
    TPipe tpipe;
    TBuf<TPosition::VECCALC> x0buf, x1buf, ybuf;
    tpipe.InitBuffer(x0buf, sizeof(float) * dim_a * total_dim_r);
    tpipe.InitBuffer(x1buf, sizeof(float) * dim_a * total_dim_r);
    tpipe.InitBuffer(ybuf, sizeof(float) * dim_a * total_dim_r);

    auto x0_tensor = x0buf.Get<float>();
    auto x1_tensor = x1buf.Get<float>();
    auto y_tensor = ybuf.Get<float>();

    GmToUb(x0_tensor, x0, dim_a * total_dim_r);
    GmToUb(x1_tensor, x1, dim_a * total_dim_r);

    EntireTailFold<float, false, true, 2>(y_tensor, x0_tensor, x1_tensor, dim_a, total_dim_r, tail_dim_r);

    UbToGm(y, y_tensor, dim_a * total_dim_r);
  };

  // 调用kernel
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1, dim_a, total_dim_r, tail_dim_r, x0, x1, y);

  // 验证结果
  int diff_count = 0;
  for (int i = 0; i < dim_a; i++) {
    for (int j = 0; j < total_dim_r; j++) {
      auto diff = (double)(y[i * total_dim_r + j] - expect[i * total_dim_r + j]);
      if (diff < -1e-5 || diff > 1e-5) {
        diff_count++;
      }
    }
  }

  EXPECT_EQ(diff_count, 0);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, TestApiReduceInit,
                         ::testing::Values(std::vector<int>{32, 32, 32}, std::vector<int>{300, 32, 32}));
#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void schedule_multi_group_ws_reuse_output(GM_ADDR data0, GM_ADDR data1, GM_ADDR output0, GM_ADDR output1, GM_ADDR workspace, GM_ADDR gm_tiling_data);

class E2E_ScheduleMultiGroupWsReuseOutput_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>>  {
};


TEST_P(E2E_ScheduleMultiGroupWsReuseOutput_Code, CalculateCorrect) {
  std::vector<int> test_shape = GetParam();

  uint32_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1];

  AutofuseTilingData tiling_data;
  half *x1 = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *x2 = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *y = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *y2 = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *ws = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *expect = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *expect2 = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);

  // Prepare test and expect data
  for (int i = 0; i < test_size; i++) {
    x1[i] = -1;
    x2[i] = 1;
    expect[i] = 2;
    expect2[i] = 1;
  }

  // Launch
  tiling_data.block_dim = block_dim;
  tiling_data.schedule_result0_g0_tiling_data.block_dim = block_dim;
  tiling_data.schedule_result0_g0_tiling_data.s0 = test_shape[0];
  tiling_data.schedule_result0_g0_tiling_data.s1 = test_shape[1];
  tiling_data.schedule_result0_g1_tiling_data.block_dim = block_dim;
  tiling_data.schedule_result0_g1_tiling_data.s0 = test_shape[0];
  tiling_data.schedule_result0_g1_tiling_data.s1 = test_shape[1];
  tiling_data.tiling_key = 0;
  tiling_data.schedule_result0_g0_tiling_data.tiling_key = 0;
  tiling_data.schedule_result0_g1_tiling_data.tiling_key = 0;

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(schedule_multi_group_ws_reuse_output, tiling_data.block_dim, (uint8_t *)x1, (uint8_t *)x2, (uint8_t *)y, (uint8_t *)y2, (uint8_t *)ws, (uint8_t*)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    half diff = y[i] - expect[i];
    if (diff > (half)0.0001 || diff < (half)-0.0001) {
      diff_count++;
    }
  }

  for (int i = 0; i < test_size; i++) {
    half diff = y2[i] - expect2[i];
    if (diff > (half)0.0001 || diff < (half)-0.0001) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size * 2;

  AscendC::GmFree(x1);
  AscendC::GmFree(x2);
  AscendC::GmFree(y);
  AscendC::GmFree(y2);
  AscendC::GmFree(ws);
  AscendC::GmFree(expect);
  AscendC::GmFree(expect2);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_ScheduleMultiGroupWsReuseOutput_Code,
    ::testing::Values(std::vector<int>{16, 16},
                      std::vector<int>{32, 32},
                      std::vector<int>{8, 8}
                    ));
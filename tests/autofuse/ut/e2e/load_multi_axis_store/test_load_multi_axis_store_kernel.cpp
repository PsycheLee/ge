#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "load_multi_axis_store_tiling_data.h"
extern "C" __global__ __aicore__ void load_multi_axis_store(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, load_multi_axis_storeTilingData tiling);
extern "C" void GetTiling(load_multi_axis_storeTilingData& tiling_data);
extern "C" void load_multi_axis_store_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    load_multi_axis_store(x, y, workspace, *(load_multi_axis_storeTilingData*)tiling);
}

class E2E_LoadMultiAxisStore_Code : public testing::Test,
    public testing::WithParamInterface<std::vector<int>> {};

TEST_P(E2E_LoadMultiAxisStore_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint32_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1] * test_shape[2];

  load_multi_axis_storeTilingData tiling_data;
  float *x = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *y = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *expect = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);

  // Prepare test and expect data
  for (int i = 0; i < test_size; i++) {
    x[i] = rand() / (double)RAND_MAX;
    expect[i] = x[i];
  }

  // Launch
  tiling_data.block_dim = block_dim;
  tiling_data.s0 = test_shape[0];
  tiling_data.s1 = test_shape[1];
  tiling_data.s2 = test_shape[2];
  tiling_data.tiling_key = 0;
  GetTiling(tiling_data);
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_multi_axis_store_kernel, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    half diff = y[i] - expect[i];
    if (diff > (half)0.0001 || diff < (half)-0.0001) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_LoadMultiAxisStore_Code,
    ::testing::Values(
        std::vector<int>{48*4, 16, 32},
        std::vector<int>{48*4, 16, 64},
        std::vector<int>{48*4, 16, 128},
        std::vector<int>{48*4, 16, 256},
        std::vector<int>{48*4, 16, 512},
        std::vector<int>{48*4, 16, 976},

        std::vector<int>{48*4*8, 4, 16},
        std::vector<int>{48*4*16, 4, 16},
        std::vector<int>{48*4*32, 4, 16},
        std::vector<int>{48*4*64, 4, 16},
        std::vector<int>{48*4*128, 4, 16},

        std::vector<int>{48*4*2, 32, 16},
        std::vector<int>{48*4*2, 128, 16},
        std::vector<int>{48*4*2, 256, 16}
        ));

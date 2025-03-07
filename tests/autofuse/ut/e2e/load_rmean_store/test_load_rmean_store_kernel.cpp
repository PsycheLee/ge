#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "load_rmean_store_tiling_data.h"
extern "C" __global__ __aicore__ void load_rmean_store(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, load_rmean_storeTilingData tiling);
extern "C" void GetTiling(load_rmean_storeTilingData& tiling_data);
extern "C" void load_rmean_store_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    load_rmean_store(x, y, workspace, *(load_rmean_storeTilingData*)tiling);
}

class E2E_LoadRmeanStore_Code : public testing::Test,
    public testing::WithParamInterface<std::vector<int>> {};

TEST_P(E2E_LoadRmeanStore_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint32_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1];

  load_rmean_storeTilingData tiling_data;
  float *x = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *y = (float *)AscendC::GmAlloc(test_shape[0] * sizeof(float) + 32);
  float *expect = (float *)AscendC::GmAlloc(test_shape[0] * sizeof(float) + 32);

  // Prepare test and expect data
  for (int i = 0; i < test_shape[0]; i++) {
    expect[i] = 0;
    for (int j = 0; j < test_shape[1]; j++) {
      x[i * test_shape[1] + j] = (double)(i * test_shape[1] + j);
      expect[i] += x[i * test_shape[1] + j];
    }
    expect[i] /= test_shape[1];
  }

  // Launch
  tiling_data.block_dim = block_dim;
  tiling_data.s0 = test_shape[0];
  tiling_data.s1 = test_shape[1];
  tiling_data.tiling_key = 0;
  GetTiling(tiling_data);
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_rmean_store_kernel, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_shape[0]; i++) {
    double diff = (double)(y[i] - expect[i]);
    if (diff > (double)0.5 || diff < (double)-0.5) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_LoadRmeanStore_Code,
    ::testing::Values(
        std::vector<int>{48*4*8, 50},
        std::vector<int>{48*4*8, 64},
        std::vector<int>{48*4, 128},
        std::vector<int>{48*4, 256},
        std::vector<int>{48*4, 512},
        std::vector<int>{48*4, 976},

        std::vector<int>{48*4*8, 16},
        std::vector<int>{48*4*16, 16},
        std::vector<int>{48*4*32, 16},
        std::vector<int>{48*4*64, 16},
        std::vector<int>{48*4*128, 16},
        std::vector<int>{48*4*256, 16},
        std::vector<int>{48*4*488, 16},

        std::vector<int>{96*2, 32},
        std::vector<int>{96*2, 128},
        std::vector<int>{96*2, 256}
        ));

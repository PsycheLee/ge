#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "load_broadcast_axis_s1_store_tiling_data.h"

extern "C" __global__ __aicore__ void load_broadcast_axis_s1_store(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, load_broadcast_axis_s1_storeTilingData t);
extern "C" void GetTiling(load_broadcast_axis_s1_storeTilingData& tiling_data);
extern "C" void load_broadcast_axis_s1_store_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    load_broadcast_axis_s1_store(x, y, workspace, *reinterpret_cast<load_broadcast_axis_s1_storeTilingData*>(tiling));
}

class E2E_Load_Broadcast_Axis_S1_Store : public testing::Test,
                               public testing::WithParamInterface<std::vector<int>> {};

TEST_P(E2E_Load_Broadcast_Axis_S1_Store, BroadCast_Axis_s1_fp32) {
  uint32_t block_dim = 16;
  uint32_t s0 = GetParam()[0];
  uint32_t s1 = GetParam()[1];

  load_broadcast_axis_s1_storeTilingData tiling_data;
  float* x = (float*)AscendC::GmAlloc(s1 * sizeof(float));
  float* y = (float*)AscendC::GmAlloc(s0*s1 * sizeof(float));
  float* expect = (float*)AscendC::GmAlloc(s0*s1 * sizeof(float));

  // Prepare test and expect data
  for (int i = 0; i < s1; i++) {
    x[i] = i;
    for (int j = 0; j < s0; j++) {
      expect[j * s1 + i] = i;
    }
  }

  // Launch
  tiling_data.block_dim = block_dim;
  tiling_data.s0 = s0;
  tiling_data.s1 = s1;
  tiling_data.tiling_key = 0;
  GetTiling(tiling_data);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_broadcast_axis_s1_store_kernel, tiling_data.block_dim, (uint8_t*)x, (uint8_t*)y, nullptr, (uint8_t*)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < s0; i++) {
    for (int j = 0; j < s1; j++) {
      if (y[i * s1 + j] != expect[i * s1 + j]) {
        diff_count++;
      }
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << std::to_string(s0 * s1);

  AscendC::GmFree(x);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(M32_K_BlockAlign, E2E_Load_Broadcast_Axis_S1_Store,
   ::testing::Values(
       std::vector<int>{16*4*8, 16},
       std::vector<int>{16*4*16, 16},
       std::vector<int>{16*4*32, 16},
       std::vector<int>{16*4*8, 64},
       std::vector<int>{16*4*8, 16}
   ));
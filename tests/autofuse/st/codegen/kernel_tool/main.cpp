#include <cmath>
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void load_erf_store(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" void GetTiling(AutofuseTilingData& tiling_data);

int main() {
  std::vector<int> test_shape{4, 10, 16};
  std::vector<int> test_tiling{2, 6, 4};
  uint32_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1] * test_shape[2];

  AutofuseTilingData tiling_data;
  half *x = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *y = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);
  half *expect = (half *)AscendC::GmAlloc(test_size * sizeof(half) + 32);

  // Prepare test and expect data
  for (int i = 0; i < test_size; i++) {
    x[i] = -1;
    expect[i] = erf(-1);
  }

  // Launch
  tiling_data.block_dim = block_dim;
  tiling_data.schedule_result0_g0_tiling_data.block_dim = block_dim;
  tiling_data.schedule_result0_g0_tiling_data.s0 = test_shape[0];
  tiling_data.schedule_result0_g0_tiling_data.s1 = test_shape[1];
  tiling_data.schedule_result0_g0_tiling_data.s2 = test_shape[2];
  tiling_data.schedule_result1_g0_tiling_data.block_dim = block_dim;
  tiling_data.schedule_result1_g0_tiling_data.s0 = test_shape[0];
  tiling_data.schedule_result1_g0_tiling_data.s1 = test_shape[1];
  tiling_data.schedule_result1_g0_tiling_data.s2 = test_shape[2];
  if (test_tiling.size() == 0U) { // tiling data 来源于tiling函数GetTiling
    GetTiling(tiling_data);
  } else { // tiling信息来源于测试用例入参
    tiling_data.block_dim = test_tiling[0];
    tiling_data.schedule_result0_g0_tiling_data.block_dim = test_tiling[0];
    tiling_data.schedule_result0_g0_tiling_data.z0z1Tb_size = test_tiling[1];
    tiling_data.schedule_result0_g0_tiling_data.z1t_size = test_tiling[2];
    tiling_data.schedule_result1_g0_tiling_data.block_dim = test_tiling[0];
    tiling_data.schedule_result1_g0_tiling_data.z0z1Tb_size = test_tiling[1];
    tiling_data.schedule_result1_g0_tiling_data.z1t_size = test_tiling[2];
  }
  tiling_data.tiling_key = 0;
  tiling_data.schedule_result0_g0_tiling_data.tiling_key = 0;
  tiling_data.schedule_result1_g0_tiling_data.tiling_key = 0;

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_erf_store, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)y, nullptr, (uint8_t*)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    half diff = y[i] - expect[i];
    if (diff > (half)0.0001 || diff < (half)-0.0001) {
      diff_count++;
    }
  }

  AscendC::GmFree(x);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);

  if (diff_count == 0) {
    std::cout << "test kernel pass" << std::endl;
    return 0;
  } else {
    std::cout << "test kernel failed, test_size: " << test_size << ", diff_count: "
    << diff_count << std::endl;
    return -1;
  }
}

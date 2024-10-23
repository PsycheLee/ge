#include <iostream>
#include "tiling_data.h"
using namespace optiling;
int main() {
  NpuKernel0TilingData tilingData;
  tilingData.set_s0(1024);
  tilingData.set_s1(65536);
  tilingData.set_block_dim(48);
  tilingData.set_ub_size(180 * 1024);
  // tilingData.z = 0;
  const auto status = GetTiling(tilingData, -1);
  if ((status)) {
    std::cout << "tiling func execute success." << std::endl;
    return 0;
  }
  std::cout << "Case0 tiling func execute failed." << std::endl;
  return -1;
}

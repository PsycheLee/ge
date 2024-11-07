#include <iostream>
#include "op_log.h"
#include "tiling_data.h"
using namespace optiling;
int main() {
  NpuKernel0TilingData tilingData;
  tilingData.set_s0(2);
  tilingData.set_s1(2048);
  tilingData.set_s2(32);
  tilingData.set_block_dim(48);
  tilingData.set_ub_size(180 * 1024);
  // tilingData.z = 0;
  const auto status = GetTiling(tilingData, 0U);
  if ((status)) {
    std::cout << "z1t"<< " = " << tilingData.get_z1t_size() << std::endl;
    std::cout << "z0z1Tb"<< " = " << tilingData.get_z0z1Tb_size() << std::endl;
    std::cout << "block_dim"<< " = " << tilingData.get_block_dim() << std::endl;
    std::cout << "Case0 tiling func execute success." << std::endl;
    return 0;
  }
  std::cout << "Case0 tiling func execute failed." << std::endl;
  return -1;
}

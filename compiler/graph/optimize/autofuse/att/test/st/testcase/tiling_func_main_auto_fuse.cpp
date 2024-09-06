#include <iostream>
#include "tiling_data.h"
using namespace optiling;
int main() {
  LoadTilingData tilingData;
  tilingData.set_S0(64);
  tilingData.set_S1(2048);
  tilingData.set_S2(2048);
  tilingData.set_block_dim(20);
  tilingData.set_ub_size(180 * 1024);
  // tilingData.z = 0;
  const auto status = GetTiling(tilingData);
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

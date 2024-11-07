#include <iostream>
#include "op_log.h"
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
    std::cout << "z0t"<< " = " << tilingData.get_z0t_size() << std::endl;
    std::cout << "z1t"<< " = " << tilingData.get_z1t_size() << std::endl;
    std::cout << "z0Tz1Tb_size"<< " = " << tilingData.get_z0Tz1Tb_size() << std::endl;
    std::cout << "z1t"<< " = " << tilingData.get_z0z1Tb_size() << std::endl;
    std::cout << "z1t"<< " = " << tilingData.get_z0b_size() << std::endl;
    std::cout << "block_dim"<< " = " << tilingData.get_block_dim() << std::endl;
    std::cout << "tiling_key"<< " = " << tilingData.get_tiling_key() << std::endl;
    std::cout << "tiling func execute success." << std::endl;
    return 0;
  }
  std::cout << "Case0 tiling func execute failed." << std::endl;
  return -1;
}

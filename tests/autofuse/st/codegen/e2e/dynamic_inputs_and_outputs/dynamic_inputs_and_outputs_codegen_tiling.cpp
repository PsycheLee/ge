#include "ascendc_ir.h"

#include <sstream>
#include "e2e_common.h"

extern "C" bool CodegenTiling(const std::string &op_name, const ascir::FusedScheduledResult &fused_schedule_result,
                              std::map<std::string, std::string> &options,
                              std::map<std::string, std::string> &tiling_func) {
  std::stringstream ss;

  ss << OptilingStub(fused_schedule_result) << std::endl;
  ss << "extern \"C\" void GetTiling(AutofuseTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_block_dim(48);" << std::endl;
  for (size_t i = 0; i < 10; ++i) {
    auto tiling_data = "tiling_data.graph0_result0_g" + std::to_string(i) + "_tiling_data";
    ss << "  " << tiling_data << ".tiling_key = 0;" << std::endl;
    ss << "  " << tiling_data << ".set_block_dim(48);" << std::endl;
    ss << "  " << tiling_data << ".set_z0z1Tb_size(" << tiling_data << ".get_s0() * " << tiling_data << ".get_s1() / 4 / 48 + 1);" << std::endl;
    ss << "  " << tiling_data << ".set_z1t_size(4);" << std::endl;
  }
  ss << "}" << std::endl;
  tiling_func["TilingHead"] += ss.str();
  return true;
}

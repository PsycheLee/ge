#include "ascendc_ir.h"

#include <sstream>

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTiling(gather_abs_storeTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_block_dim(20);" << std::endl;
  ss << "  tiling_data.set_z1z2Tb_size(200);" << std::endl;
  ss << "  tiling_data.set_z1z2t_size(200);" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}
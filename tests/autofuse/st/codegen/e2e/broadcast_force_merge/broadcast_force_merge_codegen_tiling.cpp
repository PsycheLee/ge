#include "ascendc_ir.h"

#include <sstream>

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options, std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTiling(broadcast_force_mergeTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_z0z1Tb_size(1);" << std::endl;
  ss << "  tiling_data.set_z1t_size(2);" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}
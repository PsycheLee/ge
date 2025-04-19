#include "ascendc_ir.h"

#include <sstream>

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTiling(load_broadcast_axis_s1_storeTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_z0t_size(tiling_data.get_s0() / 16 / 4);" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}

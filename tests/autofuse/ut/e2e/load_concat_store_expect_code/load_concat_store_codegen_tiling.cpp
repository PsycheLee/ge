#include "ascend_ir.h"

#include <sstream>

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTiling(load_concat_storeTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_block_dim(1);" << std::endl;
  ss << "  tiling_data.set_z0Tb_size(1);" << std::endl;
  ss << "  tiling_data.set_z0t_size(31);" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}

extern "C" bool CodegenTiling_InterAxis(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void CodegenTiling_InterAxis(load_concat_store_intermediate_axisTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_block_dim(48);" << std::endl;
  ss << "  tiling_data.set_z0Tb_size(11);" << std::endl;
  ss << "  tiling_data.set_z0t_size(3);" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}

extern "C" bool CodegenTiling_3d_last_axis(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void CodegenTiling_3d_last_axis(load_concat_store_3d_last_axisTilingData& tiling_data) {" << std::endl;
  ss << "  tiling_data.set_block_dim(1);" << std::endl;
  ss << "  tiling_data.set_z0Tb_size(1);" << std::endl;
  ss << "  tiling_data.set_z0t_size(3);" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}


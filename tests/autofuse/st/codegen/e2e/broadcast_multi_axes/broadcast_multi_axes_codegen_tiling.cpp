#include "ascendc_ir.h"

#include <sstream>

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options, std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTiling(AutofuseTilingData& tiling_data) {" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}

extern "C" bool CodegenTilingBAB(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options, std::string &tiling_func) {
  std::stringstream ss;

  ss << "extern \"C\" void GetTilingBAB(AutofuseTilingData& tiling_data) {" << std::endl;
  ss << "}";

  tiling_func = ss.str();
  return true;
}
#include "ascendc_ir.h"

#include <sstream>

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  // stub no need tiling
  return true;
}

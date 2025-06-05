#include "ascendc_ir.h"

#include <sstream>
#include "e2e_common.h"

extern "C" bool CodegenTiling(const std::string &op_name, const std::vector<ge::AscGraph> &graphs,
                              std::map<std::string, std::string> &options,
                              std::string &tiling_func) {
  // stub no need tiling
  tiling_func = OptilingStub();
  return true;
}

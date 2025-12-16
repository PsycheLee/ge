#include "ffts_llt_utils.h"

namespace ffts {
std::string GetCodeDir() {
  static std::string gCachedCodeDir;
  if (gCachedCodeDir.empty()) {
    const char *code_path_ptr = std::getenv("AIR_CODE_DIR");
    if (code_path_ptr != nullptr) {
      gCachedCodeDir = std::string(code_path_ptr);
    }
  }
  return gCachedCodeDir;
}
}

#ifndef __CODEGEN_COMMON_H__
#define __CODEGEN_COMMON_H__

#include <string>

namespace codegen {
  std::string CamelToLowerSneak(const std::string& str);
  std::string SubStringReplace(std::string ori, const std::string from, const std::string to);
  std::string GenValueName(const std::string& t_name);
};

#endif

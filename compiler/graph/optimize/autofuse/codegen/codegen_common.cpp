#include "codegen_common.h"

#include <sstream>
#include <vector>

std::string codegen::CamelToLowerSneak(const std::string &str) {
  std::stringstream ss;
  bool is_first = true;

  for (auto c : str) {
    if (is_first) {
      is_first = false;
      if (isupper(c)) {
        // 大驼峰
        ss << char(tolower(c));
      } else {
        // 小驼峰
        ss << c;
      }
      continue;
    }
    if (isupper(c)) {
      if (!is_first) {
        ss << "_";
      }
      ss << char(tolower(c));
    } else {
      ss << c;
    }
  }

  return ss.str();
}

std::string codegen::SubStringReplace(std::string ori, const std::string from, const std::string to) {
  std::size_t pos = 0;
  std::string result;

  while ((pos = ori.find(from, pos)) != std::string::npos) {
    result.append(ori, 0, pos);
    result.append(to);
    ori.erase(0, pos + from.length());  // 删除已处理部分
    pos = 0;
  }
  result.append(ori); // 追加剩余字符

  return result;
}

std::string codegen::GenValueName(const std::string& t_name) {
  static const std::vector<std::string> invalid_str = {"/", ".", "+", "-", "*", "%"};
  std::string tensor_val_name = t_name;
  for (auto str : invalid_str) {
    tensor_val_name = codegen::SubStringReplace(tensor_val_name, str, "_");
  }
  if (std::isdigit(tensor_val_name[0])) {
    tensor_val_name = "t_" + tensor_val_name;
  }
  return tensor_val_name;
}

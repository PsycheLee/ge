/*
 * Copyright (c) 2025 Huawei Technologies Co. All rights reserved.
 *
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 /*
 * Copyright (c) 2025 Huawei Technologies Co. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "common_utils.h"

#include <sstream>
#include <vector>
#include <regex>
#include <climits>

namespace ascgen_utils {
std::string CamelToLowerSneak(const std::string &str) {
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

std::string SubStringReplace(std::string& ori, const std::string& from, const std::string& to) {
  std::size_t pos = 0U;
  std::string result;

  while ((pos = ori.find(from, pos)) != std::string::npos) {
    result.append(ori, 0, pos);
    result.append(to);
    ori.erase(0, pos + from.length());  // 删除已处理部分
    pos = 0U;
  }
  result.append(ori); // 追加剩余字符

  return result;
}

std::string GenValidName(const std::string& t_name) {
  static const std::vector<std::string> kInvalidStr = {"/", ".", "+", "-", "*", "%"};
  std::string tensor_val_name = t_name;
  for (auto str : kInvalidStr) {
    tensor_val_name = SubStringReplace(tensor_val_name, str, "_");
  }
  if (std::isdigit(tensor_val_name[0]) != 0) {
    tensor_val_name = "t_" + tensor_val_name;
  }
  return tensor_val_name;
}

bool GetRealPath(const std::string& file_path, std::string& real_file_path)
{
  char buf[PATH_MAX] = " ";
  if (realpath(file_path.c_str(), buf) == nullptr) {
    return false;
  }
  real_file_path = buf;
  return true;
}
}

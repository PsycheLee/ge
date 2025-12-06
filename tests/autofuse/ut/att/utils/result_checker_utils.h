/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/

#ifndef ATT_RESULT_CHECKER_UTILS_H
#define ATT_RESULT_CHECKER_UTILS_H
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
namespace att {
class ResultCheckerUtils {
 public:
  static std::string DefineCheckerFunction() {
    return R"(
#include <sstream>
#include <iostream>
#include <stdio.h>

#define MY_ASSERT_EQ(x, y)                                                                                    \
 do {                                                                                                        \
   const auto &xv = (x);                                                                                     \
   const auto &yv = (y);                                                                                     \
   if (xv != yv) {                                                                                           \
     std::stringstream ss;                                                                                   \
     ss << "Assert (" << #x << " == " << #y << ") failed, expect " << yv << " actual " << xv;                \
     printf("%s\n", ss.str().c_str());                                                             \
     std::exit(1);                                                                                           \
   }                                                                                                         \
 } while (false))";
  }
  static bool IsFileContainsString(const std::string &filename, const std::string &search_sub_string) {
    std::ifstream file(filename);
    if (!file.is_open()) {
      std::cerr << "无法打开文件: " << filename << std::endl;
      return false;
    }
    std::string line;
    while (std::getline(file, line)) {
      if (line.find(search_sub_string) != std::string::npos) {
        file.close();
        return true;
      }
    }
    file.close();
    return false;
  }
};
}  // namespace att
#endif  // ATT_RESULT_CHECKER_UTILS_H
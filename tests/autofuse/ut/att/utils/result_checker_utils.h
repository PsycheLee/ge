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
  static std::string DefineCheckerFunction();
  static bool IsFileContainsString(const std::string &filename, const std::string &search_sub_string);
  static bool ReplaceLogMacros(const std::string& filename = "autofuse_tiling_func_common.h");
  static std::string GetDependAscendIncPath();
};
}  // namespace att
#endif  // ATT_RESULT_CHECKER_UTILS_H
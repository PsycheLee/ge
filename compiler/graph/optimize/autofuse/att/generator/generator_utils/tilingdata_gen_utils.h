/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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

#ifndef ATT_TILINGDATA_GEN_UTILS_H_
#define ATT_TILINGDATA_GEN_UTILS_H_
#include <string>
#include <set>
#include <vector>
#include <map>
#include "code_printer.h"

namespace att {
class TilingDataGenUtils {
 public:
  static void WriteTilingDataElement(CodePrinter &printer,
    std::set<std::string> &tiling_data_vars, const std::vector<std::string> &var_names);
  static void WriteTilingDataElement(CodePrinter &printer,
    std::set<std::string> &tiling_data_vars, const std::set<std::string> &var_names);
  static void AddElementDefinition(CodePrinter &printer,
    const std::string &type_name, const std::string &var_name);
  static void AddStructElementDefinition(CodePrinter &printer, const std::string &type_name,
    const std::string &var_name);
#ifdef API_TILING_GEN
  static std::string WriteTilingDataElement(std::set<std::string> &tiling_data_vars,
    const std::map<std::string, std::pair<std::string, std::string>> &var_names);
#endif
  static std::string StructElementDefine(const std::string &type_name, const std::string &details);
};
}
#endif  // ATT_TILINGDATA_GEN_UTILS_H_
/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 * 
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 * http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */
#include "base_types_printer.h"

namespace att {
void to_json(nlohmann::json &j, const Expr &arg) {
  auto expr = arg == nullptr ? "" : arg->Str();
  j = nlohmann::json{
    {expr},
  };
}

const std::string AddAnotationBlock(std::string strs, std::string indent) {
  std::string str = indent + "/*\n" + strs + indent + "*/\n";
  return str;
}
const std::string AddAnotationLine(std::string strs, std::string indent) {
  std::string str = indent + "// " + strs;
  return str;
}
}  // namespace att
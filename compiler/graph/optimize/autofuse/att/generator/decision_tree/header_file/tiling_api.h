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
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ATT_TILING_API_H_
#define ATT_TILING_API_H_
#include <sstream>
#include <string>

namespace att {
inline std::string GetTilingApi() {
  std::string strs = "";
  strs +=  "#ifndef ATT_TILING_API_STUB_H_\n";
  strs +=  "#define ATT_TILING_API_STUB_H_\n";
  strs +=  "#include \"register/tilingdata_base.h\"\n";
  strs +=  "#include \"tiling_context.h\"\n";
  strs +=  "#include \"platform_ascendc.h\"\n";
  strs +=  "namespace  optiling {\n";
  strs +=  "BEGIN_TILING_DATA_DEF(TCubeTiling)\n";
  strs +=  "END_TILING_DATA_DEF;\n";
  strs +=  "\n";
  strs +=  "BEGIN_TILING_DATA_DEF(SoftMaxTiling)\n";
  strs +=  "END_TILING_DATA_DEF;\n";
  strs +=  "}  // namespace optiling\n";
  strs +=  "#endif\n";
  return strs;
}
static const std::string TILING_API = GetTilingApi();
}  // namespace att
#endif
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
static std::string GetTilingApi() {
  std::stringstream ss;
  ss << "#ifndef ATT_TILING_API_STUB_H_\n";
  ss << "#define ATT_TILING_API_STUB_H_\n";
  ss << "#include \"register/tilingdata_base.h\"\n";
  ss << "#include \"tiling_context.h\"\n";
  ss << "#include \"platform_ascendc.h\"\n";
  ss << "namespace  optiling {\n";
  ss << "BEGIN_TILING_DATA_DEF(TCubeTiling)\n";
  ss << "END_TILING_DATA_DEF;\n";
  ss << "\n";
  ss << "BEGIN_TILING_DATA_DEF(SoftMaxTiling)\n";
  ss << "END_TILING_DATA_DEF;\n";
  ss << "}  // namespace optiling\n";
  ss << "#endif\n";
  return ss.str();
}
static const std::string TILING_API = GetTilingApi();
}  // namespace att
#endif
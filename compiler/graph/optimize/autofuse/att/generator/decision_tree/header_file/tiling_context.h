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
#ifndef ATT_TILING_CONTEXT_H_
#define ATT_TILING_CONTEXT_H_
#include <sstream>
#include <string>

namespace att {
inline std::string GengraphStatus() {
  std::string strs = "";
  strs += "namespace ge {\n";
  strs += "enum class graphStatus {\n";
  strs += "  SUCCESS = 0,\n";
  strs += "  FAILED = 1\n";
  strs += "};\n";
  strs += "}\n";
  strs += "\n";
  return strs;
}

inline std::string GenPlatFormInfos() {
  std::string strs = "";
  strs += "namespace fe {\n";
  strs += "class PlatFormInfos {};\n";
  strs += "}  // namespace fe\n";
  strs += "\n";
  return strs;
}

inline std::string GenTilingContext() {
  std::string strs = "";
  strs += "// tiling kernel的context\n";
  strs += "class TilingContext {\n";
  strs += " public:\n";
  strs += "  ge::graphStatus SetTilingKey(const uint64_t tiling_key) {\n";
  strs += "    tiling_key_ = tiling_key;\n";
  strs += "    return ge::graphStatus::SUCCESS;\n";
  strs += "  }\n";
  strs += "  /**\n";
  strs += "   * 获取tiling key\n";
  strs += "   * @return tiling key，获取失败时\n";
  strs += "   */\n";
  strs += "  uint64_t GetTilingKey() const {\n";
  strs += "    return tiling_key_;\n";
  strs += "  }\n";
  strs += "  /**\n";
  strs += "   * 设置block dim\n";
  strs += "   * @param block_dim block dim\n";
  strs += "   * @return 成功时返回ge::GRAPH_SUCCESS\n";
  strs += "   */\n";
  strs += "  ge::graphStatus SetBlockDim(const uint32_t block_dim) {\n";
  strs += "    block_dim_ = block_dim;\n";
  strs += "    return ge::graphStatus::SUCCESS;\n";
  strs += "  }\n";
  strs += "  /**\n";
  strs += "   * 获取block dim\n";
  strs += "   * @return block dim\n";
  strs += "   */\n";
  strs += "  uint32_t GetBlockDim() const {\n";
  strs += "    return block_dim_;\n";
  strs += "  }\n";
  strs += "  /**\n";
  strs += "   * 获取 fe::PlatFormInfos 指针\n";
  strs += "   * @return fe::PlatFormInfos 指针\n";
  strs += "   */\n";
  strs += "  fe::PlatFormInfos *GetPlatformInfo() const {\n";
  strs += "    fe::PlatFormInfos *platform_info = new fe::PlatFormInfos();\n";
  strs += "    return platform_info;\n";
  strs += "  }\n";
  strs += "private:\n";
  strs += "  uint32_t block_dim_{1u};\n";
  strs += "  uint64_t tiling_key_{0u};\n";
  strs += "};\n";
  strs += "\n";
  return strs;
}

inline std::string GetTilingContext() {
  std::string strs = "";
  strs += "#ifndef METADEF_CXX_INC_EXE_GRAPH_TILING_CONTEXT_H_\n";
  strs += "#define METADEF_CXX_INC_EXE_GRAPH_TILING_CONTEXT_H_\n";
  strs += "#include <cstdint>\n";
  strs += GengraphStatus();
  strs += GenPlatFormInfos();
  strs += "namespace gert {\n";
  strs += "}  // namespace gert\n";
  strs += "#endif  // METADEF_CXX_INC_EXE_GRAPH_TILING_CONTEXT_H_\n";
  return strs;
}
inline const std::string TILING_CONTEXT = GetTilingContext();
}  // namespace att
#endif
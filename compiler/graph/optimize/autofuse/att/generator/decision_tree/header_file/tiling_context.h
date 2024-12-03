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
static std::string GetTilingContext() {
  std::stringstream ss;
  ss << "/* Copyright (c) 2024 Huawei Technologies Co., Ltd.\n";
  ss << " * This file is a part of the CANN Open Software.\n";
  ss << " * Licensed under CANN Open Software License Agreement Version 1.0 (the \"License\").\n";
  ss << " * Please refer to the License for details. You may not use this file except in compliance with the "
        "License.\n";
  ss << " * THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR "
        "IMPLIED,\n";
  ss << " * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.\n";
  ss << " * See LICENSE in the root of the software repository for the full text of the License.\n";
  ss << " * "
        "=============================================================================================================="
        "=====*/\n";
  ss << "\n";
  ss << "#ifndef METADEF_CXX_INC_EXE_GRAPH_TILING_CONTEXT_H_\n";
  ss << "#define METADEF_CXX_INC_EXE_GRAPH_TILING_CONTEXT_H_\n";
  ss << "#include <cstdint>\n";
  ss << "namespace ge {\n";
  ss << "enum class graphStatus {\n";
  ss << "  SUCCESS = 0,\n";
  ss << "  FAILED = 1\n";
  ss << "};\n";
  ss << "}\n";
  ss << "\n";
  ss << "namespace fe {\n";
  ss << "class PlatFormInfos {};\n";
  ss << "}  // namespace fe\n";
  ss << "\n";
  ss << "namespace gert {\n";
  ss << "/**\n";
  ss << " * tiling kernel的context\n";
  ss << " */\n";
  ss << "class TilingContext {\n";
  ss << " public:\n";
  ss << "  ge::graphStatus SetTilingKey(const uint64_t tiling_key) {\n";
  ss << "    tiling_key_ = tiling_key;\n";
  ss << "    return ge::graphStatus::SUCCESS;\n";
  ss << "  }\n";
  ss << "  /**\n";
  ss << "   * 获取tiling key\n";
  ss << "   * @return tiling key，获取失败时\n";
  ss << "   */\n";
  ss << "  uint64_t GetTilingKey() const {\n";
  ss << "    return tiling_key_;\n";
  ss << "  }\n";
  ss << "  /**\n";
  ss << "   * 设置block dim\n";
  ss << "   * @param block_dim block dim\n";
  ss << "   * @return 成功时返回ge::GRAPH_SUCCESS\n";
  ss << "   */\n";
  ss << "  ge::graphStatus SetBlockDim(const uint32_t block_dim) {\n";
  ss << "    block_dim_ = block_dim;\n";
  ss << "    return ge::graphStatus::SUCCESS;\n";
  ss << "  }\n";
  ss << "  /**\n";
  ss << "   * 获取block dim\n";
  ss << "   * @return block dim\n";
  ss << "   */\n";
  ss << "  uint32_t GetBlockDim() const {\n";
  ss << "    return block_dim_;\n";
  ss << "  }\n";
  ss << "  /**\n";
  ss << "   * 获取 fe::PlatFormInfos 指针\n";
  ss << "   * @return fe::PlatFormInfos 指针\n";
  ss << "   */\n";
  ss << "  fe::PlatFormInfos *GetPlatformInfo() const {\n";
  ss << "    fe::PlatFormInfos *platform_info = new fe::PlatFormInfos();\n";
  ss << "    return platform_info;\n";
  ss << "  }\n";
  ss << "private:\n";
  ss << "  uint32_t block_dim_{1u};\n";
  ss << "  uint64_t tiling_key_{0u};\n";
  ss << "};\n";
  ss << "\n";
  ss << "}  // namespace gert\n";
  ss << "#endif  // METADEF_CXX_INC_EXE_GRAPH_TILING_CONTEXT_H_\n";
  return ss.str();
}
static const std::string TILING_CONTEXT = GetTilingContext();
}  // namespace att
#endif
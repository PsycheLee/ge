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
#ifndef ATT_L2_SOLVER_H_
#define ATT_L2_SOLVER_H_
#include <string>

namespace att {
static std::string GetL2Solver() {
  std::stringstream ss;
  ss << "#include <iostream>\n";
  ss << "#ifdef GTEST\n";
  ss << "#define private public\n";
  ss << "#define protected public\n";
  ss << "#endif\n";
  ss << "#ifdef DEBUG\n";
  ss << "#define L2_LOG(log)                                            "
               "                \\n";
  ss << "  do {                                                         "
               "                \\n";
  ss << "    std::cout << \"[L2 SOLVER ERROR]\" << log << std::endl;    "
               "                  \\n";
  ss << "  } while (0)\n";
  ss << "#else\n";
  ss << "#define L2_LOG(log)\n";
  ss << "#endif\n";
  ss << "\n";
  ss << "uint32_t CeilDivision(uint32_t a, uint32_t b) {\n";
  ss << "  if (b == 0) {\n";
  ss << "    return 0;\n";
  ss << "  }\n";
  ss << "  return uint32_t((a + b - 1) / b);\n";
  ss << "}\n";
  ss << "\n";
  ss << "struct L2Var {\n";
  ss << "  uint32_t max_value{0};\n";
  ss << "  uint32_t align{0};\n";
  ss << "  uint32_t base_val{0};\n";
  ss << "  uint32_t value{0};\n";
  ss << "};\n";
  ss << "\n";
  ss << "struct L2TileInput {\n";
  ss << "  L2Var *l2_vars{nullptr};\n";
  ss << "  uint32_t size{0};\n";
  ss << "  uint32_t core_num{0};\n";
  ss << "  uint32_t l2_size{0};\n";
  ss << "};\n";
  ss << "\n";
  ss << "class L2TileSolver {\n";
  ss << "public:\n";
  ss <<
      "  explicit L2TileSolver(L2TileInput input) : input_(input) {};\n";
  ss << "  L2TileSolver() {}\n";
  ss << "  ~L2TileSolver() {\n";
  ss << "    delete[] blocknum_per_tile_;\n";
  ss << "    delete[] size_per_tile_;\n";
  ss << "    delete[] tilenum_;\n";
  ss << "    delete[] total_blocknum_;\n";
  ss << "  }\n";
  ss << "  bool Run();\n";
  ss << "  uint32_t *GetL2Tile() { return size_per_tile_; }\n";
  ss << "\n";
  ss << "protected:\n";
  ss << "  virtual uint32_t GetL2Use() = 0;\n";
  ss << "  virtual bool IsClash(uint32_t idx) = 0;\n";
  ss << "  L2TileInput input_;\n";
  ss << "  uint32_t used_corenum_{1};\n";
  ss << "  uint32_t *blocknum_per_tile_{nullptr};\n";
  ss << "  uint32_t *size_per_tile_{nullptr};\n";
  ss << "  uint32_t *tilenum_{nullptr};\n";
  ss << "  uint32_t *total_blocknum_{nullptr};\n";
  ss << "\n";
  ss << "private:\n";
  ss << "  bool CheckInput();\n";
  ss << "  void InitInput();\n";
  ss << "  bool CheckSolvable();\n";
  ss << "};\n";
  ss << "\n";
  ss << "bool L2TileSolver::CheckInput() {\n";
  ss << "  if (input_.l2_vars == nullptr) {\n";
  ss << "    L2_LOG(\"Input l2var is null\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  if (input_.size == 0 || input_.core_num == 0 || "
               "input_.l2_size == 0) {\n";
  ss << "    L2_LOG(\"Exist input 0, please check size, core_num and "
               "l2_size\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto var = input_.l2_vars[i];\n";
  ss <<
      "    if (var.align == 0 || var.base_val == 0 || var.max_value == 0) {\n";
  ss <<
      "      L2_LOG(\"Input [\" + std::to_string(i) + \"] exists 0\");\n";
  ss << "      return false;\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "  return true;\n";
  ss << "}\n";
  ss << "\n";
  ss << "bool L2TileSolver::CheckSolvable() {\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l2_vars[i];\n";
  ss << "    var.value = var.align;\n";
  ss << "  }\n";
  ss << "  if (GetL2Use() > input_.l2_size) {\n";
  ss << "    L2_LOG(\"No solution, l2 size is too small\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  return true;\n";
  ss << "}\n";
  ss << "\n";
  ss << "void L2TileSolver::InitInput() {\n";
  ss << "  uint32_t init_value = 0;\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l2_vars[i];\n";
  ss << "    var.max_value = CeilDivision(var.max_value, var.align) * "
               "var.align;\n";
  ss << "    init_value = var.max_value > init_value ? var.max_value : "
               "init_value;\n";
  ss << "  }\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l2_vars[i];\n";
  ss << "    var.value = init_value;\n";
  ss << "  }\n";
  ss << "}\n";
  ss << "\n";
  ss << "bool L2TileSolver::Run() {\n";
  ss << "  if (!CheckInput()) {\n";
  ss << "    L2_LOG(\"Check input failed\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  if (!CheckSolvable()) {\n";
  ss << "    L2_LOG(\"Check Solvable failed\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  InitInput();\n";
  ss << "  uint32_t core_num = input_.core_num;\n";
  ss << "  uint32_t l2_size = input_.l2_size;\n";
  ss << "  blocknum_per_tile_ = new(std::nothrow) uint32_t[input_.size];\n";
  ss << "  size_per_tile_ = new(std::nothrow) uint32_t[input_.size];\n";
  ss << "  tilenum_ = new(std::nothrow) uint32_t[input_.size];\n";
  ss << "  total_blocknum_ = new(std::nothrow) uint32_t[input_.size];\n";
  ss << "\n";
  ss << "  while (GetL2Use() > l2_size) {\n";
  ss << "    for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "      auto &var = input_.l2_vars[i];\n";
  ss << "      var.value = var.align < var.value ? var.value - "
               "var.align : var.align;\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l2_vars[i];\n";
  ss <<
      "    blocknum_per_tile_[i] = CeilDivision(var.value, var.base_val);\n";
  ss <<
      "    size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;\n";
  ss <<
      "    tilenum_[i] = CeilDivision(var.max_value, size_per_tile_[i]);\n";
  ss <<
      "    total_blocknum_[i] = CeilDivision(var.max_value, var.base_val);\n";
  ss << "    used_corenum_ *= blocknum_per_tile_[i];\n";
  ss << "  }\n";
  ss << "\n";
  ss << "  used_corenum_ = std::min(used_corenum_, core_num);\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l2_vars[i];\n";
  ss << "    if (blocknum_per_tile_[i] == 1) {\n";
  ss << "      continue;\n";
  ss << "    }\n";
  ss << "    while (IsClash(i)) {\n";
  ss << "      blocknum_per_tile_[i] -= 1;\n";
  ss <<
      "      size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;\n";
  ss <<
      "      tilenum_[i] = CeilDivision(var.max_value, size_per_tile_[i]);\n";
  ss << "      uint32_t tmp_corenum = 1;\n";
  ss << "      for (uint32_t j = 0; j < input_.size; j++) {\n";
  ss << "        tmp_corenum *= blocknum_per_tile_[j];\n";
  ss << "      }\n";
  ss << "      used_corenum_ = std::min(core_num, tmp_corenum);\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l2_vars[i];\n";
  ss << "    if (var.max_value <= size_per_tile_[i]) {\n";
  ss << "      tilenum_[i] = 1;\n";
  ss << "      blocknum_per_tile_[i] = CeilDivision(var.max_value, "
               "var.base_val);\n";
  ss <<
      "      size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "  return true;\n";
  ss << "}\n";
  return ss.str();
}

static const std::string L2_SOLVER_CODE = GetL2Solver();
} // namespace att
#endif
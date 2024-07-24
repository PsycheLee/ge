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
  std::string l2_solver = "";
  l2_solver += "#include <iostream>\n";
  l2_solver += "#ifdef GTEST\n";
  l2_solver += "#define private public\n";
  l2_solver += "#define protected public\n";
  l2_solver += "#endif\n";
  l2_solver += "#ifdef DEBUG\n";
  l2_solver += "#define L2_LOG(log)                                            "
               "                \\n";
  l2_solver += "  do {                                                         "
               "                \\n";
  l2_solver += "    std::cout << \"[L2 SOLVER ERROR]\" << log << std::endl;    "
               "                  \\n";
  l2_solver += "  } while (0)\n";
  l2_solver += "#else\n";
  l2_solver += "#define L2_LOG(log)\n";
  l2_solver += "#endif\n";
  l2_solver += "\n";
  l2_solver += "uint32_t CeilDivision(uint32_t a, uint32_t b) {\n";
  l2_solver += "  if (b == 0) {\n";
  l2_solver += "    return 0;\n";
  l2_solver += "  }\n";
  l2_solver += "  return uint32_t((a + b - 1) / b);\n";
  l2_solver += "}\n";
  l2_solver += "\n";
  l2_solver += "struct L2Var {\n";
  l2_solver += "  uint32_t max_value{0};\n";
  l2_solver += "  uint32_t align{0};\n";
  l2_solver += "  uint32_t base_val{0};\n";
  l2_solver += "  uint32_t value{0};\n";
  l2_solver += "};\n";
  l2_solver += "\n";
  l2_solver += "struct L2TileInput {\n";
  l2_solver += "  L2Var *l2_vars{nullptr};\n";
  l2_solver += "  uint32_t size{0};\n";
  l2_solver += "  uint32_t core_num{0};\n";
  l2_solver += "  uint32_t l2_size{0};\n";
  l2_solver += "};\n";
  l2_solver += "\n";
  l2_solver += "class L2TileSolver {\n";
  l2_solver += "public:\n";
  l2_solver +=
      "  explicit L2TileSolver(L2TileInput input) : input_(input) {};\n";
  l2_solver += "  L2TileSolver() {}\n";
  l2_solver += "  ~L2TileSolver() {\n";
  l2_solver += "    delete[] blocknum_per_tile_;\n";
  l2_solver += "    delete[] size_per_tile_;\n";
  l2_solver += "    delete[] tilenum_;\n";
  l2_solver += "    delete[] total_blocknum_;\n";
  l2_solver += "  }\n";
  l2_solver += "  bool Run();\n";
  l2_solver += "  uint32_t *GetL2Tile() { return size_per_tile_; }\n";
  l2_solver += "\n";
  l2_solver += "protected:\n";
  l2_solver += "  virtual uint32_t GetL2Use() = 0;\n";
  l2_solver += "  virtual bool IsClash(uint32_t idx) = 0;\n";
  l2_solver += "  L2TileInput input_;\n";
  l2_solver += "  uint32_t used_corenum_{1};\n";
  l2_solver += "  uint32_t *blocknum_per_tile_{nullptr};\n";
  l2_solver += "  uint32_t *size_per_tile_{nullptr};\n";
  l2_solver += "  uint32_t *tilenum_{nullptr};\n";
  l2_solver += "  uint32_t *total_blocknum_{nullptr};\n";
  l2_solver += "\n";
  l2_solver += "private:\n";
  l2_solver += "  bool CheckInput();\n";
  l2_solver += "  void InitInput();\n";
  l2_solver += "  bool CheckSolvable();\n";
  l2_solver += "};\n";
  l2_solver += "\n";
  l2_solver += "bool L2TileSolver::CheckInput() {\n";
  l2_solver += "  if (input_.l2_vars == nullptr) {\n";
  l2_solver += "    L2_LOG(\"Input l2var is null\");\n";
  l2_solver += "    return false;\n";
  l2_solver += "  }\n";
  l2_solver += "  if (input_.size == 0 || input_.core_num == 0 || "
               "input_.l2_size == 0) {\n";
  l2_solver += "    L2_LOG(\"Exist input 0, please check size, core_num and "
               "l2_size\");\n";
  l2_solver += "    return false;\n";
  l2_solver += "  }\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto var = input_.l2_vars[i];\n";
  l2_solver +=
      "    if (var.align == 0 || var.base_val == 0 || var.max_value == 0) {\n";
  l2_solver +=
      "      L2_LOG(\"Input [\" + std::to_string(i) + \"] exists 0\");\n";
  l2_solver += "      return false;\n";
  l2_solver += "    }\n";
  l2_solver += "  }\n";
  l2_solver += "  return true;\n";
  l2_solver += "}\n";
  l2_solver += "\n";
  l2_solver += "bool L2TileSolver::CheckSolvable() {\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto &var = input_.l2_vars[i];\n";
  l2_solver += "    var.value = var.align;\n";
  l2_solver += "  }\n";
  l2_solver += "  if (GetL2Use() > input_.l2_size) {\n";
  l2_solver += "    L2_LOG(\"No solution, l2 size is too small\");\n";
  l2_solver += "    return false;\n";
  l2_solver += "  }\n";
  l2_solver += "  return true;\n";
  l2_solver += "}\n";
  l2_solver += "\n";
  l2_solver += "void L2TileSolver::InitInput() {\n";
  l2_solver += "  uint32_t init_value = 0;\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto &var = input_.l2_vars[i];\n";
  l2_solver += "    var.max_value = CeilDivision(var.max_value, var.align) * "
               "var.align;\n";
  l2_solver += "    init_value = var.max_value > init_value ? var.max_value : "
               "init_value;\n";
  l2_solver += "  }\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto &var = input_.l2_vars[i];\n";
  l2_solver += "    var.value = init_value;\n";
  l2_solver += "  }\n";
  l2_solver += "}\n";
  l2_solver += "\n";
  l2_solver += "bool L2TileSolver::Run() {\n";
  l2_solver += "  if (!CheckInput()) {\n";
  l2_solver += "    L2_LOG(\"Check input failed\");\n";
  l2_solver += "    return false;\n";
  l2_solver += "  }\n";
  l2_solver += "  if (!CheckSolvable()) {\n";
  l2_solver += "    L2_LOG(\"Check Solvable failed\");\n";
  l2_solver += "    return false;\n";
  l2_solver += "  }\n";
  l2_solver += "  InitInput();\n";
  l2_solver += "  uint32_t core_num = input_.core_num;\n";
  l2_solver += "  uint32_t l2_size = input_.l2_size;\n";
  l2_solver += "  blocknum_per_tile_ = new uint32_t[input_.size];\n";
  l2_solver += "  size_per_tile_ = new uint32_t[input_.size];\n";
  l2_solver += "  tilenum_ = new uint32_t[input_.size];\n";
  l2_solver += "  total_blocknum_ = new uint32_t[input_.size];\n";
  l2_solver += "\n";
  l2_solver += "  while (GetL2Use() > l2_size) {\n";
  l2_solver += "    for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "      auto &var = input_.l2_vars[i];\n";
  l2_solver += "      var.value = var.align < var.value ? var.value - "
               "var.align : var.align;\n";
  l2_solver += "    }\n";
  l2_solver += "  }\n";
  l2_solver += "\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto &var = input_.l2_vars[i];\n";
  l2_solver +=
      "    blocknum_per_tile_[i] = CeilDivision(var.value, var.base_val);\n";
  l2_solver +=
      "    size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;\n";
  l2_solver +=
      "    tilenum_[i] = CeilDivision(var.max_value, size_per_tile_[i]);\n";
  l2_solver +=
      "    total_blocknum_[i] = CeilDivision(var.max_value, var.base_val);\n";
  l2_solver += "    used_corenum_ *= blocknum_per_tile_[i];\n";
  l2_solver += "  }\n";
  l2_solver += "\n";
  l2_solver += "  used_corenum_ = std::min(used_corenum_, core_num);\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto &var = input_.l2_vars[i];\n";
  l2_solver += "    if (blocknum_per_tile_[i] == 1) {\n";
  l2_solver += "      continue;\n";
  l2_solver += "    }\n";
  l2_solver += "    while (IsClash(i)) {\n";
  l2_solver += "      blocknum_per_tile_[i] -= 1;\n";
  l2_solver +=
      "      size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;\n";
  l2_solver +=
      "      tilenum_[i] = CeilDivision(var.max_value, size_per_tile_[i]);\n";
  l2_solver += "      uint32_t tmp_corenum = 1;\n";
  l2_solver += "      for (uint32_t j = 0; j < input_.size; j++) {\n";
  l2_solver += "        tmp_corenum *= blocknum_per_tile_[j];\n";
  l2_solver += "      }\n";
  l2_solver += "      used_corenum_ = std::min(core_num, tmp_corenum);\n";
  l2_solver += "    }\n";
  l2_solver += "  }\n";
  l2_solver += "\n";
  l2_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l2_solver += "    auto &var = input_.l2_vars[i];\n";
  l2_solver += "    if (var.max_value <= size_per_tile_[i]) {\n";
  l2_solver += "      tilenum_[i] = 1;\n";
  l2_solver += "      blocknum_per_tile_[i] = CeilDivision(var.max_value, "
               "var.base_val);\n";
  l2_solver +=
      "      size_per_tile_[i] = blocknum_per_tile_[i] * var.base_val;\n";
  l2_solver += "    }\n";
  l2_solver += "  }\n";
  l2_solver += "  return true;\n";
  l2_solver += "}\n";
  return l2_solver;
}

static const std::string L2_SOLVER_CODE = GetL2Solver();
} // namespace att
#endif
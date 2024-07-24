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
#ifndef ATT_L0_SOLVER_H_
#define ATT_L0_SOLVER_H_
#include <string>

namespace att {
static std::string GetL0Solver() {
  std::string l0_solver = "";
  l0_solver += "#include <cstdlib>\n";
  l0_solver += "#include <iostream>\n";
  l0_solver += "#include <memory.h>\n";
  l0_solver += "#ifdef GTEST\n";
  l0_solver += "#define private public\n";
  l0_solver += "#define protected public\n";
  l0_solver += "#endif\n";
  l0_solver += "#ifdef DEBUG\n";
  l0_solver += "#define L0_LOG(log)                                            "
               "                \\n";
  l0_solver += "  do {                                                         "
               "                \\n";
  l0_solver += "    std::cout << \"[L0 SOLVER ERROR]\" << log << std::endl;    "
               "                  \\n";
  l0_solver += "  } while (0)\n";
  l0_solver += "#else\n";
  l0_solver += "#define L0_LOG(log)\n";
  l0_solver += "#endif\n";
  l0_solver += "\n";
  l0_solver += "static uint32_t candidate_size = 7;\n";
  l0_solver += "static uint32_t candidate_value[] = {16, 32, 64, 128, 256, "
               "512, 1024};\n";
  l0_solver += "static double CORE_NUM_RATIO = 0.6;\n";
  l0_solver += "static uint32_t UPPER_BOUND_RATIO = 2;\n";
  l0_solver += "struct L0Var {\n";
  l0_solver += "  uint32_t max_value{0};\n";
  l0_solver += "  bool bind_multicore{false};\n";
  l0_solver += "  uint32_t align{0};\n";
  l0_solver += "  uint32_t prompt_align{0};\n";
  l0_solver += "  uint32_t idx;\n";
  l0_solver += "  uint32_t value{0};\n";
  l0_solver += "};\n";
  l0_solver += "\n";
  l0_solver += "struct L0TileInput {\n";
  l0_solver += "  L0Var *l0_vars{nullptr};\n";
  l0_solver += "  uint32_t size;\n";
  l0_solver += "  uint32_t core_num;\n";
  l0_solver += "};\n";
  l0_solver += "\n";
  l0_solver += "static bool L0VarCmp(L0Var a, L0Var b) {\n";
  l0_solver += "  if (a.bind_multicore && !b.bind_multicore) {\n";
  l0_solver += "    return true;\n";
  l0_solver += "  }\n";
  l0_solver += "  if (!a.bind_multicore && b.bind_multicore) {\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  return a.prompt_align > b.prompt_align;\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "class L0TileSolver {\n";
  l0_solver += "public:\n";
  l0_solver +=
      "  explicit L0TileSolver(L0TileInput input) : input_(input) {}\n";
  l0_solver += "  L0TileSolver() {}\n";
  l0_solver += "  ~L0TileSolver() {\n";
  l0_solver += "    delete[] sortedvars_;\n";
  l0_solver += "    delete[] output_;\n";
  l0_solver += "  }\n";
  l0_solver += "  bool Run();\n";
  l0_solver += "  uint32_t *GetOutput() { return output_; }\n";
  l0_solver += "\n";
  l0_solver += "protected:\n";
  l0_solver += "  virtual bool CheckBufferUseValid() = 0;\n";
  l0_solver += "  L0TileInput input_;\n";
  l0_solver += "  uint32_t *output_{nullptr};\n";
  l0_solver += "\n";
  l0_solver += "private:\n";
  l0_solver += "  bool CheckInput();\n";
  l0_solver += "  void InitInput();\n";
  l0_solver += "  bool CheckOutput();\n";
  l0_solver += "  void UpdateAlign();\n";
  l0_solver += "  uint32_t GetBestAlign(uint32_t i);\n";
  l0_solver +=
      "  void IterativeRun(uint32_t loop_num, uint32_t *best_var_value);\n";
  l0_solver +=
      "  int32_t MaxCoreNum(const L0Var *l0_vars, uint32_t core_num);\n";
  l0_solver += "  uint32_t GetMacUse() const;\n";
  l0_solver += "  L0Var *sortedvars_{nullptr};\n";
  l0_solver += "  int32_t max_corenum_{-1};\n";
  l0_solver += "  int32_t max_macuse_{-1};\n";
  l0_solver += "};\n";
  l0_solver += "\n";
  l0_solver += "uint32_t L0TileSolver::GetBestAlign(uint32_t i) {\n";
  l0_solver += "  uint32_t ori_value = input_.l0_vars[i].max_value;\n";
  l0_solver += "  uint32_t min_align = input_.l0_vars[i].align;\n";
  l0_solver += "  uint32_t max_align = input_.l0_vars[i].prompt_align;\n";
  l0_solver += "  uint32_t ori_align = min_align;\n";
  l0_solver += "  uint32_t max_value = std::min(ori_value, max_align);\n";
  l0_solver += "  while (ori_align <= max_value) {\n";
  l0_solver += "    ori_align = ori_align << 1;\n";
  l0_solver += "  }\n";
  l0_solver += "  if (ori_align == min_align) {\n";
  l0_solver += "    return min_align;\n";
  l0_solver += "  }\n";
  l0_solver += "  return std::max(1u, ori_align >> 1);\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "int32_t L0TileSolver::MaxCoreNum(const L0Var *l0_vars, "
               "uint32_t core_num) {\n";
  l0_solver += "  uint32_t total_block_size = 1u;\n";
  l0_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l0_solver += "    auto var = l0_vars[i];\n";
  l0_solver += "    uint32_t block_num =\n";
  l0_solver += "        var.bind_multicore\n";
  l0_solver += "            ? (var.max_value + std::max(var.value, "
               "var.prompt_align) - 1) /\n";
  l0_solver += "                  std::max(var.value, var.prompt_align)\n";
  l0_solver += "            : 1;\n";
  l0_solver += "    total_block_size *= block_num;\n";
  l0_solver += "  }\n";
  l0_solver += "  int32_t max_core_num =\n";
  l0_solver +=
      "      total_block_size > core_num ? core_num : total_block_size;\n";
  l0_solver += "  return max_core_num;\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "uint32_t L0TileSolver::GetMacUse() const {\n";
  l0_solver += "  uint32_t usage = 1u;\n";
  l0_solver += "  for (uint32_t j = 0; j < input_.size; j++) {\n";
  l0_solver += "    usage *= input_.l0_vars[j].value;\n";
  l0_solver += "  }\n";
  l0_solver += "  return usage;\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "void L0TileSolver::IterativeRun(uint32_t loop_num, uint32_t "
               "*best_var_value) {\n";
  l0_solver += "  for (uint32_t i = 0; i < candidate_size; i++) {\n";
  l0_solver += "    uint32_t candi_value = candidate_value[i];\n";
  l0_solver += "    auto &l0_tile = sortedvars_[loop_num];\n";
  l0_solver +=
      "    uint32_t upper_bound = l0_tile.max_value * UPPER_BOUND_RATIO;\n";
  l0_solver += "    if (candi_value >= upper_bound) {\n";
  l0_solver += "      continue;\n";
  l0_solver += "    }\n";
  l0_solver += "    if ((candi_value % l0_tile.prompt_align != 0) &&\n";
  l0_solver += "        (l0_tile.prompt_align % candi_value != 0)) {\n";
  l0_solver += "      continue;\n";
  l0_solver += "    }\n";
  l0_solver += "    auto idx = l0_tile.idx;\n";
  l0_solver += "    input_.l0_vars[idx].value = candi_value;\n";
  l0_solver += "    if (loop_num == input_.size - 1) {\n";
  l0_solver += "      if (!CheckBufferUseValid()) {\n";
  l0_solver += "        break;\n";
  l0_solver += "      }\n";
  l0_solver += "      int32_t usage = GetMacUse();\n";
  l0_solver +=
      "      int32_t core_num = MaxCoreNum(input_.l0_vars, input_.core_num);\n";
  l0_solver += "      if ((core_num >= max_corenum_ ||\n";
  l0_solver += "           core_num >= input_.core_num * CORE_NUM_RATIO) &&\n";
  l0_solver += "          usage >= max_macuse_) {\n";
  l0_solver += "        max_corenum_ = core_num;\n";
  l0_solver += "        max_macuse_ = usage;\n";
  l0_solver += "        for (uint32_t k = 0; k < input_.size; k++) {\n";
  l0_solver += "          best_var_value[k] = input_.l0_vars[k].value;\n";
  l0_solver += "        }\n";
  l0_solver += "      }\n";
  l0_solver += "    } else {\n";
  l0_solver += "      IterativeRun(loop_num + 1, best_var_value);\n";
  l0_solver += "    }\n";
  l0_solver += "  }\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "void L0TileSolver::UpdateAlign() {\n";
  l0_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l0_solver += "    uint32_t best_align = GetBestAlign(i);\n";
  l0_solver += "    input_.l0_vars[i].prompt_align = best_align;\n";
  l0_solver += "  }\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "bool L0TileSolver::CheckInput() {\n";
  l0_solver += "  if (input_.l0_vars == nullptr) {\n";
  l0_solver += "    L0_LOG(\"Input basevar is null\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  if (input_.size == 0) {\n";
  l0_solver += "    L0_LOG(\"Size is 0, no l0 arg to be solved\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  if (input_.size > 3) {\n";
  l0_solver +=
      "    L0_LOG(\"L0 solver does not support more than 3 input args\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  if (input_.core_num == 0) {\n";
  l0_solver += "    L0_LOG(\"Corenum is 0\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l0_solver += "    auto var = input_.l0_vars[i];\n";
  l0_solver += "    if (var.max_value == 0 || var.align == 0 || "
               "var.prompt_align == 0) {\n";
  l0_solver +=
      "      L0_LOG(\"Input [\" + std::to_string(i) + \"] exists 0\");\n";
  l0_solver += "      return false;\n";
  l0_solver += "    }\n";
  l0_solver += "    if (var.align > var.prompt_align) {\n";
  l0_solver += "      L0_LOG(\"Input [\" + std::to_string(i) +\n";
  l0_solver += "             \"] align is larger than prompt align\");\n";
  l0_solver += "      return false;\n";
  l0_solver += "    }\n";
  l0_solver += "  }\n";
  l0_solver += "  return true;\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "void L0TileSolver::InitInput() {\n";
  l0_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l0_solver += "    auto &var = input_.l0_vars[i];\n";
  l0_solver += "    var.max_value = (var.max_value + var.align - 1) / "
               "var.align * var.align;\n";
  l0_solver += "    var.idx = i;\n";
  l0_solver += "  }\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "bool L0TileSolver::CheckOutput() {\n";
  l0_solver += "  if (output_ == nullptr) {\n";
  l0_solver += "    L0_LOG(\"Output is null\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  l0_solver += "    if (output_[i] == 0u) {\n";
  l0_solver += "      L0_LOG(\"Output [\" + std::to_string(i) + \"] is 0\");\n";
  l0_solver += "      return false;\n";
  l0_solver += "    }\n";
  l0_solver += "  }\n";
  l0_solver += "  return true;\n";
  l0_solver += "}\n";
  l0_solver += "\n";
  l0_solver += "bool L0TileSolver::Run() {\n";
  l0_solver += "  if (!CheckInput()) {\n";
  l0_solver += "    L0_LOG(\"Check input failed\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  InitInput();\n";
  l0_solver += "  UpdateAlign();\n";
  l0_solver += "  sortedvars_ = new L0Var[input_.size];\n";
  l0_solver += "  output_ = new uint32_t[input_.size]();\n";
  l0_solver += "  std::copy(input_.l0_vars, input_.l0_vars + input_.size, "
               "sortedvars_);\n";
  l0_solver +=
      "  std::sort(sortedvars_, sortedvars_ + input_.size, L0VarCmp);\n";
  l0_solver += "  IterativeRun(0, output_);\n";
  l0_solver += "  if (!CheckOutput()) {\n";
  l0_solver += "    L0_LOG(\"Check output failed\");\n";
  l0_solver += "    return false;\n";
  l0_solver += "  }\n";
  l0_solver += "  return true;\n";
  l0_solver += "}\n";
  return l0_solver;
}

static const std::string L0_SOLVER_CODE = GetL0Solver();
} // namespace att
#endif
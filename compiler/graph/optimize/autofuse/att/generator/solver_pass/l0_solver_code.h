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
#include <sstream>

namespace att {
static std::string GetL0Solver() {
  std::stringstream ss;
  ss << "#include <cstdlib>\n";
  ss << "#include <iostream>\n";
  ss << "#include <memory.h>\n";
  ss << "#ifdef GTEST\n";
  ss << "#define private public\n";
  ss << "#define protected public\n";
  ss << "#endif\n";
  ss << "#ifdef DEBUG\n";
  ss << "#define L0_LOG(log)                                            "
               "                \\n";
  ss << "  do {                                                         "
               "                \\n";
  ss << "    std::cout << \"[L0 SOLVER ERROR]\" << log << std::endl;    "
               "                  \\n";
  ss << "  } while (0)\n";
  ss << "#else\n";
  ss << "#define L0_LOG(log)\n";
  ss << "#endif\n";
  ss << "\n";
  ss << "static uint32_t candidate_size = 7;\n";
  ss << "static uint32_t candidate_value[] = {16, 32, 64, 128, 256, "
               "512, 1024};\n";
  ss << "static double CORE_NUM_RATIO = 0.6;\n";
  ss << "static uint32_t UPPER_BOUND_RATIO = 2;\n";
  ss << "struct L0Var {\n";
  ss << "  uint32_t max_value{0};\n";
  ss << "  bool bind_multicore{false};\n";
  ss << "  uint32_t align{0};\n";
  ss << "  uint32_t prompt_align{0};\n";
  ss << "  uint32_t idx;\n";
  ss << "  uint32_t value{0};\n";
  ss << "};\n";
  ss << "\n";
  ss << "struct L0TileInput {\n";
  ss << "  L0Var *l0_vars{nullptr};\n";
  ss << "  uint32_t size;\n";
  ss << "  uint32_t core_num;\n";
  ss << "};\n";
  ss << "\n";
  ss << "static bool L0VarCmp(L0Var a, L0Var b) {\n";
  ss << "  if (a.bind_multicore && !b.bind_multicore) {\n";
  ss << "    return true;\n";
  ss << "  }\n";
  ss << "  if (!a.bind_multicore && b.bind_multicore) {\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  return a.prompt_align > b.prompt_align;\n";
  ss << "}\n";
  ss << "\n";
  ss << "class L0TileSolver {\n";
  ss << "public:\n";
  ss <<
      "  explicit L0TileSolver(L0TileInput input) : input_(input) {}\n";
  ss << "  L0TileSolver() {}\n";
  ss << "  ~L0TileSolver() {\n";
  ss << "    delete[] sortedvars_;\n";
  ss << "    delete[] output_;\n";
  ss << "  }\n";
  ss << "  bool Run();\n";
  ss << "  uint32_t *GetOutput() { return output_; }\n";
  ss << "\n";
  ss << "protected:\n";
  ss << "  virtual bool CheckBufferUseValid() = 0;\n";
  ss << "  L0TileInput input_;\n";
  ss << "  uint32_t *output_{nullptr};\n";
  ss << "\n";
  ss << "private:\n";
  ss << "  bool CheckInput();\n";
  ss << "  void InitInput();\n";
  ss << "  bool CheckOutput();\n";
  ss << "  void UpdateAlign();\n";
  ss << "  uint32_t GetBestAlign(uint32_t i);\n";
  ss <<
      "  void IterativeRun(uint32_t loop_num, uint32_t *best_var_value);\n";
  ss <<
      "  int32_t MaxCoreNum(const L0Var *l0_vars, uint32_t core_num);\n";
  ss << "  uint32_t GetMacUse() const;\n";
  ss << "  L0Var *sortedvars_{nullptr};\n";
  ss << "  int32_t max_corenum_{-1};\n";
  ss << "  int32_t max_macuse_{-1};\n";
  ss << "};\n";
  ss << "\n";
  ss << "uint32_t L0TileSolver::GetBestAlign(uint32_t i) {\n";
  ss << "  uint32_t ori_value = input_.l0_vars[i].max_value;\n";
  ss << "  uint32_t min_align = input_.l0_vars[i].align;\n";
  ss << "  uint32_t max_align = input_.l0_vars[i].prompt_align;\n";
  ss << "  uint32_t ori_align = min_align;\n";
  ss << "  uint32_t max_value = std::min(ori_value, max_align);\n";
  ss << "  while (ori_align <= max_value) {\n";
  ss << "    ori_align = ori_align << 1;\n";
  ss << "  }\n";
  ss << "  if (ori_align == min_align) {\n";
  ss << "    return min_align;\n";
  ss << "  }\n";
  ss << "  return std::max(1u, ori_align >> 1);\n";
  ss << "}\n";
  ss << "\n";
  ss << "int32_t L0TileSolver::MaxCoreNum(const L0Var *l0_vars, "
               "uint32_t core_num) {\n";
  ss << "  uint32_t total_block_size = 1u;\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto var = l0_vars[i];\n";
  ss << "    uint32_t block_num =\n";
  ss << "        var.bind_multicore\n";
  ss << "            ? (var.max_value + std::max(var.value, "
               "var.prompt_align) - 1) /\n";
  ss << "                  std::max(var.value, var.prompt_align)\n";
  ss << "            : 1;\n";
  ss << "    total_block_size *= block_num;\n";
  ss << "  }\n";
  ss << "  int32_t max_core_num =\n";
  ss <<
      "      total_block_size > core_num ? core_num : total_block_size;\n";
  ss << "  return max_core_num;\n";
  ss << "}\n";
  ss << "\n";
  ss << "uint32_t L0TileSolver::GetMacUse() const {\n";
  ss << "  uint32_t usage = 1u;\n";
  ss << "  for (uint32_t j = 0; j < input_.size; j++) {\n";
  ss << "    usage *= input_.l0_vars[j].value;\n";
  ss << "  }\n";
  ss << "  return usage;\n";
  ss << "}\n";
  ss << "\n";
  ss << "void L0TileSolver::IterativeRun(uint32_t loop_num, uint32_t "
               "*best_var_value) {\n";
  ss << "  for (uint32_t i = 0; i < candidate_size; i++) {\n";
  ss << "    uint32_t candi_value = candidate_value[i];\n";
  ss << "    auto &l0_tile = sortedvars_[loop_num];\n";
  ss <<
      "    uint32_t upper_bound = l0_tile.max_value * UPPER_BOUND_RATIO;\n";
  ss << "    if (candi_value >= upper_bound) {\n";
  ss << "      continue;\n";
  ss << "    }\n";
  ss << "    if ((candi_value % l0_tile.prompt_align != 0) &&\n";
  ss << "        (l0_tile.prompt_align % candi_value != 0)) {\n";
  ss << "      continue;\n";
  ss << "    }\n";
  ss << "    auto idx = l0_tile.idx;\n";
  ss << "    input_.l0_vars[idx].value = candi_value;\n";
  ss << "    if (loop_num == input_.size - 1) {\n";
  ss << "      if (!CheckBufferUseValid()) {\n";
  ss << "        break;\n";
  ss << "      }\n";
  ss << "      int32_t usage = GetMacUse();\n";
  ss <<
      "      int32_t core_num = MaxCoreNum(input_.l0_vars, input_.core_num);\n";
  ss << "      if ((core_num >= max_corenum_ ||\n";
  ss << "           core_num >= input_.core_num * CORE_NUM_RATIO) &&\n";
  ss << "          usage >= max_macuse_) {\n";
  ss << "        max_corenum_ = core_num;\n";
  ss << "        max_macuse_ = usage;\n";
  ss << "        for (uint32_t k = 0; k < input_.size; k++) {\n";
  ss << "          best_var_value[k] = input_.l0_vars[k].value;\n";
  ss << "        }\n";
  ss << "      }\n";
  ss << "    } else {\n";
  ss << "      IterativeRun(loop_num + 1, best_var_value);\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "}\n";
  ss << "\n";
  ss << "void L0TileSolver::UpdateAlign() {\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    uint32_t best_align = GetBestAlign(i);\n";
  ss << "    input_.l0_vars[i].prompt_align = best_align;\n";
  ss << "  }\n";
  ss << "}\n";
  ss << "\n";
  ss << "bool L0TileSolver::CheckInput() {\n";
  ss << "  if (input_.l0_vars == nullptr) {\n";
  ss << "    L0_LOG(\"Input basevar is null\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  if (input_.size == 0) {\n";
  ss << "    L0_LOG(\"Size is 0, no l0 arg to be solved\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  if (input_.size > 3) {\n";
  ss <<
      "    L0_LOG(\"L0 solver does not support more than 3 input args\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  if (input_.core_num == 0) {\n";
  ss << "    L0_LOG(\"Corenum is 0\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto var = input_.l0_vars[i];\n";
  ss << "    if (var.max_value == 0 || var.align == 0 || "
               "var.prompt_align == 0) {\n";
  ss <<
      "      L0_LOG(\"Input [\" + std::to_string(i) + \"] exists 0\");\n";
  ss << "      return false;\n";
  ss << "    }\n";
  ss << "    if (var.align > var.prompt_align) {\n";
  ss << "      L0_LOG(\"Input [\" + std::to_string(i) +\n";
  ss << "             \"] align is larger than prompt align\");\n";
  ss << "      return false;\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "  return true;\n";
  ss << "}\n";
  ss << "\n";
  ss << "void L0TileSolver::InitInput() {\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    auto &var = input_.l0_vars[i];\n";
  ss << "    var.max_value = (var.max_value + var.align - 1) / "
               "var.align * var.align;\n";
  ss << "    var.idx = i;\n";
  ss << "  }\n";
  ss << "}\n";
  ss << "\n";
  ss << "bool L0TileSolver::CheckOutput() {\n";
  ss << "  if (output_ == nullptr) {\n";
  ss << "    L0_LOG(\"Output is null\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  for (uint32_t i = 0; i < input_.size; i++) {\n";
  ss << "    if (output_[i] == 0u) {\n";
  ss << "      L0_LOG(\"Output [\" + std::to_string(i) + \"] is 0\");\n";
  ss << "      return false;\n";
  ss << "    }\n";
  ss << "  }\n";
  ss << "  return true;\n";
  ss << "}\n";
  ss << "\n";
  ss << "bool L0TileSolver::Run() {\n";
  ss << "  if (!CheckInput()) {\n";
  ss << "    L0_LOG(\"Check input failed\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  InitInput();\n";
  ss << "  UpdateAlign();\n";
  ss << "  sortedvars_ = new(std::nothrow) L0Var[input_.size];\n";
  ss << "  output_ = new(std::nothrow) uint32_t[input_.size]();\n";
  ss << "  std::copy(input_.l0_vars, input_.l0_vars + input_.size, "
               "sortedvars_);\n";
  ss <<
      "  std::sort(sortedvars_, sortedvars_ + input_.size, L0VarCmp);\n";
  ss << "  IterativeRun(0, output_);\n";
  ss << "  if (!CheckOutput()) {\n";
  ss << "    L0_LOG(\"Check output failed\");\n";
  ss << "    return false;\n";
  ss << "  }\n";
  ss << "  return true;\n";
  ss << "}\n";
  return ss.str();
}

static const std::string L0_SOLVER_CODE = GetL0Solver();
} // namespace att
#endif
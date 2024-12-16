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
#ifndef ATT_AXES_REORDER_SOLVER_H_
#define ATT_AXES_REORDER_SOLVER_H_
#include <string>
#include "util/base_types_printer.h"

namespace att {
static std::string GenConstDef() {
  std::string strs = "";
  std::string codes = "";
  strs += "(可修改变量)用于控制轴排序求解器求解效率与质量的超参数\n";
  codes += AddAnotationBlock(strs);
  codes += "static const double mc_fast_mode_ratio = 0.5;\n";
  codes += "static const double accept_core_num_ratio = 0.8;\n";
  codes += "\n";
  return codes;
}

static std::string GenConstraintType() {
  std::string codes = "";
  std::string strs = "";
  strs += "ConstraintType:约束类型\n";
  strs += "  LOCAL_BUFFER:仅与内存占用相关的约束, 如s1t * s2t < UB\n";
  strs += "  LB_MIXED:与内存占用相关的约束\n";
  strs += "  MC_MIXED:纯多核相关的约束\n";
  codes += AddAnotationBlock(strs);
  codes += "enum class ConstraintType {\n";
  codes += "  LOCAL_BUFFER = 0,\n";
  codes += "  LB_MIXED = 1,\n";
  codes += "  MC_MIXED = 2,\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

static std::string GenStructDef() {
  std::string codes = "";
  codes += "struct Variable;\n";
  codes += "struct TilingVariable;\n";
  codes += "struct Constraint;\n";
  codes += "using ConsEvalFuncPtr = int64_t (*)(TilingVariable **rel_tiling_vars, Variable **rel_input_shapes, int32_t rel_hw_spec);\n";
  codes += "using GetUpperBoundFuncPtr = int64_t (*)(Variable **rel_ori_dims);\n";
  codes += "\n";
  return codes;
}

static std::string GenVariable() {
  std::string codes = "";
  codes += "struct Variable {\n";
  codes += "  int32_t value = -1;\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

static std::string GenConstraint() {
  std::string codes = "";
  codes += "struct Constraint {\n";
  codes += "  int32_t rel_hw_spec = 0;\n";
  codes += "  uint32_t rel_tiling_vars_size = 0u;\n";
  codes += "  uint32_t rel_in_shapes_size = 0u;\n";
  codes += "  TilingVariable **rel_tiling_vars = nullptr;\n";
  codes += "  Variable **rel_in_shapes = nullptr;\n";
  codes += "  ConsEvalFuncPtr eval = nullptr;\n";
  codes += "  ConstraintType type;\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

static std::string GenTilingVariable() {
  std::string codes = "";
  codes += "struct TilingVariable : public Variable {\n";
  codes += "  int32_t align = 1;\n";
  codes += "  uint32_t rel_cons_size = 0u;\n";
  codes += "  uint32_t upper_bound_vars_size = 0u;\n";
  codes += "  bool notail = false;\n";
  codes += "  TilingVariable *notail_var = nullptr;\n";
  codes += "  Variable **upper_bound_vars = nullptr;\n";
  codes += "  Constraint **rel_cons = nullptr;\n";
  codes += "  GetUpperBoundFuncPtr upper_bound = nullptr;\n";
  codes += "  bool SetValue(int32_t val) {\n";
  codes += "    if (val <= 0) {\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "    value = val;\n";
  codes += "    return true;\n";
  codes += "  }\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

static std::string GenAxesReorderSolverInput() {
  std::string codes = "";
  codes += "struct AxesReorderSolverInput {\n";
  codes += "  uint32_t core_num = 0u;\n";
  codes += "  uint32_t input_vars_size = 0u;\n";
  codes += "  uint32_t tiling_vars_size = 0u;\n";
  codes += "  uint32_t pure_mc_vars_size = 0u;\n";
  codes += "  uint32_t local_buffer_vars_size = 0u;\n";
  codes += "  uint32_t all_cons_size = 0u;\n";
  codes += "  Variable **input_vars = nullptr;\n";
  codes += "  TilingVariable **tiling_vars = nullptr;\n";
  codes += "  TilingVariable **pure_mc_vars = nullptr;\n";
  codes += "  TilingVariable **local_buffer_vars = nullptr;\n";
  codes += "  Constraint **all_cons = nullptr;\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

static std::string GenAxesReorderSolver() {
  std::string codes = "";
  codes += "class AxesReorderSolver {\n";
  codes += "public:\n";
  codes += "  explicit AxesReorderSolver(const AxesReorderSolverInput &input) : input_(input) {}\n";
  codes += "  ~AxesReorderSolver() = default;\n";
  codes += "  bool Run();\n";
  codes += "protected:\n";
  codes += "  virtual bool CalUsedCoreNum(int32_t &used_core_num, bool &load_balance) = 0;\n";
  codes += "  AxesReorderSolverInput input_;\n";
  codes += "private:\n";
  codes += "  bool SetNextSmallerValue(TilingVariable *var, bool fast_mode);\n";
  codes += "  bool SetNextBiggerValue(TilingVariable *var);\n";
  codes += "  bool SatisfyCons(ConstraintType cons_type);\n";
  codes += "  TilingVariable *CopyVars(TilingVariable **vars, uint32_t var_size);\n";
  codes += "  bool MulticoreTiling();\n";
  codes += "  bool LocalBufTiling();\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

static std::string GenSetNextSmallerValue() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::SetNextSmallerValue(TilingVariable *var, bool fast_mode = false) {\n";
  codes += "  int32_t val = var->value;\n";
  codes += "  int32_t align = var->align;\n";
  codes += "  if (val == 1 || val == 0) {\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  if (fast_mode) {\n";
  codes += "    val /= 2;\n";
  codes += "    val = CeilDiv(val, align) * align;\n";
  codes += "  } else {\n";
  codes += "    val -= align;\n";
  codes += "  }\n";
  codes += "  if (var->notail) {\n";
  codes += "    for (; val > 0; val -= align) {\n";
  codes += "      if (var->notail_var->value % val != 0) {\n";
  codes += "        continue;\n";
  codes += "      }\n";
  codes += "      break;\n";
  codes += "    };\n";
  codes += "  }\n";
  codes += "  if (var == 0) {\n";
  codes += "    return false;\n";
  codes += "  } else {\n";
  codes += "    var->value = val;\n";
  codes += "    return true;\n";
  codes += "  }\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GenSetNextBiggerValue() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::SetNextBiggerValue(TilingVariable *var) {\n";
  codes += "  int32_t val = var->value;\n";
  codes += "  int32_t align = var->align;\n";
  codes += "  int32_t upper_bound = var->upper_bound(var->upper_bound_vars);\n";
  codes += "  val += align;\n";
  codes += "  if (var->notail) {\n";
  codes += "    for (; val > 0; val += align) {\n";
  codes += "      if (var->notail_var->value % val != 0) {\n";
  codes += "        continue;\n";
  codes += "      }\n";
  codes += "      break;\n";
  codes += "    };\n";
  codes += "  }\n";
  codes += "  if (val > upper_bound) {\n";
  codes += "    return false;\n";
  codes += "  } else {\n";
  codes += "    var->value = val;\n";
  codes += "    return true;\n";
  codes += "  }\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GenSatisfyCons() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::SatisfyCons(ConstraintType cons_type) {\n";
  codes += "  for (uint32_t i = 0u; i < input_.all_cons_size; i++) {\n";
  codes += "    auto &cons = input_.all_cons[i];\n";
  codes += "    if (cons->type != cons_type) {\n";
  codes += "      continue;\n";
  codes += "    }\n";
  codes += "    if (cons->eval(cons->rel_tiling_vars, cons->rel_in_shapes, cons->rel_hw_spec) > 0) {\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GenCopyVars() {
  std::string codes = "";
  codes += "TilingVariable *AxesReorderSolver::CopyVars(TilingVariable **vars, uint32_t var_size) {\n";
  codes += "  TilingVariable *copy_vars = new TilingVariable[var_size];\n";
  codes += "  for (uint32_t i = 0u; i < var_size; ++i) {\n";
  codes += "    auto &var = vars[i];\n";
  codes += "    TilingVariable copy_var = *var;\n";
  codes += "    copy_vars[i] = copy_var;\n";
  codes += "  }\n";
  codes += "  return copy_vars;\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GenInitMcTilingVars() {
  std::string codes = "";
  codes += "  for (int32_t i = input_.pure_mc_vars_size - 1; i >= 0; --i) {\n";
  codes += "    auto &var = input_.pure_mc_vars[i];\n";
  codes += "    auto upper_bound_val = var->upper_bound(var->upper_bound_vars);\n";
  codes += "    if (upper_bound_val == -1) {\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "    upper_bound_val = Max(var->align, (upper_bound_val / var->align * var->align));\n";
  codes += "    if (!var->SetValue(upper_bound_val)) {\n";
  codes += "      OP_LOGW(OP_NAME, \"Failed to set value.\");\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  int32_t max_used_core_num = -1;\n";
  codes += "  bool max_load_balance = false;\n";
  codes += "  int32_t used_core_num = 1;\n";
  codes += "  bool load_balance = false;\n";
  codes += "  if (!CalUsedCoreNum(used_core_num, load_balance)) {\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  TilingVariable *optimal_mc_vars;\n";
  codes += "  if (static_cast<uint32_t>(used_core_num) <= input_.core_num && SatisfyCons(ConstraintType::MC_MIXED)) {\n";
  codes += "    max_used_core_num = used_core_num;\n";
  codes += "    max_load_balance = load_balance;\n";
  codes += "    optimal_mc_vars = CopyVars(input_.pure_mc_vars, input_.pure_mc_vars_size);\n";
  codes += "  }\n";
  return codes;
}

static std::string GenMulticoreTiling() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::MulticoreTiling() {\n";
  codes += GenInitMcTilingVars();
  codes += "  for (uint32_t i = 0u; i < input_.pure_mc_vars_size; ++i) {\n";
  codes += "    auto &var = input_.pure_mc_vars[i];\n";
  codes += "    while (SetNextSmallerValue(var)) {\n";
  codes += "      if (!CalUsedCoreNum(used_core_num, load_balance)) {\n";
  codes += "        return false;\n";
  codes += "      }\n";
  codes += "      if (static_cast<uint32_t>(used_core_num) <= input_.core_num && SatisfyCons(ConstraintType::MC_MIXED)) {\n";
  codes += "        if (used_core_num > max_used_core_num || (used_core_num == max_used_core_num && !max_load_balance && load_balance)) {\n";
  codes += "          max_used_core_num = used_core_num;\n";
  codes += "          max_load_balance = load_balance;\n";
  codes += "          optimal_mc_vars = CopyVars(input_.pure_mc_vars, input_.pure_mc_vars_size);\n";
  codes += "        }\n";
  codes += "      }\n";
  codes += "      if (static_cast<uint32_t>(used_core_num) > input_.core_num) {\n";
  codes += "        break;\n";
  codes += "      }\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  if (max_used_core_num == -1) {\n";
  codes += "    OP_LOGW(OP_NAME, \"Multicore tiling calculateion failed.\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  for (uint32_t i = 0u; i < input_.pure_mc_vars_size; ++i) {\n";
  codes += "    *input_.pure_mc_vars[i] = optimal_mc_vars[i];\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GenInitLBTilingVars() {
  std::string codes = "";
  codes += "  for (uint32_t i = 0u; i < input_.local_buffer_vars_size; ++i) {\n";
  codes += "    auto &var = input_.local_buffer_vars[i];\n";
  codes += "    var->SetValue(var->align);\n";
  codes += "  }\n";
  codes += "  if (!SatisfyCons(ConstraintType::LOCAL_BUFFER)) {\n";
  codes += "    return false;\n";
  codes += "  }\n";
  return codes;
}

static std::string GenCheckLBCons() {
  std::string codes = "";
  codes += "      bool satisfy_all_rel_lb_cons = true;\n";
  codes += "      for (uint32_t j = 0; j < var->rel_cons_size; ++j) {\n";
  codes += "        auto &cons = var->rel_cons[j];\n";
  codes += "        if (cons->type != ConstraintType::LOCAL_BUFFER) {\n";
  codes += "          continue;\n";
  codes += "        }\n";
  codes += "        if (cons->eval(cons->rel_tiling_vars, cons->rel_in_shapes, cons->rel_hw_spec) > 0) {\n";
  codes += "          satisfy_all_rel_lb_cons = false;\n";
  codes += "          break;\n";
  codes += "        }\n";
  codes += "      }\n";
  codes += "      if (!satisfy_all_rel_lb_cons) {\n";
  codes += "        var->value = tmp;\n";
  codes += "        break;\n";
  codes += "      }\n";
  return codes;
}

static std::string GenCheckMixCons() {
  std::string codes = "";
  codes += "      bool satisfy_all_rel_mix_cons = true;\n";
  codes += "      for (uint32_t j = 0; j < var->rel_cons_size; ++j) {\n";
  codes += "        auto &cons = var->rel_cons[j];\n";
  codes += "        if (cons->type != ConstraintType::LB_MIXED) {\n";
  codes += "          continue;\n";
  codes += "        }\n";
  codes += "        auto cons_val = cons->eval(cons->rel_tiling_vars, cons->rel_in_shapes, cons->rel_hw_spec);\n";
  codes += "        ++var->value;\n";
  codes += "        auto new_cons_val = cons->eval(cons->rel_tiling_vars, cons->rel_in_shapes, cons->rel_hw_spec);\n";
  codes += "        --var->value;\n";
  codes += "        if (cons_val > 0 && new_cons_val > cons_val) {\n";
  codes += "          satisfy_all_rel_mix_cons = false;\n";
  codes += "          break;\n";
  codes += "        }\n";
  codes += "      }\n";
  codes += "      if (!satisfy_all_rel_mix_cons) {\n";
  codes += "        var->value = tmp;\n";
  codes += "        break;\n";
  codes += "      }\n";
  return codes;
}

static std::string GenLocalBufTiling() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::LocalBufTiling() {\n";
  codes += GenInitLBTilingVars();
  codes += "  for (uint32_t i = 0u; i < input_.local_buffer_vars_size; ++i) {\n";
  codes += "    auto &var = input_.local_buffer_vars[i];\n";
  codes += "    auto tmp = var->value;\n";
  codes += "    while (SetNextBiggerValue(var)) {\n";
  codes += GenCheckLBCons();
  codes += GenCheckMixCons();
  codes += "      tmp = var->value;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  if (!SatisfyCons(ConstraintType::LOCAL_BUFFER) || !SatisfyCons(ConstraintType::LB_MIXED)) {\n";
  codes += "    OP_LOGW(OP_NAME, \"Local Tiling Calculation failed in the final check.\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GenAxesReorderRun() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::Run() {\n";
  codes += "  if (!LocalBufTiling()) {\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  if (!MulticoreTiling()) {\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

static std::string GetAxesSolverSolver() {
  std::string general_solver = "";
  general_solver += GenConstDef();
  general_solver += GenConstraintType();
  general_solver += GenStructDef();
  general_solver += GenVariable();
  general_solver += GenConstraint();
  general_solver += GenTilingVariable();
  general_solver += GenAxesReorderSolverInput();
  general_solver += GenAxesReorderSolver();
  general_solver += GenSetNextSmallerValue();
  general_solver += GenSetNextBiggerValue();
  general_solver += GenSatisfyCons();
  general_solver += GenCopyVars();
  general_solver += GenMulticoreTiling();
  general_solver += GenLocalBufTiling();
  general_solver += GenAxesReorderRun();
  return general_solver;
}
}
#endif
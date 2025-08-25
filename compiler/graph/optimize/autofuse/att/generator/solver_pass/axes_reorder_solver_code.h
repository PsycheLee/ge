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
inline std::string GenConstraintType() {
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
  codes += "};\n\n";
  return codes;
}

inline std::string GenStructDef() {
  std::string codes = "";
  codes += "struct Variable;\n";
  codes += "struct TilingVariable;\n";
  codes += "struct Constraint;\n";
  codes += "using ConsEvalFuncPtr = int64_t (*)(TilingVariable **rel_tiling_vars, Variable **rel_input_shapes, int32_t rel_hw_spec);\n";
  codes += "using GetUpperBoundFuncPtr = int64_t (*)(Variable **rel_ori_dims);\n";
  codes += "\n";
  return codes;
}

inline std::string GenVariable() {
  std::string codes = "";
  codes += "struct Variable {\n";
  codes += "  int32_t value = -1;\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

inline std::string GenConstraint() {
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

inline std::string GenTilingVariable() {
  std::string codes = "";
  codes += "struct TilingVariable : public Variable {\n";
  codes += "  int32_t align = 1;\n";
  codes += "  int32_t prompt_align = 1;\n";
  codes += "  int32_t data_type_size = 4;\n";
  codes += "  bool notail = false;\n";
  codes += "  bool mc_related = false;\n";
  codes += "  TilingVariable *notail_var = nullptr;\n";
  codes += "  uint32_t rel_cons_size = 0u;\n";
  codes += "  uint32_t upper_bound_vars_size = 0u;\n";
  codes += "  Variable **upper_bound_vars = nullptr;\n";
  codes += "  Constraint **rel_cons = nullptr;\n";
  codes += "  GetUpperBoundFuncPtr upper_bound = nullptr;\n";
  codes += "  __attribute__((always_inline)) bool SetValue(int32_t val) noexcept{\n";
  codes += "    return (val > 0) ? (value = val, true) : false;\n";
  codes += "  }\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

inline std::string GenAxesReorderSolverInput() {
  std::string codes = "";
  codes += "struct AxesReorderSolverInput {\n";
  codes += "  uint32_t core_num = 0u;\n";
  codes += "  uint32_t ub_size = 0u;\n";
  codes += "  uint32_t input_vars_size = 0u;\n";
  codes += "  uint32_t tiling_vars_size = 0u;\n";
  codes += "  uint32_t pure_mc_vars_size = 0u;\n";
  codes += "  uint32_t local_buffer_vars_size = 0u;\n";
  codes += "  uint32_t all_cons_size = 0u;\n";
  codes += "  double ub_threshold = 0.2f;\n";
  codes += "  double corenum_threshold = 0.4f;\n";
  codes += "  double perf_threshold = 5000.0f;\n";
  codes += "  Variable **input_vars = nullptr;\n";
  codes += "  TilingVariable **tiling_vars = nullptr;\n";
  codes += "  TilingVariable **pure_mc_vars = nullptr;\n";
  codes += "  TilingVariable **local_buffer_vars = nullptr;\n";
  codes += "  Constraint **all_cons = nullptr;\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

inline std::string GenDestructor() {
  std::string codes = "";
  codes += "  ~AxesReorderSolver() {}\n";
  return codes;
}

inline std::string GenAxesReorderSolver() {
  std::string codes = "";
  codes += "class AxesReorderSolver {\n";
  codes += "public:\n";
  codes += "  explicit AxesReorderSolver(const AxesReorderSolverInput &input) : input_(input) {}\n";
  codes += GenDestructor();
  codes += "  bool Run(const bool is_tuning, const bool enable_auto_tune);\n";
  codes += "  bool PgoSolverGenerateAllTilingData();\n";
  codes += "  std::vector<std::vector<uint32_t>> GetTilingDataList() {return availiable_tiling_data_list_;}\n";
  codes += "protected:\n";
  codes += "  virtual bool CalUsedCoreNum(double &used_core_num) = 0;\n";
  codes += "  virtual bool CalRealUsedCoreNum(int32_t &used_core_num) = 0;\n";
  codes += "  virtual double GetPerf() = 0;\n";
  codes += "  virtual bool SatisfyThresholdUBSize() = 0;\n";
  codes += "  AxesReorderSolverInput input_;\n";
  codes += "  std::vector<std::vector<uint32_t>> availiable_tiling_data_list_;\n";
  codes += "private:\n";
  codes += "  bool TuneNotailVar(TilingVariable *var);\n";
  codes += "  bool SatisfyCons(ConstraintType cons_type);\n";
  codes += "  bool SatisfyCons(TilingVariable *var, ConstraintType cons_type);\n";
  codes += "  bool SatisfyMCCons();\n";
  codes += "  bool InitLocalBufferVars();\n";
  codes += "  bool InitMulticoreVars();\n";
  codes += "  bool GetMinMulticoreVars();\n";
  codes += "  bool MulticoreTiling(bool enable_workload_balance=false);\n";
  codes += "  bool NaiveLocalBufTiling();\n";
  codes += "  bool BinaryLocalBufTiling();\n";
  codes += "  void ApplyPromptAlign(TilingVariable *var);\n";
  codes += "  bool LocalBufTiling(const bool is_tuning);\n";
  codes +=
      "  void PgoSolverGenerateAllTilingDataInner(const uint32_t index, std::vector<uint32_t> &ans_item, "
      "std::vector<std::vector<uint32_t>> &ans,  int32_t step_max = 16);\n";
  codes += "};\n";
  codes += "\n";
  return codes;
}

inline std::string GenInitAllVars() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::InitLocalBufferVars() {\n";
  codes += "  auto *vars = input_.local_buffer_vars;\n";
  codes += "  const auto size = input_.local_buffer_vars_size;\n";
  codes += "  for (uint32_t i = 0u; i < size; ++i) {\n";
  codes += "    const uint32_t remain = std::min(4u, size - i);\n";
  codes += "    for (uint32_t k =0u; k < remain; ++k) {\n";
  codes += "      if (!vars[i+k]->SetValue(vars[i+k]->align)) {\n";
  codes += "        OP_LOGW(OP_NAME, \"Failed to init local buffer value.\");\n";
  codes += "        return false;\n";
  codes += "      }\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes +="}\n\n";
  codes += "bool AxesReorderSolver::InitMulticoreVars() {\n";
  codes += "  uint32_t size = input_.pure_mc_vars_size;\n";
  codes += "  auto *vars = input_.pure_mc_vars;\n";
  codes += "  for (uint32_t i = 0u; i < size; i++) {\n";
  codes += "    auto &var = vars[i];\n";
  codes += "    auto upper_bound_val = var->upper_bound(var->upper_bound_vars);\n";
  codes += "    if (upper_bound_val == -1) {\n";
  codes += "      OP_LOGW(OP_NAME, \"Failed to init multicore value.\");\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "    upper_bound_val = CeilDiv(upper_bound_val, var->align) * var->align;\n";
  codes += "    if (!var->SetValue(upper_bound_val)) {\n";
  codes += "      OP_LOGW(OP_NAME, \"Failed to init multicore value.\");\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "bool AxesReorderSolver::GetMinMulticoreVars() {\n";
  codes += "  uint32_t size = input_.pure_mc_vars_size;\n";
  codes += "  auto *vars = input_.pure_mc_vars;\n";
  codes += "  for (uint32_t i = 0u; i < size; i++) {\n";
  codes += "    auto &var = vars[i];\n";
  codes += "    if (!var->SetValue(var->align)) {\n";
  codes += "      OP_LOGW(OP_NAME, \"Failed to init multicore value.\");\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  return codes;
}

inline std::string GenCommonPartOfSatisfyCons() {
  std::string codes = "";
  codes += "    if (cons->type != cons_type) {\n";
  codes += "      continue;\n";
  codes += "    }\n";
  codes += "    if (cons->eval(cons->rel_tiling_vars, cons->rel_in_shapes, cons->rel_hw_spec) > 0) {\n";
  codes += "      return false;\n";
  codes += "    }\n";
  return codes;
}

inline std::string GenSatisfyCons() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::SatisfyCons(ConstraintType cons_type) {\n";
  codes += "  uint32_t size = input_.all_cons_size;\n";
  codes += "  auto *cons_list = input_.all_cons;\n";
  codes += "  for (uint32_t i = 0u; i < size; ++i) {\n";
  codes += "    const uint32_t remain = std::min(4u, size - i);\n";
  codes += "    for (uint32_t k =0u; k < remain; ++k) {\n";
  codes += "      auto &cons = cons_list[i+k];\n";
  codes += GenCommonPartOfSatisfyCons();
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "bool AxesReorderSolver::SatisfyCons(TilingVariable *var, ConstraintType cons_type) {\n";
  codes += "  uint32_t size = var->rel_cons_size;\n";
  codes += "  auto *cons_list = var->rel_cons;\n";
  codes += "  for (uint32_t i = 0u; i < size; ++i) {\n";
  codes += "    const uint32_t remain = std::min(4u, size - i);\n";
  codes += "    for (uint32_t k =0u; k < remain; ++k) {\n";
  codes += "      auto &cons = cons_list[i+k];\n";
  codes += GenCommonPartOfSatisfyCons();
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  codes += "bool AxesReorderSolver::SatisfyMCCons() {\n";
  codes += "  int32_t used_core_num = 0;\n";
  codes += "  CalRealUsedCoreNum(used_core_num);\n";
  codes += "  return used_core_num <= static_cast<int32_t>(input_.core_num); \n";
  codes += "}\n";
  codes += "\n";
  return codes;
}

inline std::string GenTuneNoTailVar() {
  std::string codes = R"(
bool AxesReorderSolver::TuneNotailVar(TilingVariable* var) {
  if (!var->notail) {
    return true;
  }
  if (var->notail_var->value % var->value == 0) {
    return true;
  }
  for (; var->value > 0; var->value -= var->align) {
    if (var->notail_var->value % var->value != 0) {
      continue;
    }
    break;
  }
  return var->value != 0;
}
)";
  return codes;
}

inline std::string GenCopyVars() {
  std::string codes = "";
  codes += "  for (uint32_t i = 0u; i < input_.pure_mc_vars_size; ++i) {\n";
  codes += "    optimal_mc_vars[i] = *vars[i];\n";
  codes += "  }\n";
  return codes;
}

inline std::string GenWorkLoadBalance() {
  std::string codes = "";
  codes += "  if (enable_workload_balance) {\n";
  codes += "  int32_t cur_corenum = 0;\n";
  codes += "  CalRealUsedCoreNum(cur_corenum);\n";
  codes += "  if (cur_corenum != 2) {\n";
  codes += "    return true;\n";
  codes += "  }\n";
  codes += "  double cur_corenum_fp = 0.0;\n";
  codes += "  CalUsedCoreNum(cur_corenum_fp);\n";
  codes += "  TilingVariable *optimal_mc_vars = new TilingVariable[input_.pure_mc_vars_size];\n";
  codes += GenCopyVars();
  codes += "  double max_balance = std::fmod(cur_corenum_fp, 1.0);\n";
  codes += "  OP_LOGD(OP_NAME, \"max_balance initialized: %f, current corenum is %d\", max_balance, cur_corenum);\n";
  codes += "  if (fabs(max_balance) < 0.00000001f) {\n";
  codes += "    OP_LOGI(OP_NAME, \"max_balance already satisified\");\n";
  codes += "    delete[] optimal_mc_vars;\n";
  codes += "    return true;\n";
  codes += "  }\n";
  codes += "  double balance = max_balance;\n";
  codes += "  for (int32_t i=num_vars-1; i >= 0; i--) {\n";
  codes += "    auto &var = vars[i];\n";
  codes += "    int32_t corenum = 0;\n";
  codes += "    auto upper_bound_val = var->upper_bound(var->upper_bound_vars);\n";
  codes += "    upper_bound_val = CeilDiv(upper_bound_val, var->align) * var->align;\n";
  codes += "    while (SatisfyCons(ConstraintType::MC_MIXED) && (var->value < upper_bound_val)) {\n";
  codes += "      var->value += var->align;\n";
  codes += "      CalRealUsedCoreNum(corenum);\n";
  codes += "      if ((corenum < std::max(1, cur_corenum - 1))) {\n";
  codes += "        break;\n";
  codes += "      }\n";
  codes += "      double corenum_fp;\n";
  codes += "      CalUsedCoreNum(corenum_fp);\n";
  codes += "      balance = std::fmod(corenum_fp, 1.0);\n";
  codes += "      if ((fabs(balance) < 0.00000001f) || (balance > max_balance)) {\n";
  codes += "        max_balance = balance;\n";
  codes += GenCopyVars();
  codes += "        OP_LOGI(OP_NAME, \"max_balance updated: %f, corenum updated: %d\", max_balance, corenum);\n";
  codes += "      }\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  for (int32_t i=0; i < num_vars; i++) {\n";
  codes += "    input_.pure_mc_vars[i]->value = optimal_mc_vars[i].value;\n";
  codes += "  }\n";
  codes += "  delete[] optimal_mc_vars;\n";
  codes += "  }\n";
  return codes;
}

inline std::string GenApplyPromptAlign() {
  std::string codes = R"(
  void AxesReorderSolver::ApplyPromptAlign(TilingVariable *var) {
    auto aligned_val = var->value;
    while ((aligned_val >= var->prompt_align) && ((aligned_val) % var->prompt_align != 0)) {
      aligned_val -= var->align;
    }
    bool is_applied = (aligned_val != var->value) && (aligned_val > 0);
    if (is_applied) {
      if (var->upper_bound == nullptr) {
        OP_LOGI(OP_NAME, "Var upper bound func is not set.");
        return;
      }
      const auto upper_bound_val = var->upper_bound(var->upper_bound_vars);
      const auto loop_size = upper_bound_val / var->value;
      const auto tail_size = upper_bound_val % var->value;
      const auto tile_data_size = var->value * var->data_type_size;
      // if tile data size is less than 512B, no need to update prompt align
      if ((loop_size == 1) && (tail_size == 0) && (tile_data_size <= 512)) {
        OP_LOGI(OP_NAME, "No need to update promt align, as loop size is 1 and tail size is 0, tile data size is %u",
                tile_data_size);
        return;
      }
      // 当block_len > 64B 对性能影响较大
      if ((var->value * var->data_type_size) <= 64) {
        OP_LOGI(OP_NAME, "No need to update promt align, as block len is less than 64B");
        return;
      }
      OP_LOGI(OP_NAME, "Update prompt align from %u to %u", var->value, aligned_val);
      var->value = aligned_val;
    }
  }
)";
  return codes;
}

inline std::string GenMulticoreTiling() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::MulticoreTiling(bool enable_workload_balance) {\n";
  codes += "  if (!InitMulticoreVars()) {\n";
  codes += "    OP_LOGW(OP_NAME, \"multicore tiling failed\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  if (!SatisfyMCCons()) {\n";
  codes += "    OP_LOGW(OP_NAME, \"Multicore Tiling Calculation failed in the first check.\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  const int32_t num_vars = input_.pure_mc_vars_size;\n";
  codes += "  auto *vars = input_.pure_mc_vars;\n";
  codes += "  for (int32_t i=num_vars - 1; i >= 0; --i) {\n";
  codes += "    auto &var = vars[i];\n";
  codes += "    int32_t boundary = var->align;\n";
  codes += "    auto init_val = var->value;\n";
  codes += "    int32_t last_boundary = -1;\n";
  codes += "    int32_t last_val = -1;\n";
  codes += "    double pre_obj = GetPerf();\n";
  codes += "    while (!(last_boundary == boundary && last_val == var->value)) {\n";
  codes += "      last_boundary = boundary;\n";
  codes += "      last_val = var->value;\n";
  codes += "      var->value = CeilDiv((boundary + var->value) / 2, var->align) * var->align;\n";
  codes += "      double cur_obj = GetPerf();\n";
  codes += "      var->value += 1;\n";
  codes += "      double next_obj = GetPerf();\n";
  codes += "      var->value -= 1;\n";
  codes += "      if (!SatisfyMCCons() || cur_obj > pre_obj || cur_obj > next_obj) {\n";
  codes += "        boundary = var->value;\n";
  codes += "        var->value = last_val;\n";
  codes += "      } else {\n";
  codes += "        pre_obj = cur_obj;\n";
  codes += "      }\n";
  codes += "    }\n";
  codes += "    if (!SatisfyMCCons()) {\n";
  codes += "      var->value = init_val;\n";
  codes += "    }\n";
  codes += "    while (!SatisfyCons(var, ConstraintType::MC_MIXED) && var->value != init_val) {\n";
  codes += "      var->value += var->align;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  if (!SatisfyCons(ConstraintType::MC_MIXED)) {\n";
  codes += "    OP_LOGW(OP_NAME, \"Multicore Tiling Calculation failed in the final check.\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += GenWorkLoadBalance();
  codes += "  return true;\n";
  codes += "}\n";
  return codes;
}

inline std::string GenInitLocalMCVars() {
  std::string codes = "";
  codes += "  if (!InitLocalBufferVars()) {\n";
  codes += "    OP_LOGW(OP_NAME, \"init local buffer failed\");\n";
  codes += "    return false;\n";  
  codes += "  }\n";
  codes += "  if (!InitMulticoreVars()) {\n";
  codes += "    OP_LOGW(OP_NAME, \"multicore tiling failed\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  if (!SatisfyCons(ConstraintType::LOCAL_BUFFER)) {\n";
  codes += "    OP_LOGW(OP_NAME, \"local buffer tiling failed in the initial check\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  return codes;
}

// 通过双阈值平衡多核占用和ub利用，双阈值分别是ub和多核的占比，默认ub为0.2，多核为0.8，满足如下两条规则，需要停止增大ub
// 1.ub至少达到总UB*ub_threshold
// 2.最大使用核数不大于总CORENUM*corenum_threshold
inline std::string GenNaiveLocalBufTiling() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::NaiveLocalBufTiling() {\n";
  codes += GenInitLocalMCVars();
  codes += R"(  uint32_t num_vars = input_.local_buffer_vars_size;
  auto *vars = input_.local_buffer_vars;
  for (uint32_t i = 0u; i < num_vars; ++i) {
    auto &var = vars[i];
    auto upper_bound = var->upper_bound(var->upper_bound_vars);
    int32_t boundary = CeilDiv(upper_bound, var->align) * var->align;
    for (int32_t val = boundary; val >= var->align; val -= var->align) {
      var->SetValue(val);
      if (SatisfyCons(var, ConstraintType::LOCAL_BUFFER)) {
        if (var->mc_related && SatisfyThresholdUBSize()) {
          if (!MulticoreTiling(true)) {
            OP_LOGW(OP_NAME, "Tune multicore tiling failed");
            return false;
          }
          int32_t max_corenum = 0;
          double threshold = input_.corenum_threshold;
          CalRealUsedCoreNum(max_corenum);
          if (max_corenum >= static_cast<int32_t>(threshold * static_cast<double>(input_.core_num))) {
            break;
          }
        } else {
          break;
        }
      }
    }
    if (!TuneNotailVar(var)) {
      OP_LOGW(OP_NAME, "Tune notail var failed");
      return false;
    }
    while (!SatisfyCons(var, ConstraintType::LB_MIXED) && var->value!= var->align) {
      var->value -= var->align;
      if (!TuneNotailVar(var)) {
        OP_LOGW(OP_NAME, "Tune notail var failed");
        return false;
      }
    }
    ApplyPromptAlign(var);
  }
  if (!SatisfyCons(ConstraintType::LB_MIXED)) {
    OP_LOGW(OP_NAME, "Native local Tiling Calculation failed in the final check.");
    return false;
  }
  return true;
})";
  return codes;
}

inline std::string GenBinaryLocalBufTiling() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::BinaryLocalBufTiling() {\n";
  codes += GenInitLocalMCVars();
  codes += R"(  uint32_t num_vars = input_.local_buffer_vars_size;
  auto *vars = input_.local_buffer_vars;
  for (uint32_t i = 0u; i < num_vars; ++i) {
    auto &var = vars[i];
    auto upper_bound = var->upper_bound(var->upper_bound_vars);
    int32_t boundary = CeilDiv(upper_bound, var->align) * var->align;
    int32_t init_val = var->value;
    var->SetValue(boundary);
    if (!SatisfyCons(var, ConstraintType::LOCAL_BUFFER)) {
      var->SetValue(init_val);
      int32_t last_boundary = -1;
      int32_t last_val = -1;
      while (!(last_boundary == boundary && last_val == var->value)) {
        last_boundary = boundary;
        last_val = var->value;
        var->value = CeilDiv((boundary + var->value) / 2, var->align) * var->align;
        if (!SatisfyCons(var, ConstraintType::LOCAL_BUFFER)) {
          boundary = var->value;
          var->value = last_val;
        }
      }
    }
    if (!TuneNotailVar(var)) {
      OP_LOGW(OP_NAME, "Tune notail var failed");
      return false;
    }
    while (!SatisfyCons(var, ConstraintType::LB_MIXED) && var->value != var->align) {
      var->value -= var->align;
      if (!TuneNotailVar(var)) {
        OP_LOGW(OP_NAME, "Tune notail var failed");
        return false;
      }
    }
    ApplyPromptAlign(var);
  }
  if (!SatisfyCons(ConstraintType::LB_MIXED)) {
    OP_LOGW(OP_NAME, "Binary local Tiling Calculation failed in the final check.");
    return false;
  }
  return true;
})";
  return codes;
}


inline std::string GenLocalBufTiling() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::LocalBufTiling(const bool is_tuning) {\n";
  codes += "  if (is_tuning) {\n";
  codes += "    return NaiveLocalBufTiling();\n";
  codes += "  } else {\n";
  codes += "    return BinaryLocalBufTiling();\n";
  codes += "  }\n}\n";
  return codes;
}

inline std::string GenPgoSolverGenerateAllTilingDataHead() {
  std::string codes = R"(bool AxesReorderSolver::PgoSolverGenerateAllTilingData() {
  uint32_t index = 0;
  std::vector<uint32_t> ans_item(input_.tiling_vars_size);
  std::vector<std::vector<uint32_t>> ans;
  OP_LOGI(OP_NAME, "Start PgoSolverGenerate AllTilingData");
  int32_t step_max = 16;
  const char* var = std::getenv("EXPERIMENTAL_AUTOFUSE_PGO_STEP_MAX");
  if (var != nullptr) {
      auto step_value = std::stoi(var);
      if ((step_value % 2) == 0) {
        step_max = step_value;
      }
  };
  PgoSolverGenerateAllTilingDataInner(index, ans_item, ans, step_max);
  availiable_tiling_data_list_ = ans;
  OP_LOGI(OP_NAME, "Gen PgoSolverGenerate AllTilingData %d.", ans.size());
  return true;
}

)";
  return codes;
}

inline std::string GenPgoSolverGenerateAllTilingDataBody() {
  std::string codes = R"(void AxesReorderSolver::PgoSolverGenerateAllTilingDataInner(const uint32_t index, std::vector<uint32_t> &ans_item, std::vector<std::vector<uint32_t>> &ans, int32_t step_max) {
  if (index >= input_.tiling_vars_size) {
    if (!SatisfyMCCons()) {
      return;
    }
    ans.push_back(ans_item);
    return;
  }
  TilingVariable* tilingDataVar;
  bool from_local_buffer_vars = true;
  if (index >= input_.local_buffer_vars_size) {
    tilingDataVar = input_.pure_mc_vars[index - input_.local_buffer_vars_size];
    from_local_buffer_vars = false;
  } else {
    tilingDataVar = input_.local_buffer_vars[index];
    from_local_buffer_vars = true;
  }
  auto min_ = tilingDataVar->align;
  auto max_ = CeilDiv(tilingDataVar->upper_bound(tilingDataVar->upper_bound_vars), tilingDataVar->align) * tilingDataVar->align;
  auto step = tilingDataVar->align;
  tilingDataVar->value = 0;
  auto var_value = tilingDataVar->value;
  OP_LOGI(OP_NAME, "PgoSolverGenerateAllTilingDataInner %zu.", ans.size());
)";
  return codes;
}

inline std::string GenPgoSolverGenerateAllTilingDataTail() {
  std::string codes = R"(  while (var_value < max_) {
    if (from_local_buffer_vars) {
      if (step <= step_max && tilingDataVar->value < step_max) {
        tilingDataVar->value = step;
      } else {
        tilingDataVar->value += step;
      }
      var_value = tilingDataVar->value;
      tilingDataVar->value = std::min(max_, tilingDataVar->value);
      step = std::min(step_max, step * 2);
    } else {
      tilingDataVar->value += step;
      var_value = tilingDataVar->value;
      if (tilingDataVar->value > max_) {
        continue;
      }
      step = 1;
    }
    // init 后面的变量
    auto tmp = index + 1;
    while (tmp < input_.local_buffer_vars_size + input_.pure_mc_vars_size) {
      if (tmp >= input_.local_buffer_vars_size) {
        auto tilingDataVarTmp = input_.pure_mc_vars[tmp - input_.local_buffer_vars_size];
        tilingDataVarTmp->value = tilingDataVarTmp->align;
      } else {
        auto tilingDataVarTmp = input_.local_buffer_vars[tmp];
        tilingDataVarTmp->value = tilingDataVarTmp->align;
      }
      tmp += 1;
    }

    if (!from_local_buffer_vars) {
      if (!SatisfyCons(tilingDataVar, ConstraintType::MC_MIXED)) {
        continue;
      }
    } else {
      if (!SatisfyCons(tilingDataVar, ConstraintType::LB_MIXED) || !SatisfyCons(tilingDataVar, ConstraintType::LOCAL_BUFFER)) {
        continue;
      }
    }
    ans_item[index] = tilingDataVar->value;
    PgoSolverGenerateAllTilingDataInner(index + 1, ans_item, ans, step_max);
  }
}
)";
  return codes;
}

inline std::string GenPgoSolverGenerateAllTilingData() {
  std::string TilingDataHead = GenPgoSolverGenerateAllTilingDataHead();
  std::string TilingDataBody = GenPgoSolverGenerateAllTilingDataBody();
  std::string TilingDataTail = GenPgoSolverGenerateAllTilingDataTail();
  return TilingDataHead + TilingDataBody + TilingDataTail;
}

inline std::string GenObjDrivenOptimize() {
  std::string codes = "";
  codes += "  while (!is_tuning && (GetPerf() > input_.perf_threshold) && (input_.corenum_threshold <= 1.0f)) {\n";
  codes += "    OP_LOGI(OP_NAME, \"start tuning, current corenum_threshold: %f\", input_.corenum_threshold);\n";
  codes += "  if (!LocalBufTiling(true)) {\n";
  codes += "    OP_LOGW(OP_NAME, \"autotune local buffer tiling failed\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  OP_LOGI(OP_NAME, \"autotune local buffer tiling success\");\n";
  codes += "  if (!MulticoreTiling()) {\n";
  codes += "    OP_LOGW(OP_NAME, \"autotune multicore tiling failed\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "    input_.corenum_threshold += 0.2;\n";
  codes +="   }\n";
  return codes;
}

inline std::string GenAxesReorderRun() {
  std::string codes = "";
  codes += "bool AxesReorderSolver::Run(const bool is_tuning, const bool enable_auto_tune) {\n";
  codes += "  if (!LocalBufTiling(is_tuning)) {\n";
  codes += "    OP_LOGW(OP_NAME, \"local buffer tiling failed\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  OP_LOGI(OP_NAME, \"local buffer tiling success\");\n";
  codes += "  if (!MulticoreTiling()) {\n";
  codes += "    OP_LOGW(OP_NAME, \"multicore tiling failed\");\n";
  codes += "    return false;\n";
  codes += "  }\n";
  codes += "  OP_LOGI(OP_NAME, \"multicore tiling success\");\n";
  codes += "  if (!enable_auto_tune) {\n";
  codes += "    return true;\n";
  codes += "  }\n";
  codes += GenObjDrivenOptimize();
  codes += "  int32_t used_corenum = 0;\n";
  codes += "  CalRealUsedCoreNum(used_corenum);\n";
  codes += "  if (used_corenum == 1) {\n";
  codes += "    OP_LOGI(OP_NAME, \"used_corenum is 1, start to tune corenum_threshold\");\n";
  codes += "    input_.ub_threshold = 0.0;\n";
  codes += "    input_.corenum_threshold = 0.05;\n";
  codes += "    if (!LocalBufTiling(true)) {\n";
  codes += "      OP_LOGW(OP_NAME, \"local buffer tiling failed\");\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "    if (!MulticoreTiling(true)) {\n";
  codes += "      OP_LOGW(OP_NAME, \"multicore tiling failed\");\n";
  codes += "      return false;\n";
  codes += "    }\n";
  codes += "  }\n";
  codes += "  return true;\n";
  codes += "}\n";
  return codes;
}

inline string GetAxesSolverSolverHead() {
  string general_solver = "";
  general_solver += GenConstraintType();
  general_solver += GenStructDef();
  general_solver += GenVariable();
  general_solver += GenConstraint();
  general_solver += GenTilingVariable();
  general_solver += GenAxesReorderSolverInput();
  general_solver += GenAxesReorderSolver();
  return general_solver;
}

inline string GetAxesSolverSolverFunc() {
  string general_solver = "";
  general_solver += GenInitAllVars();
  general_solver += GenSatisfyCons();
  general_solver += GenTuneNoTailVar();
  general_solver += GenMulticoreTiling();
  general_solver += GenApplyPromptAlign();
  general_solver += GenNaiveLocalBufTiling();
  general_solver += GenBinaryLocalBufTiling();
  general_solver += GenLocalBufTiling();
  general_solver += GenPgoSolverGenerateAllTilingData();
  general_solver += GenAxesReorderRun();
  return general_solver;
}

inline const std::string AXES_SOLVER_CODE_HEAD = GetAxesSolverSolverHead();
inline const std::string AXES_SOLVER_CODE_FUNC = GetAxesSolverSolverFunc();
}
#endif
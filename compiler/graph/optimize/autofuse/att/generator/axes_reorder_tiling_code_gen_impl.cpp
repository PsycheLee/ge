/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "axes_reorder_tiling_code_gen_impl.h"
#include "args_manager.h"
#include "solver_pass_manager.h"
#include "common/checker.h"
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <vector>
#include "base/model_info.h"
#include "att_utils.h"
#include "base_types_printer.h"

namespace att {
namespace  {
constexpr int32_t kMaxEqualOrderAxesCount = 2;
bool IsEnableEqualOrderTiling(const ModelInfo &model_info) {
  std::map<size_t, std::vector<std::string>> order_to_axes;
  for (const auto &arg : model_info.arg_list) {
    if (AttUtils::IsTileSplitAxis(arg)) {
      order_to_axes[arg->order].push_back(arg->name);
    }
  }

  for (const auto &pair : order_to_axes) {
    const std::vector<std::string> &axes = pair.second;
    size_t count = axes.size();
    GE_WARN_ASSERT(
        count <= kMaxEqualOrderAxesCount,
        "[DFX]Equal order tiling algorithm does not support more than %d split axes with same order value, count[%zu]",
        kMaxEqualOrderAxesCount,
        count);
    if (count >= kMaxEqualOrderAxesCount) {
      GELOGI("[DFX]Equal order tiling algorithm enabled for axes: %s, model: %s", DebugString(axes).c_str(),
             model_info.graph_name.c_str());
      return true;
    }
  }
  GELOGI("[DFX]Equal order tiling algorithm disabled for model: %s", model_info.graph_name.c_str());
  return false;
}

bool IsAnyModelEnableEqualOrderTiling(const TilingModelInfo &model_info) {
  for (const auto &info : model_info) {
    if (IsEnableEqualOrderTiling(info)) {
      return true;
    }
  }
  return false;
}

// 辅助函数：获取Group个数并设置到SolverPassManager
size_t GetGroupNumAndSetToSolver(
    const ModelInfo &model_info,
    const std::map<std::pair<size_t, size_t>, size_t> &schedule_result_group_nums,
    SolverPassManager &solver_pass_manager) {
  const auto key = std::make_pair(model_info.schedule_group_ident.asc_graph_id,
                                  model_info.schedule_group_ident.impl_graph_id);
  size_t group_num = 1UL; // 默认值为1
  auto it = schedule_result_group_nums.find(key);
  if (it != schedule_result_group_nums.end()) {
    group_num = it->second;
  }
  solver_pass_manager.SetGroupNum(group_num);
  return group_num;
}

bool EndsWith(const std::string &value, const std::string &suffix) {
  if (value.length() < suffix.length()) {
    return false;
  }
  return value.compare(value.length() - suffix.length(), suffix.length(), suffix) == 0;
}

bool IsContribAnnotationVar(const std::string &var_name) {
  return EndsWith(var_name, "_contrib");
}

bool IsPerfDetailAnnotationVar(const std::string &var_name) {
  return EndsWith(var_name, "_perf");
}

bool IsExeTimeAnnotationVar(const std::string &var_name) {
  return EndsWith(var_name, "_exe_time");
}

bool IsPerfDetailLineVar(const std::string &var_name) {
  return !IsContribAnnotationVar(var_name) && !IsExeTimeAnnotationVar(var_name);
}

bool IsPerfAnnotationVar(const std::string &var_name) {
  return IsContribAnnotationVar(var_name) || IsPerfDetailAnnotationVar(var_name) || IsExeTimeAnnotationVar(var_name);
}

std::vector<std::string> GetRelatedPerfDetailLines(const ArgsManager &args_manager, const Expr &contrib_var) {
  std::vector<std::string> perf_lines;
  std::vector<std::string> exe_time_lines;
  std::set<std::string> seen_names;
  std::set<std::string> visited_exprs;
  const auto related_vars_map = args_manager.GetTernaryOpRelatedVars();
  const auto &ternary_ops = args_manager.GetTernaryOps();
  auto append_detail_line = [&](const std::string &related_name) {
    if (!seen_names.insert(related_name).second) {
      return;
    }
    if (IsExeTimeAnnotationVar(related_name)) {
      exe_time_lines.emplace_back(related_name + ":");
      return;
    }
    if (IsPerfDetailLineVar(related_name)) {
      perf_lines.emplace_back(related_name + ":");
    }
  };
  std::function<void(const Expr &)> collect_related_vars = [&](const Expr &expr) {
    const std::string expr_name = Str(expr);
    if (!visited_exprs.insert(expr_name).second) {
      return;
    }
    if (related_vars_map.find(expr) != related_vars_map.end() || ternary_ops.find(expr) != ternary_ops.end()) {
      for (const auto &free_symbol : expr.FreeSymbols()) {
        append_detail_line(Str(free_symbol));
      }
    }
    const auto related_it = related_vars_map.find(expr);
    if (related_it == related_vars_map.end()) {
      return;
    }
    for (const auto &related_var : related_it->second) {
      collect_related_vars(related_var);
    }
  };
  collect_related_vars(contrib_var);
  if (perf_lines.empty() && exe_time_lines.empty()) {
    const auto contrib_it = ternary_ops.find(contrib_var);
    if (contrib_it == ternary_ops.end()) {
      return {};
    }
    std::vector<Expr> pending_exprs{contrib_var};
    while (!pending_exprs.empty()) {
      const Expr current_expr = pending_exprs.back();
      pending_exprs.pop_back();
      const auto current_it = ternary_ops.find(current_expr);
      if (current_it == ternary_ops.end()) {
        continue;
      }
      const std::string current_expr_str = current_it->second.GetTernaryOpStr();
      for (const auto &[detail_expr, detail_op] : ternary_ops) {
        (void)detail_op;
        const std::string detail_name = Str(detail_expr);
        if (!IsPerfDetailAnnotationVar(detail_name) && !IsExeTimeAnnotationVar(detail_name)) {
          continue;
        }
        if (detail_expr == current_expr || current_expr_str.find(detail_name) == std::string::npos) {
          continue;
        }
        const bool is_new_name = seen_names.insert(detail_name).second;
        if (IsPerfDetailAnnotationVar(detail_name)) {
          perf_lines.emplace_back(detail_name + ":");
          continue;
        }
        if (!is_new_name) {
          continue;
        }
        exe_time_lines.emplace_back(detail_name + ":");
        pending_exprs.emplace_back(detail_expr);
      }
    }
  }
  perf_lines.insert(perf_lines.end(), exe_time_lines.begin(), exe_time_lines.end());
  return perf_lines;
}

std::string GenTensorAnnotation(const ArgsManager &args_manager) {
  std::stringstream ss;
  ss << "  Tensor used for tiling case " << args_manager.GetTilingCaseId() << " is:\n";
  size_t tensor_index = 0UL;
  for (const auto &[expr, name] : args_manager.GetContainerNames()) {
    (void)name;
    ss << "  tensor_" << tensor_index++ << ":" << Str(expr) << "(后续需要补充Tensor计算方法)\n";
  }
  return ss.str();
}

std::string TrimTrailingNewline(std::string text) {
  while (!text.empty() && text.back() == '\n') {
    text.pop_back();
  }
  return text;
}

std::string GenPerfAnnotation(const ArgsManager &args_manager) {
  std::vector<std::pair<std::string, std::vector<std::string>>> grouped_annotations;
  for (const auto &[expr, ternary_op] : args_manager.GetTernaryOps()) {
    (void)ternary_op;
    const std::string var_name = Str(expr);
    if (!IsContribAnnotationVar(var_name)) {
      continue;
    }
    std::vector<std::string> detail_lines = GetRelatedPerfDetailLines(args_manager, expr);
    if (detail_lines.empty()) {
      continue;
    }
    grouped_annotations.emplace_back(var_name + ":", std::move(detail_lines));
  }

  std::stringstream ss;
  ss << "  Exe time & Perf time used for tiling case " << args_manager.GetTilingCaseId() << " is:\n";
  size_t group_index = 0UL;
  for (const auto &grouped_annotation : grouped_annotations) {
    ++group_index;
    ss << "  " << group_index << "." << grouped_annotation.first << "\n";
    for (const auto &detail_line : grouped_annotation.second) {
      ss << "    " << detail_line << "\n";
    }
  }
  return TrimTrailingNewline(ss.str());
}

std::string GenGetPerfAnnotationBlock(const ArgsManager &args_manager) {
  const std::string annotation = TrimTrailingNewline(GenTensorAnnotation(args_manager) + GenPerfAnnotation(args_manager));
  return TrimTrailingNewline(AddAnotationBlock(annotation + "\n", "  "));
}
}

void AxesReorderTilingCodeGenImpl::ConfigureSolverPassManagerCommon(SolverPassManager &solver_pass_manager) {
  solver_pass_manager.SetUBThreshold(config_.ub_threshold);
  solver_pass_manager.SetCoreNumThreshold(config_.corenum_threshold);
  solver_pass_manager.SetEnableMulticoreUBTradeoff(config_.enable_multicore_ub_tradeoff);
  solver_pass_manager.SetEnableAutofusePGO(config_.enable_autofuse_pgo);
  solver_pass_manager.SetAutofusePGOStepMax(config_.pgo_step_max);
  solver_pass_manager.SetVariableReplace(config_.do_variable_replace);
  solver_pass_manager.SetHighPerfTiling(config_.high_precision);
}

ge::Status AxesReorderTilingCodeGenImpl::GenSolverBaseClass() {
  const bool is_enable_equal_order_tiling = IsAnyModelEnableEqualOrderTiling(tiling_model_info_);
  std::string basic_solvers_head = SolverPassManager::GenAxesReorderBaseClassesHead(is_enable_equal_order_tiling);
  tiling_head_.AddLine(basic_solvers_head);
  std::string basic_solvers_func = SolverPassManager::GenAxesReorderBaseClassesFunc(is_enable_equal_order_tiling);
  tiling_func_.AddLine(basic_solvers_func);
  if (config_.enable_autofuse_pgo) {
    std::string pgo_solver_head = SolverPassManager::GenAxesReorderPgoClassesHead(config_.pgo_step_max);
    tiling_head_.AddLine(pgo_solver_head);
    std::string pgo_solver_func = SolverPassManager::GenAxesReorderPgoClassesFunc();
    tiling_func_.AddLine(pgo_solver_func);
  }
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenSolverTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, {args_manager.GetTilingCaseId(), model_info.sub_case_tag},
                                        config_.tiling_data_type_name);
  ConfigureSolverPassManagerCommon(solver_pass_manager);
  solver_pass_manager.SetReservedUbSize(model_info.reserved_ub_size);

  // 获取同一ScheduleResult中的Group个数并设置到SolverPassManager
  size_t group_num = GetGroupNumAndSetToSolver(model_info, schedule_result_group_nums_, solver_pass_manager);
  GELOGI("[DFX] GenSolverTiling: asc_graph_id=%zu, impl_graph_id=%zu, group_num=%zu, group_ids_in_map=%zu",
         model_info.schedule_group_ident.asc_graph_id, model_info.schedule_group_ident.impl_graph_id,
         group_num, schedule_result_group_nums_.size());

  tiling_func_.AddLine(solver_pass_manager.GenAxesReorderClass());
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenDoTiling(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  SolverPassManager solver_pass_manager(args_manager, {args_manager.GetTilingCaseId(), model_info.sub_case_tag},
                                        config_.tiling_data_type_name);
  ConfigureSolverPassManagerCommon(solver_pass_manager);

  // 获取同一ScheduleResult中的Group个数并设置到SolverPassManager
  GetGroupNumAndSetToSolver(model_info, schedule_result_group_nums_, solver_pass_manager);

  solver_pass_manager.SetEnableEqualOrder(IsEnableEqualOrderTiling(model_info));

  GenGetSetTilingImpl(model_info);
  solver_pass_manager.SetInputOutputDef(GenLaunchLikeInputOutputDef());
  solver_pass_manager.SetInputOutputCall(GenLaunchLikeInputOutputDef(false));
  solver_pass_manager.SetIsUniGroup(is_uniq_group_);
  solver_pass_manager.SetTilingDataSubGroupItemName(model_info.schedule_group_ident.GetItemPrefix() + "_tiling_data");
  return GenDoTilingCommon(model_info, solver_pass_manager.GenAxesReorderFunc(arrange_code_));
}

ge::Status AxesReorderTilingCodeGenImpl::GenToolFuncs() {
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenToolFuncs(), "GenToolFuncs failed!");
  tiling_func_.AddLine("inline int64_t CeilDiv(int64_t a, int64_t b)");
  tiling_func_.AddLine("{");
  tiling_func_.AddLine("    int64_t res = a / b;");
  tiling_func_.AddLine("    return (res * b == a) ? res : (res + 1);");
  tiling_func_.AddLine("}");
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenStructCopyDef(), "Generate struct copy.");
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenCacheHashMapDef(), "Generate cache hash map.");
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenTilingImplPublicFunc() {
  std::string data_type = config_.tiling_data_type_name;
  GE_ASSERT_SUCCESS(TilingCodeGenImpl::GenTilingImplPublicFunc(), "Generate tiling public func failed.");
  tiling_func_.AddLine("  virtual void GetTilingData(TilingDataCopy &from_tiling, " + data_type + " &to_tiling) {};");
  tiling_func_.AddLine("  virtual void SetTilingData(" + data_type + " &from_tiling, TilingDataCopy &to_tiling) {};");
  tiling_func_.AddLine("  virtual void SetWorkspaceSize(" + data_type +
  " &tiling_data, std::unordered_map<int64_t, uint64_t> &workspace_map) {};");
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenHardwareCons(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  GE_ASSERT_TRUE(args_manager.Process(false), "Args manager process failed.");
  for (const auto &pair : args_manager.GetTotalHardwareCons(config_.do_variable_replace)) {
    auto iter = kHardwareNameMap.find(pair.first);
    if (iter == kHardwareNameMap.end()) {
      continue;
    }
    tiling_func_.AddLine("  int Get" + iter->second + "(" + config_.tiling_data_type_name + "& tiling_data) {");
    if (iter->second == "ub_size") {
      tiling_func_.AddLine(std::string("    return AxesReorderSolvercase") + model_info.sub_case_tag +
          std::to_string(model_info.tiling_case_id) + "::GetTilingDataUbSizeStatic(tiling_data);");
    } else if (iter->second == "block_dim") {
      tiling_func_.AddLine(std::string("    return AxesReorderSolvercase") + model_info.sub_case_tag +
          std::to_string(model_info.tiling_case_id) + "::GetTilingDataBlockDimStatic(tiling_data);");
    } else {
      tiling_func_.AddLine(GenBufRelatedVars(pair.second, args_manager.GetContainerMap()));
    }
    tiling_func_.AddLine("  }");
    tiling_func_.AddLine("");
  }
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenPipeTypeObj(const ModelInfo &model_info) {
  (void)model_info;
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenGetObj(const ModelInfo &model_info) {
  ArgsManager args_manager(model_info);
  GE_ASSERT_TRUE(args_manager.Process(false), "Args manager process failed.");
  tiling_func_.AddLine(GenGetPerfAnnotationBlock(args_manager));
  tiling_func_.AddLine("  double GetPerf(" + config_.tiling_data_type_name + "& tiling_data) {");
  tiling_func_.AddLine("    return AxesReorderSolvercase" + model_info.sub_case_tag + std::to_string(model_info.tiling_case_id) +
      "::GetTilingDataPerfStatic(PipeType::ALL, tiling_data);");
  tiling_func_.AddLine("  }");
  tiling_func_.AddLine("");
  return ge::SUCCESS;
}

ge::Status AxesReorderTilingCodeGenImpl::GenExtraSummaryInfo(const ModelInfo &model_info,
                                                             const ArgsManager &args_manager,
                                                             std::string &case_info_str) {
  for (const auto &pair : args_manager.GetObjectFunc()) {
    auto iter = kPipetypeNameMap.find(pair.first);
    if (iter != kPipetypeNameMap.end()) {
      tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"[PROF]The value of " + iter->second + " is %f" + case_info_str +
          ".\", AxesReorderSolvercase" + model_info.sub_case_tag + std::to_string(model_info.tiling_case_id) +
          "::GetTilingDataPerfStatic(PipeType::" + iter->second + ", tiling_data));");
    }
  }
  tiling_func_.AddLine("    OP_LOGI(OP_NAME, \"[PROF]The objective value of the tiling data is %f" + case_info_str +
      ".\", AxesReorderSolvercase" + model_info.sub_case_tag + std::to_string(model_info.tiling_case_id) +
      "::GetTilingDataPerfStatic(PipeType::ALL, tiling_data));");
  return ge::SUCCESS;
}
}
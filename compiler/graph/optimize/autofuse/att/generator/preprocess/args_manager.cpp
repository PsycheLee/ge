/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
 */

#include "generator/preprocess/args_manager.h"

#include <string>
#include <queue>
#include <array>

#include "common_utils/log.h"
#include "util/base_types_printer.h"
#include "base/att_const_values.h"
#include "generator/preprocess/args_replace.h"
namespace att {
const int32_t g_defualt_align = 1;

// 变量替换的约束条件：1.只支持变量整除约束以及对齐约束。例如支持x%y,不支持x%(y+1)。
// 2.多级连场景(例如x%y, y%z),要求底层变量对齐值为2的幂次，且变量替换以后z的取值为2的幂次。例如要求z，y都是2的幂次
//   但是允许x为非2的幂次项。
// 替换规则：x = max(m_align, y)*n_x, y = max(y_align, z)*2^n_y, z = z_align * 2^n_z
bool ArgsManager::ReplaceVars(ExprExprMap& replaced_vars, ExprExprMap& replacements)
{
  ArgsReplacer replacer(vars_infos_);
  if (!replacer.DoReplace(model_info_.eq_exprs)) {
    ATTLOGW("Replace failed.");
    return false;
  }
  replacer.GetReplaceResult(replaced_vars, replacements);
  // 变量替换后的结果用于替换约束和目标表达式
  // 对所有表达式做变量替换
  std::map<Expr, Expr> old_to_new_expr_replacement;
  for (auto& expr_pair: replacements) {
    old_to_new_expr_replacement.insert(expr_pair);
  }
  for (auto& hardware_cons : hardware_cons_) {
    hardware_cons.second = hardware_cons.second->Replace(old_to_new_expr_replacement)->Simplify();
  }
  for (auto& pipe_cost : objs_) {
    pipe_cost.second = pipe_cost.second->Replace(old_to_new_expr_replacement)->Simplify();
  }
  for (auto& leq_expr : cut_leq_cons_) {
    leq_expr = leq_expr->Replace(old_to_new_expr_replacement)->Simplify();
  }
  for (auto& eq_expr : cut_eq_cons_) {
    eq_expr = eq_expr->Replace(old_to_new_expr_replacement)->Simplify();
  }
  return true;
}

VarInfo& SetSizeInfo(VarInfo& info, const SymVarInfoPtr& var_info,
                     const AttAxisPtr& arg_axis)
{
  info.align = var_info->align;
  info.scopes = var_info->related_scope;
  if (var_info->max_value != nullptr) {
    info.max_value = var_info->max_value;
  } else {
    Expr max_value;
    for (size_t i = 0; i < arg_axis->orig_axis.size(); i++) {
      if ((arg_axis->orig_axis[i] == nullptr) || (arg_axis->orig_axis[i]->size == nullptr)
          || (arg_axis->orig_axis[i]->size->symbol_expr == nullptr)) {
        ATTLOGW("Axis [%s] ori axis or ori axis size is null.", arg_axis->name.c_str());
        continue;
      }
      if (i > 0) {
        max_value = Mul(max_value, arg_axis->orig_axis[i]->size->symbol_expr);
        continue;
      }
      max_value = arg_axis->orig_axis[i]->size->symbol_expr;
    }
    info.max_value = max_value;
  }
  return info;
}

VarInfo& SetInitSize(VarInfo& info, const bool is_last)
{
  // const 初始值就是变量的值本身
  if (info.is_const_var) {
    info.init_value = IntImm(static_cast<int32_t>(info.const_value));
    return info;
  }
  if (is_last) {
    info.init_value = info.max_value;
  } else {
    info.init_value = IntImm(info.align);
  }
  if (info.init_value == nullptr) {
    ATTLOGW("null init value.");
  }
  return info;
}

VarInfo GetNaiveVarInfo(const AttAxisPtr& arg_axis)
{
  // 内部接口，生成变量替换前的varInfo。arg_axis是否为空由外部判断。
  VarInfo info;
  if (arg_axis->size == nullptr) {
    ATTLOGE(FAILED, "Arg size is nullptr.");
    return info;
  }
  // 判断轴的size类型: variable 还是 const类型
  SymVarInfoPtr size_var_info = std::dynamic_pointer_cast<SymVarInfo>(arg_axis->size);
  SymConstInfoPtr size_const_info = std::dynamic_pointer_cast<SymConstInfo>(arg_axis->size);
  if (size_var_info !=  nullptr) {
    if (arg_axis->axis_pos == AxisPosition::ORIGIN) {
      info.is_input_var = true;
    } else if (arg_axis->axis_pos == AxisPosition::INNER) {
      info.do_search = true;
    }
    // 设置轴的size信息
    info = SetSizeInfo(info, size_var_info, arg_axis);
    info = SetInitSize(info, arg_axis->is_last);
  } else if (size_const_info != nullptr) {
    info.is_const_var = true;
    info.const_value = size_const_info->const_value;
    info = SetInitSize(info, arg_axis->is_last);
  } else {
    ATTLOGE(FAILED, "Arg [%s] size type is not defined.", arg_axis->name.c_str());
  }
  info.is_node_innerest_dim_size = arg_axis->is_node_innerest_dim;
  if (arg_axis->parent_axis != nullptr && arg_axis->parent_axis->size != nullptr) {
    info.parent_size = arg_axis->parent_axis->size->symbol_expr;
  }
  // 获取原始轴的名称
  if (!arg_axis->orig_axis.empty() && arg_axis->orig_axis[0] != nullptr) {
    info.orig_axis_name = arg_axis->orig_axis[0]->name;
  } else if (arg_axis->axis_pos == AxisPosition::ORIGIN) {
    info.orig_axis_name = arg_axis->name;
  }
  return info;
}

ExprInfoMap GetOrigVarInfos(const ModelInfo& model_info)
{
  ExprInfoMap expr_var_map;
  for (const auto& arg_axis : model_info.arg_list) {
    if (arg_axis == nullptr || arg_axis->size == nullptr) {
      ATTLOGE(FAILED, "Arg list contains nullptr.");
      expr_var_map.clear();
      return expr_var_map;
    }
    auto var_info = GetNaiveVarInfo(arg_axis);
    expr_var_map.emplace(arg_axis->size->symbol_expr, var_info);
  }
  // 设置变量相关的等式与不等式
  for (auto& expr_info : expr_var_map) {
    for (const auto& eq_exprs : model_info.eq_exprs) {
      for (const auto& eq_expr : eq_exprs.second) {
        if (eq_expr->ContainVar(expr_info.first)) {
          expr_info.second.cut_eq_cons.emplace_back(eq_expr);
        }
      }
    }
    for (const auto& leq_exprs : model_info.leq_exprs) {
      for (const auto& leq_expr : leq_exprs.second) {
        if (leq_expr->ContainVar(expr_info.first)) {
          expr_info.second.cut_leq_cons.emplace_back(leq_expr);
        }
      }
    }
  }
  return expr_var_map;
}

// 传入的表达式形式为align * new_expr 或者 align*pow(2, new_expr), align为max或者Int,内部逻辑保证
Expr UpdateExprValue(const Expr& orig_value, const Expr& replaced_expr)
{
  Expr new_value;
  if (replaced_expr->GetOpType() == OperationType::OP_MUL) {
    auto args = replaced_expr->GetArgs();
    for (size_t i = 0; i < args.size(); ++i) {
      if (args[i]->GetExprType() == ExprType::EXPR_VARIABLE) {
        new_value = Div(orig_value, args[i ^ 1]);
        return new_value;
      } else if (args[i]->GetOpType() == OperationType::OP_POW) {
        auto base = args[i]->GetArgs()[0];
        new_value = Log(base, Div(orig_value, args[i ^ 1]));
        return new_value;
      }
    }
  }
  ATTLOGW("Replaced expr is not expected true.");
  return new_value;
}

bool ArgsManager::UpdateVarInfos(const ExprExprMap& replaced_vars, const ExprExprMap& replacement)
{
  ExprExprMap ori_to_new_vars_map;
  for (const auto& new_to_ori_var_pair : replaced_vars) {
    ori_to_new_vars_map.emplace(new_to_ori_var_pair.second, new_to_ori_var_pair.first);
  }
  ExprInfoMap replaced_var_infos;
  for (auto& ori_var_info : vars_infos_) {
    auto ori_var = ori_var_info.first;
    if (replacement.find(ori_var) != replacement.end()) {
      VarInfo new_var_info(ori_var_info.second);
      ori_var_info.second.replacement.new_replaced_expr = replacement.at(ori_var);
      // 变量替换以后，原变量移出待求解变量
      ori_var_info.second.do_search = false;
      if (ori_to_new_vars_map.find(ori_var) == ori_to_new_vars_map.end()) {
        ATTLOGE(FAILED, "Var replacement loss");
        return false;
      }
      new_var_info.align = g_defualt_align;
      auto new_var = ori_to_new_vars_map.at(ori_var);
      new_var_info.replacement.orig_expr = ori_var;
      new_var_info.cut_leq_cons.clear();
      new_var_info.cut_eq_cons.clear();
      for (const auto& leq_expr : cut_leq_cons_) {
        if (leq_expr->ContainVar(new_var)) {
          new_var_info.cut_leq_cons.emplace_back(leq_expr);
        }
      }
      for (const auto& eq_expr : cut_eq_cons_) {
        if (eq_expr->ContainVar(new_var)) {
          new_var_info.cut_eq_cons.emplace_back(eq_expr);
        }
      }
      new_var_info.init_value = UpdateExprValue(ori_var_info.second.init_value,
                                                ori_var_info.second.replacement.new_replaced_expr);
      new_var_info.max_value = UpdateExprValue(ori_var_info.second.max_value,
                                                ori_var_info.second.replacement.new_replaced_expr);
      if ((new_var_info.parent_size != nullptr) and
          (replacement.find(new_var_info.parent_size) != replacement.end())) {
        new_var_info.parent_size = replacement.at(new_var_info.parent_size);
      }
      replaced_var_infos.emplace(new_var, new_var_info);
    }
  }
  vars_infos_.insert(replaced_var_infos.begin(), replaced_var_infos.end());
  return true;
}

bool ArgsManager::DoVarsReplace()
{
  if (replacement_done_) {
    return true;
  }
  ExprExprMap replaced_vars;
  ExprExprMap replacement;
  if (!ReplaceVars(replaced_vars, replacement)) {
    ATTLOGW("Replace vars failed.");
    return false;
  }
  replacement_done_ = true;
  if (!UpdateVarInfos(replaced_vars, replacement)) {
    ATTLOGE(FAILED, "Create var after replacement failed.");
    return false;
  }
  return true;
}

void ArgsManager::SetOrigExprs()
{
  hardware_cons_ = model_info_.hardware_cons;
  objs_ = model_info_.objects;
  for (const auto& leq_exprs : model_info_.leq_exprs) {
    cut_leq_cons_.insert(cut_leq_cons_.end(), 
                         leq_exprs.second.begin(), leq_exprs.second.end());
  }
}

bool ArgsManager::Process(bool do_var_replace)
{
  Reset();
  vars_infos_ = GetOrigVarInfos(model_info_);
  SetOrigExprs();
  ExprExprMap replaced_vars;
  ExprExprMap replacement;
  if (do_var_replace) {
    if (!ReplaceVars(replaced_vars, replacement)) {
      ATTLOGW("Replace vars failed.");
      return false;
    }
    replacement_done_ = true;
  }
  // 根据变量替换的结果以及原始变量的信息，新增替换后的变量信息
  if (!UpdateVarInfos(replaced_vars, replacement)) {
    ATTLOGE(FAILED, "Create var after replacement failed.");
    return false;
  }
  return true;
}

std::vector<Expr> ArgsManager::GetSearchableVars() const
{
  std::vector<Expr> searchable_vars;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.do_search) {
      searchable_vars.emplace_back(var_info.first);
    }
  }
  return searchable_vars;
}

std::vector<Expr> ArgsManager::GetSearchableVars(const HardwareDef scope) const
{
  std::vector<Expr> searchable_vars;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.do_search) {
      for (const auto& related_scope : var_info.second.scopes) {
        if (related_scope == scope) {
          searchable_vars.emplace_back(var_info.first);
        }
      }
    }
  }
  return searchable_vars;
}

std::map<Expr, Expr> ArgsManager::GetVarsRelations() const
{
  std::map<Expr, Expr> var_relations;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.replacement.orig_expr != nullptr) {
      var_relations.emplace(var_info.first, var_info.second.replacement.orig_expr);
    }
  }
  return var_relations;
}

std::map<Expr, Expr> ArgsManager::GetExprRelations() const
{
  std::map<Expr, Expr> expr_relations;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.replacement.new_replaced_expr != nullptr) {
      expr_relations.emplace(var_info.first, var_info.second.replacement.new_replaced_expr);
    }
  }
  return expr_relations;
}

std::vector<Expr> ArgsManager::GetInputVars() const
{
  std::vector<Expr> input_vars;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.is_input_var) {
      input_vars.emplace_back(var_info.first);
    }
  }
  return input_vars;
}

std::map<Expr, uint32_t> ArgsManager::GetConstVars() const
{
  std::map<Expr, uint32_t> const_vars;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.is_const_var) {
      const_vars.emplace(var_info.first, var_info.second.const_value);
    }
  }
  return const_vars;
}

std::vector<HardwareDef> ArgsManager::GetRelatedHardware(const Expr& var) const
{
  if (vars_infos_.find(var) != vars_infos_.end()) {
    const auto& var_info = vars_infos_.at(var);
    return var_info.scopes;
  }
  std::vector<HardwareDef> related_hardware;
  return related_hardware;
}

std::map<HardwareDef, Expr> ArgsManager::GetTotalHardwareCons() const
{
  return hardware_cons_;
}

Expr ArgsManager::GetUsedHardwareInfo(const HardwareDef scope) const
{
  if (hardware_cons_.find(scope) != hardware_cons_.end()) {
    return hardware_cons_.at(scope);
  }
  ATTLOGW("Scope : [%s] is not used.", BaseTypeUtils::DumpHardware(scope).c_str());
  return nullptr;
}

Expr ArgsManager::GetObjectFunc() const
{
  Expr res{nullptr};
  for (auto& obj : objs_) {
    if (res != nullptr) {
      res = Max(res, obj.second);
    } else {
      res = obj.second;
    }
  }
  return res;
}

std::string ArgsManager::GetAncestor(const Expr& var) const
{
  if (vars_infos_.find(var) != vars_infos_.end()) {
    return vars_infos_.at(var).orig_axis_name;
  }
  ATTLOGW("Var : [%s] has no ancestor", var->Str().c_str());
  std::string res;
  return res;
}

Expr ArgsManager::GetMaxValue(const Expr& var) const
{
  if (vars_infos_.find(var) != vars_infos_.end()) {
    return vars_infos_.at(var).max_value;
  }
  ATTLOGW("Var : [%s] has no max value", var->Str().c_str());
  return nullptr;
}

Expr ArgsManager::GetDefaultInitValue(const Expr& var) const
{
  if (vars_infos_.find(var) != vars_infos_.end()) {
    return vars_infos_.at(var).init_value;
  }
  ATTLOGW("Var : [%s] has no init value", var->Str().c_str());
  return nullptr;
}

uint32_t ArgsManager::GetVarAlignValue(const Expr& var) const
{
  if (vars_infos_.find(var) == vars_infos_.end()) {
    ATTLOGE(FAILED, "Var : [%s] is not defined", var->Str().c_str());
    return 0;
  }
  return vars_infos_.at(var).align;
}

bool ArgsManager::SetSolvedVars(const std::vector<Expr>& vars)
{
  for (const auto& var : vars) {
      auto& var_info = vars_infos_[var];
      var_info.do_search = false;
      solved_vars_.emplace_back(var);
  }
  return true;
}

std::vector<Expr> ArgsManager::GetSolvedVars() const
{
  return solved_vars_;
}

std::vector<Expr> ArgsManager::GetTotalCutCons() const
{
  std::vector<Expr> res(cut_leq_cons_);
  return res;
}

Expr ArgsManager::GetParentVar(const Expr& var) const
{
  if (vars_infos_.find(var) == vars_infos_.end()) {
    return nullptr;
  }
  return vars_infos_.at(var).parent_size;
}

std::vector<Expr> ArgsManager::GetNodeInnerestDimSizes() const
{
  std::vector<Expr> res;
  for (const auto& var_info : vars_infos_) {
    if (var_info.second.do_search && var_info.second.is_node_innerest_dim_size) {
      res.emplace_back(var_info.first);
    }
  }
  return res;
}

uint32_t ArgsManager::GetTilingCaseId() const
{
  uint32_t tiling_case_id = model_info_.tiling_case_id;
  return tiling_case_id;
}

void ArgsManager::Reset()
{
  vars_infos_.clear();
  hardware_cons_.clear();
  cut_leq_cons_.clear();
  objs_.clear();
}
    
}  // namespace att

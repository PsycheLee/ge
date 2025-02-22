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

#include "general_solver_gen.h"

namespace att {
std::string GetSmoothString(std::string str) {
  std::string ret;
  std::string target = "ceiling";
  size_t pos = 0;
  while ((pos = str.find(target)) != std::string::npos) {
    ret += str.substr(0, pos);
    str.erase(0, pos + target.length());
  }
  ret += str;
  return ret;
}

bool GeneralSolverGen::IsRelated(const Expr &expr) {
  bool related = false;
  for (const auto &arg : search_args_) {
    if (expr->ContainVar(arg)) {
      related = true;
    }
  }
  return related;
}

void GeneralSolverGen::SetSearchArgs(const std::vector<Expr> &search_args) {
  for (const auto &arg : search_args) {
    search_args_.emplace_back(arg);
  }
}

void GeneralSolverGen::SetInputArgs(const std::vector<Expr> &input_args) {
  for (const auto &arg : input_args) {
    input_args_.emplace_back(arg);
    input_align_[arg] = 1;
  }
}

void GeneralSolverGen::SetSolvedArgs(const std::vector<Expr> &solved_args) {
  for (const auto &arg : solved_args) {
    solved_args_.emplace_back(arg);
  }
}

void GeneralSolverGen::SetConstArgs(const std::map<Expr, uint32_t> &const_args) {
  for (const auto &pair : const_args) {
    const_args_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetInputAlign(const std::map<Expr, uint32_t> &input_align) {
  for (const auto &pair : input_align) {
    input_align_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetObj(const std::map<PipeType, Expr> &obj) {
  for (const auto &pair : obj) {
    auto iter = g_pipetype_name_map.find(pair.first);
    if (iter != g_pipetype_name_map.end()) {
      std::string pipetype = iter->second;
      obj_[pipetype] = pair.second;
    }
  }
}

void GeneralSolverGen::SetMaxValue(const std::map<Expr, Expr> &max_value) {
  for (const auto &pair : max_value) {
    max_value_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetMinValue(const std::map<Expr, Expr> &min_value) {
  for (const auto &pair : min_value) {
    min_value_[pair.first] = pair.second;
  }
}
void GeneralSolverGen::SetInitValue(const std::map<Expr, Expr> &init_value) {
  for (const auto &pair : init_value) {
    init_value_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetBufferCons(const std::map<HardwareDef, Expr> &buffer_cons) {
  Expr penalty;
  Expr remain;
  Expr cons_expr;
  Expr hardware_expr;
  std::string hardware_cost;
  for (const auto &pair : buffer_cons) {
    auto iter = g_hardware_name_map.find(pair.first);
    if (iter != g_hardware_name_map.end()) {
      std::string hardware = iter->second;
      hardware_expr = CreateExpr(hardware);
      cons_expr = Sub(pair.second, hardware_expr);
      if (IsRelated(cons_expr)) {
        hardware_cost = hardware;
        remain = Min(cons_expr, CreateExpr(0));
        penalty = Max(cons_expr, CreateExpr(0));

        buffer_cost_[hardware_cost] = cons_expr;
        leq_map_[hardware_cost] = leqs_.size();
        leqs_.emplace_back(cons_expr);
        hardware_args_.emplace_back(hardware_expr);
      }
    }
  }
}

void GeneralSolverGen::SetCutCons(const std::vector<Expr> &cut_cons) {
  uint16_t leq_idx = 1;
  std::string leq_cost;
  for (const auto &cons_expr : cut_cons) {
    if (IsRelated(cons_expr)) {
      leq_cost = "leq" + std::to_string(leq_idx++) + "_cost";
      leq_cost_[leq_cost] = cons_expr;
      leq_map_[leq_cost] = leqs_.size();
      leqs_.emplace_back(cons_expr);
    }
  }
}

void GeneralSolverGen::SetExprRelation(const std::map<Expr, Expr> &expr_relation,
                                       const std::map<Expr, Expr> &vars_relation) {
  for (const auto &pair : expr_relation) {
    expr_relation_[pair.first] = pair.second;
  }
  for (const auto &arg : search_args_) {
    if (arg == nullptr) {
      continue;
    }
    if (vars_relation.find(arg) == vars_relation.end()) {
      expr_relation_[arg] = arg;
    }
  }
}

void GeneralSolverGen::SetInnestDim(const std::vector<Expr> &innest_dim) {
  bool has_found;
  for (const auto &arg : search_args_) {
    if (arg == nullptr) {
      continue;
    }
    has_found = false;
    for (const auto &innest_arg : innest_dim) {
      if (innest_arg != nullptr && arg->Str() == innest_arg->Str()) {
        has_found = true;
        break;
      }
    }
    innest_dim_.push_back(has_found);
  }
}

/*
函数名:FixRange
功能描述:
  定制变量的求解范围,即确定求解过程中变量的上下界
注意:
  目前通用求解器仅支持固定待求解变量而非tiling_data字段的上下界
输入参数:
  var_idx:需要固定的待求解变量的下标
  lower_bound:待求解变量的下界,即待求解变量x>=lower_bound
  upper_bound:待求解变量的上界,即待求解变量x<=upper_bound
*/
void GeneralSolverGen::FixRange(uint64_t var_idx, uint16_t lower_bound, uint16_t upper_bound) {
  if (var_idx < search_args_.size()) {
    max_value_[search_args_[var_idx]] = CreateExpr(upper_bound);
    min_value_[search_args_[var_idx]] = CreateExpr(lower_bound);
  }
}

/*
函数名:FixVar
功能描述:
  将求解变量锁定至固定值
注意:
  目前通用求解器仅支持固定待求解变量而非tiling_data字段
  例如存在tiling_data字段a,待求解变量x0,且有a = pow(2, x0)
  若需要固定a=2,则需要将x固定为1
输入参数:
  var_idx:需要固定的待求解变量的下标
  value:待求解变量的固定值
*/
void GeneralSolverGen::FixVar(uint64_t var_idx, uint32_t value) {
  if (var_idx < search_args_.size()) {
    fixed_args_[var_idx] = value;
    expr_relation_[search_args_[var_idx]] = CreateExpr(value);
  }
}

std::string GeneralSolverGen::GetDoubleVars(const std::string &indent, const std::vector<Expr> &related_expr) {
  std::string codes;
  std::set<std::string> used_args;
  for (size_t i = 0u; i < search_args_.size(); i++) {
    if (search_args_[i] != nullptr) {
      if (fixed_args_.find(i) != fixed_args_.end()) {
        continue;
      }
      for (const auto &expr : related_expr) {
        if (expr->ContainVar(search_args_[i])) {
          used_args.insert(search_args_[i]->Str());
          break;
        }
      }
    }
  }
  for (const auto &arg : used_args) {
    codes += indent + "double " + arg + " = static_cast<double>(vars[" + arg + "_idx]);\n";
  }
  return codes;
}

std::string GeneralSolverGen::GetUIntVars(const std::string &indent) {
  std::string arg;
  std::string codes;
  for (size_t i = 0u; i < search_args_.size(); i++) {
    if (search_args_[i] != nullptr) {
      if (fixed_args_.find(i) == fixed_args_.end()) {
        arg = search_args_[i]->Str();
        codes += indent + "uint64_t " + arg + " = vars[" + arg + "_idx];\n";
      }
    }
  }
  return codes;
}

std::string GeneralSolverGen::GenArgDef(std::vector<Expr> args) {
  std::string codes = "";
  std::string key_arg = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
  for (const auto &arg : args) {
    if (arg != nullptr) {
      if (key_arg != arg->Str()) {
        codes += "        uint64_t " + arg->Str() + ";\n";
      } else {
        codes += "        uint64_t " + arg->Str() + "{0};\n";
      }
    }
  }
  return codes;
}

bool GeneralSolverGen::GenVarDef() {
  uint16_t idx = 0;
  for (size_t i = 0u; i < search_args_.size(); i++) {
    if (search_args_[i] != nullptr) {
      if (fixed_args_.find(i) != fixed_args_.end()) {
        implCodes_ += "        uint64_t " + search_args_[i]->Str() + "{" + std::to_string(fixed_args_[i]) + "};\n";
      } else {
        implCodes_ += "        const int64_t " + search_args_[i]->Str() + "_idx = " + std::to_string(idx++) + ";\n";
      }
    }
  }
  for (const auto &pair : const_args_) {
    if (pair.first != nullptr) {
      implCodes_ += "        uint64_t " + pair.first->GetName() + "{" + std::to_string(pair.second) + "};\n";
    }
  }
  implCodes_ += GenArgDef(input_args_);
  implCodes_ += GenArgDef(hardware_args_);
  implCodes_ += GenArgDef(solved_args_);
  return true;
}

bool GeneralSolverGen::GenFuncDef() {
  implCodes_ += "        double GetObj(uint64_t* vars);\n";
  implCodes_ += "        double GetSmoothObj(uint64_t* vars);\n";
  implCodes_ += "        double GetBuffCost(uint64_t* vars);\n";
  implCodes_ += "        bool CheckLocalValid(double* leqs, int32_t idx);\n";
  implCodes_ += "        void DisplayVarVal(uint64_t* vars);\n";
  implCodes_ += "        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs);\n";
  implCodes_ += "        double GetBuffDiff(uint64_t* vars, double* weight);\n";
  implCodes_ += "        double GetLeqDiff(uint64_t* vars, double* weight);\n";

  for (const auto &pair : buffer_cost_) {
    implCodes_ += "        double Get" + pair.first + "Cost(uint64_t* vars);\n";
    implCodes_ += "        double GetSmooth" + pair.first + "Cost(uint64_t* vars);\n";
  }
  implCodes_ += "        void MapVarVal(uint64_t* vars, " + type_name_ + "& tiling_data);\n";
  implCodes_ +=
      ("        void GetResult(int32_t solution_num, uint64_t* solution, " + type_name_ + "& tiling_data);\n");
  
  implCodes_ += "        bool Init(const SolverInput &input);\n";
  return true;
}

std::string GeneralSolverGen::InitiateArgs(std::vector<Expr> args) {
  std::string codes = "";
  std::string key_arg = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
  for (const auto &arg : args) {
    if (arg != nullptr) {
      if (key_arg != arg->Str()) {
        codes += "            " + arg->Str() + " = tiling_data.get_" + arg->Str() + "();\n";
      }
    }
  }
  return codes;
}

std::string GeneralSolverGen::GenAlignInput(const Expr arg, const std::string indent) {
  std::string codes = "";
  std::string input_align;
  if (arg != nullptr && input_align_[arg] != 1) {
    input_align = std::to_string(input_align_[arg]);
    codes += indent + arg->Str() + " = ((" + arg->Str() + " + " + input_align + " - 1) / " + input_align + ") * " +
             input_align + ";\n";
  }
  return codes;
}

std::string GeneralSolverGen::GenClassAnotataion() {
  uint16_t idx = 0;
  std::string strs = "";
  strs += "用户可以在派生类中重载Run函数,构造自定义的求解算法,即\n";
  strs += "  void bool Run(int32_t &solution_num, uint64_t *solutions) override;\n";
  strs += "其中:\n";
  strs += "  solution_num:int32_t类型的参数,用来输出实际得到的解的个数\n";
  strs += "  solutions:uint64_t类型的数组,指向一块num_var * top_num的内存,算法将可行解放入该空间\n";
  strs += "Run函数可以使用下述函数辅助求解:\n";
  strs += "  bool CheckValid()\n";
  strs += "    用于检测当前解是否为可行解\n";
  strs += "  bool UpdateCurVarVal(uint64_t value, int32_t idx)\n";
  strs += "    将下标为idx的待求解变量改为value,同时更新cons_info_->leqs中的值\n";
  strs += "  bool RecordBestVarVal()\n";
  strs += "    待求解变量的当前值所对应的目标函数寻优\n";
  strs += "Run函数可以使用下述参数辅助求解:\n";
  strs += "  cons_info_->leqs, double类型的数组, 用于记录不等式约束的函数值, 其下标含义如下:\n";
  for (size_t j = 0u; j < leqs_.size(); j++) {
    strs += "    cons_info_->leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + "\n";
  }
  strs += "  var_info_->cur_vars, uint64_t类型的数组, 用于记录待求解变量的当前值, 其下标含义如下:\n";
  for (size_t j = 0u; j < search_args_.size(); j++) {
    if (fixed_args_.find(j) != fixed_args_.end()) {
      strs += "    var_info_->cur_vars[" + std::to_string(idx++) + "] = " + search_args_[j]->Str() + "\n";
    }
  }
  strs += "  var_info_->upper_bound, uint64_t类型的数组, 用于记录待求解变量的上界\n";
  strs += "  var_info_->lower_bound, uint64_t类型的数组, 用于记录待求解变量的下界\n";
  return AddAnotationBlock(strs);
}

bool GeneralSolverGen::GenClassDef() {
  std::string str_arg;
  std::string construct_func;
  implCodes_ += GenClassAnotataion();
  implCodes_ += "class GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += " : public GeneralSolver<";
  implCodes_ += "GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += ">\n";
  implCodes_ += "{\n";

  implCodes_ += "    public:\n";
  construct_func = "explicit GeneralSolver";
  construct_func += tiling_case_id_;
  construct_func += "(SolverConfig& config, " + type_name_ + "& tiling_data) {\n";
  construct_func += "            solver_config_ = config;\n";
  construct_func += InitiateArgs(input_args_);
  construct_func += InitiateArgs(hardware_args_);
  construct_func += InitiateArgs(solved_args_);
  for (const auto &arg : input_args_) {
    construct_func += GenAlignInput(arg, "            ");
  }
  construct_func += "        }\n";
  implCodes_ += "        " + construct_func + "\n";
  GenFuncDef();
  implCodes_ += "    private:\n";
  GenVarDef();
  implCodes_ += "};\n";
  return true;
}

Expr GeneralSolverGen::GenFuncExpr(FuncType func_type) {
  Expr penalty;
  Expr expression;
  Expr expr = nullptr;
  if (func_type == FuncType::OBJ) {
    for (const auto &pair : obj_) {
      expression = CreateExpr(pair.first);
      if (expr != nullptr) {
        expr = Max(expr, expression);
      } else {
        expr = expression;
      }
    }
  } else if (func_type == FuncType::BUFFER) {
    expr = CreateExpr(0);
    for (const auto &pair : buffer_cost_) {
      expression = CreateExpr(pair.first + "_cost");
      penalty = Min(expression, CreateExpr(0));
      expr = Add(expr, Mul(penalty, penalty));
    }
  }
  return expr;
}

bool GeneralSolverGen::GenBuffFunc() {
  std::string strs;
  for (const auto &pair : buffer_cost_) {
    strs = "";
    strs += "函数名:Get" + pair.first + "Cost(重要函数)\n";
    strs += "功能描述:\n";
    strs += "  根据待求解变量值" + pair.first + "缓存占用信息(occupy-buff)\n";
    strs += "输入参数:\n";
    strs += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    implCodes_ += AddAnotationBlock(strs);
    implCodes_ += "inline double GeneralSolver";
    implCodes_ += tiling_case_id_;
    implCodes_ += "::Get" + pair.first + "Cost(uint64_t* vars)\n";
    implCodes_ += "{\n";
    implCodes_ += GetDoubleVars("    ", {pair.second});
    implCodes_ += "    return " + pair.second->Str() + ";\n";
    implCodes_ += "}\n";
    implCodes_ += "\n";

    strs = "";
    strs += "函数名:GetSmooth" + pair.first + "Cost(重要函数)\n";
    strs += "功能描述:\n";
    strs += "  根据待求解变量值" + pair.first + "的平滑化缓存占用信息\n";
    strs += "  与Get" + pair.first + "Cost函数相比,整除运算被替换为浮点数的除法运算\n";
    strs += "输入参数:\n";
    strs += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    implCodes_ += AddAnotationBlock(strs);
    implCodes_ += "inline double GeneralSolver";
    implCodes_ += tiling_case_id_;
    implCodes_ += "::GetSmooth" + pair.first + "Cost(uint64_t* vars)\n";
    implCodes_ += "{\n";
    implCodes_ += GetDoubleVars("    ", {pair.second});
    implCodes_ += "    return " + GetSmoothString(pair.second->Str()) + ";\n";
    implCodes_ += "}\n";
    implCodes_ += "\n";
  }
  return true;
}

bool GeneralSolverGen::GenSubFunc(const std::map<std::string, Expr> &funcs) {
  for (const auto &pair : funcs) {
    if (pair.second == nullptr) {
      continue;
    }
    implCodes_ += "    double " + pair.first + " = " + pair.second->Str() + ";\n";
    implCodes_ += "    OP_LOGD(OP_NAME, \"" + pair.first + " = %f\", " + pair.first + ");\n";
  }
  return true;
}

bool GeneralSolverGen::GenBuffExpr() {
  for (const auto &pair : buffer_cost_) {
    implCodes_ += "    double " + pair.first + "_cost = Get" + pair.first + "Cost(vars);\n";
  }
  return true;
}

std::string GeneralSolverGen::GenAnnotation(FuncType func_type) {
  std::string strs = "";
  if (func_type == FuncType::OBJ) {
    strs += "函数名:GetObj(重要函数)\n";
    strs += "功能描述:\n";
    strs += "  根据待求解变量值输出目标函数\n";
    strs += "输入参数:\n";
    strs += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
  } else if (func_type == FuncType::BUFFER) {
    strs += "函数名:GetBuffCost(重要函数)\n";
    strs += "功能描述:\n";
    strs += "  根据待求解变量值输出缓存占用信息的罚函数(sigma(min(0, occupy-buff)^2))\n";
    strs += "  该函数用于量化解在缓存占用方面的质量\n";
    strs += "输入参数:\n";
    strs += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
  }
  return AddAnotationBlock(strs);
}

bool GeneralSolverGen::GenGetFunc(FuncType func_type) {
  std::string func_name;
  Expr expr = nullptr;
  std::vector<Expr> funcs;
  if (func_type == FuncType::OBJ) {
    func_name = "GetObj";
  } else if (func_type == FuncType::BUFFER) {
    func_name = "GetBuffCost";
  }
  expr = GenFuncExpr(func_type);
  implCodes_ += GenAnnotation(func_type);
  implCodes_ += "inline double GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += "::";
  implCodes_ += func_name;
  implCodes_ += "(uint64_t* vars)\n";
  implCodes_ += "{\n";
  if (expr != nullptr) {
    if (func_type == FuncType::OBJ) {
      for (const auto &pair : obj_) {
        if (pair.second == nullptr) {
          continue;
        }
        funcs.emplace_back(pair.second);
      }
      implCodes_ += GetDoubleVars("    ", funcs);
      GenSubFunc(obj_);
    } else if (func_type == FuncType::BUFFER) {
      GenBuffExpr();
    }
    implCodes_ += "    return " + expr->Str() + ";\n";
  } else {
    implCodes_ += "    return 0;\n";
  }
  implCodes_ += "}\n";
  return true;
}

bool GeneralSolverGen::GenGetSmoothObj() {
  Expr expr = GenFuncExpr(FuncType::OBJ);
  std::string strs = "";
  std::string pipe_strs = "";
  std::vector<Expr> related_expr;
  strs += "函数名:GetSmoothObj(重要函数)\n";
  strs += "功能描述:\n";
  strs += "  根据待求解变量值输出平滑化目标函数\n";
  strs += "  与GetObj函数相比,整除运算被替换为浮点数的除法运算\n";
  implCodes_ += AddAnotationBlock(strs);
  implCodes_ += "inline double GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += "::GetSmoothObj(uint64_t* vars)\n";
  implCodes_ += "{\n";
  if (expr != nullptr) {
    for (const auto &pair : obj_) {
      if (pair.second == nullptr) {
        continue;
      }
      related_expr.emplace_back(pair.second);
      pipe_strs += "    double " + pair.first + " = " + GetSmoothString(pair.second->Str()) + ";\n";
    }
    implCodes_ += GetDoubleVars("    ", related_expr);
    implCodes_ += pipe_strs;
    implCodes_ += "    return " + expr->Str() + ";\n";
  } else {
    implCodes_ += "    return 0;\n";
  }
  implCodes_ += "}\n";
  return true;
}

std::string GeneralSolverGen::GenDiffAnnotation(FuncType func_type) {
  std::string strs = "";
  if (func_type == FuncType::BUFFER) {
    strs += "函数名:GetBuffDiff(重要函数)\n";
    strs += "功能描述:\n";
    strs += "  获取缓冲占用加权差分值,计算平滑缓冲占用的差分\n";
    strs += "  输出的计算公式为sigma_j(delta_{var_i}(g_j(var))) * g_j(var))\n";
    strs += "  其中g_j为第j个缓冲占用不等式,delta_{var_i}(g_j(var))为g_j(var)沿var_i方向更新一个单位后的变化值\n";
    strs += "  该函数用于确定变量沿缓冲占用增大的更新方向\n";
    strs += "输入参数:\n";
    strs += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    strs += "  weight:一个长度为num_leq的数组,代表了每个缓冲占用的权值\n";
  } else if (func_type == FuncType::LEQ) {
    strs += "函数名:GetLeqDiff(重要函数)\n";
    strs += "功能描述:\n";
    strs += "  获取不等式约束的加权差分值,计算平滑的不等式函数的差分,权值为实际不等式函数值\n";
    strs += "  输出的计算公式为sigma_j(delta_{var_i}(f_j(var))) * f_j(var))\n";
    strs += "  其中f_j为第j个不等式约束式,delta_{var_i}(f_j(var))为f_j(var)沿var_i方向更新一个单位后的变化值\n";
    strs += "  该函数用于确定变量从可行域外侧沿不等式边界方向移动的更新方向\n";
    strs += "输入参数:\n";
    strs += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
    strs += "  weight:一个长度为num_leq的数组,代表了每个缓冲占用的权值\n";
  }
  return AddAnotationBlock(strs);
}

std::string GeneralSolverGen::GetWeightedDiff(FuncType func_type) {
  std::string idx;
  std::string ret_expr = "";
  std::vector<Expr> funcs;
  std::vector<std::string> ret_exprs;
  if (func_type == FuncType::LEQ) {
    for (const auto &pair : leq_cost_) {
      if (pair.second == nullptr) {
        continue;
      }
      funcs.emplace_back(pair.second);
    }
    implCodes_ += GetDoubleVars("    ", funcs);
  }
  for (const auto &pair : buffer_cost_) {
    idx = std::to_string(leq_map_[pair.first]);
    if (func_type == FuncType::LEQ) {
      implCodes_ += "    double " + pair.first + "_cost = weight[" + idx + "] > 0 ? " + "GetSmooth" + pair.first + "Cost(vars) * weight[" + idx + "] : 0;\n";
    } else {
      implCodes_ += "    double " + pair.first + "_cost = weight[" + idx + "] < 0 ? " + "GetSmooth" + pair.first + "Cost(vars) * weight[" + idx + "] : 0;\n";
    }
    ret_exprs.emplace_back(pair.first + "_cost");
  }
  if (func_type == FuncType::LEQ) {
    for (const auto &pair : leq_cost_) {
      idx = std::to_string(leq_map_[pair.first]);
        implCodes_ += "    double " + pair.first + " = weight[" + idx + "] > 0 ? " + GetSmoothString(pair.second->Str()) + " * weight[" + idx + "] : 0;\n";
      ret_exprs.emplace_back(pair.first);
    }
  }
  if (ret_exprs.size() == 0) {
    ret_expr = "0";
  } else {
    for (size_t i = 0; i < ret_exprs.size(); ++i) {
      ret_expr += ((i != 0) ? " + " : "") + ret_exprs[i];
    }
  }
  return ret_expr;
}

bool GeneralSolverGen::GenGetWeightedDiff(FuncType func_type) {
  std::string func_name;
  if (func_type == FuncType::BUFFER) {
    func_name = "GetBuffDiff";
  } else if (func_type == FuncType::LEQ) {
    func_name = "GetLeqDiff";
  } else {
    return false;
  }
  implCodes_ += GenDiffAnnotation(func_type);
  implCodes_ += "inline double GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += "::";
  implCodes_ += func_name;
  implCodes_ += "(uint64_t* vars, double* weight)\n";
  implCodes_ += "{\n";
  std::string ret_expr = GetWeightedDiff(func_type);
  implCodes_ += "    return " + ret_expr + ";\n";
  implCodes_ += "}\n";
  return true;
}

bool GeneralSolverGen::GetLeqInfo(int32_t i, std::string &local_valid_func, std::string &update_func) {
  std::string temp;
  if (i == 0) {
    temp = "    if (idx == " + search_args_[i]->Str() + "_idx) {\n";
  } else {
    temp = "    } else if (idx == " + search_args_[i]->Str() + "_idx) {\n";
  }
  local_valid_func += temp;
  update_func += temp;
  temp = "";
  for (size_t j = 0u; j < leqs_.size(); j++) {
    if (leqs_[j] != nullptr) {
      if (leqs_[j]->ContainVar(search_args_[i])) {
        temp += temp.empty() ? "" : " && ";
        temp += "leqs[" + std::to_string(j) + "] <= 0";
        update_func += "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
      }
    }
  }
  if (temp.size() > 0) {
    local_valid_func += "        return " + temp + ";\n";
  } else {
    local_valid_func += "        return true;\n";
  }
  return true;
}

bool GeneralSolverGen::GenLeqInfo() {
  std::string local_valid_func;
  std::string update_func;
  std::string update_strs;
  std::vector<Expr> funcs;
  local_valid_func = "inline bool GeneralSolver";
  local_valid_func += tiling_case_id_;
  local_valid_func += "::CheckLocalValid(double* leqs, int32_t idx)\n{\n";
  update_func = "inline void GeneralSolver";
  update_func += tiling_case_id_;
  update_func += "::UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs)\n{\n";
  for (size_t i = 0u; i < search_args_.size(); i++) {
    if (fixed_args_.find(i) == fixed_args_.end()) {
      GetLeqInfo(i, local_valid_func, update_strs);
    }
  }
  update_strs += "    } else if (idx == -1) {\n";
  for (size_t j = 0u; j < leqs_.size(); j++) {
    if (leqs_[j] == nullptr) {
      continue;
    }
    funcs.emplace_back(leqs_[j]);
    update_strs += "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
  }
  update_func += GetDoubleVars("    ", funcs);
  update_func += update_strs;
  local_valid_func += "    }\n";
  local_valid_func += "    return true;\n}\n\n";
  update_func += "    }\n}\n\n";
  implCodes_ += local_valid_func;
  implCodes_ += update_func;
  return true;
}

bool GeneralSolverGen::GenMapVarVal() {
  implCodes_ += "inline void GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += "::MapVarVal(uint64_t* vars, " + type_name_ + "& tiling_data)\n{\n";
  implCodes_ += GetUIntVars("    ");
  implCodes_ += "    OP_LOGD(OP_NAME, \"The output of the solver for tilingCaseId " + tiling_case_id_ + " is:\");\n";
  for (const auto &pair : expr_relation_) {
    if (pair.first == nullptr || pair.second == nullptr) {
      continue;
    }
    implCodes_ += "    tiling_data.set_" + pair.first->Str() + "(static_cast<uint64_t>(" + pair.second->Str() + "));\n";
    implCodes_ += "    OP_LOGD(OP_NAME, \"" + pair.first->Str() + " = %u\", tiling_data.get_" + pair.first->Str() + "());\n";
  }
  implCodes_ += "}\n\n";
  return true;
}

bool GeneralSolverGen::GenInit() {
  implCodes_ += "inline bool GeneralSolver" + tiling_case_id_ + "::Init(const SolverInput &input) {\n";
  std::set<std::string> arg_list;
  for (const auto& arg : hardware_args_) {
    arg_list.insert(arg->Str());
  }
  for (const auto& arg : input_args_) {
    arg_list.insert(arg->Str());
  }
  for (const auto& pair : const_args_) {
    arg_list.insert(pair.first->Str());
  }
  std::string block_arg = BaseTypeUtils::DumpHardware(HardwareDef::CORENUM);
  if (arg_list.find(block_arg) != arg_list.end()) {
    implCodes_ += "    " + block_arg + " = input.corenum;\n";
  }
  implCodes_ += "    return GeneralSolver::Init(input);\n";
  implCodes_ += "}\n";
  return true;
}

bool GeneralSolverGen::GenDisplayVarVal() {
  implCodes_ += "inline void GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += "::DisplayVarVal(uint64_t* vars)\n{\n";
  implCodes_ += GetUIntVars("    ");
  for (const auto &pair : expr_relation_) {
    if (pair.first == nullptr || pair.second == nullptr) {
      continue;
    }
    implCodes_ +=
        "    OP_LOGD(OP_NAME, \"" + pair.first->Str() + " = %lu\", static_cast<uint64_t>(" + pair.second->Str() + "));\n";
  }
  implCodes_ += "}\n\n";
  return true;
}

bool GeneralSolverGen::GenGetResult() {
  implCodes_ += "inline void GeneralSolver";
  implCodes_ += tiling_case_id_;
  implCodes_ += "::GetResult(int32_t solution_num, uint64_t* solution, " + type_name_ + "& tiling_data)\n{\n";
  implCodes_ += "    if (solution_num > 0) {\n";
  implCodes_ += "        OP_LOGD(OP_NAME, \"Filling tilingdata for " + tiling_case_id_ + ".\");\n";
  implCodes_ += "        OP_LOGD(OP_NAME, \"Estimate the occupy.\");\n";
  for (const auto &pair : buffer_cost_) {
    implCodes_ += "        OP_LOGD(OP_NAME, \"" + pair.first + " = %ld\", static_cast<uint64_t>(Get" + pair.first + "Cost(solution) + " + pair.first + "));\n";
  }
  implCodes_ += "        OP_LOGD(OP_NAME, \"Simulate the cost.\");\n";
  implCodes_ += "        OP_LOGD(OP_NAME, \"Objective value for " + tiling_case_id_ + " is %f.\", GetObj(solution));\n";
  implCodes_ += "        MapVarVal(solution, tiling_data);\n";
  implCodes_ += "    }\n";
  implCodes_ += "}\n\n";
  return true;
}

std::string GeneralSolverGen::GenDTInit() {
  std::string codes;
  // codes += "  #ifndef DISABLE_DT\n";
  uint32_t input_num = 0u;
  for (const auto &arg : input_args_) {
    if (arg != nullptr) {
      input_num += 1u;
    }
  }
  codes += "    std::array<uint64_t, " + std::to_string(input_num) + "> feature_vector;\n";
  codes += "    std::array<uint64_t, " + std::to_string(search_args_.size()) + "> dt_outputs;\n";
  uint32_t idx = 0u;
  for (const auto &arg : input_args_) {
    if (arg != nullptr) {
      codes += "    feature_vector[" + std::to_string(idx) + "] = tiling_data.get_" + arg->Str() + "();\n";
      idx++;
    }
  }
  codes += "    tiling" + tiling_case_id_ + "::AttDTInit(feature_vector, dt_outputs);\n";
  for (uint32_t i = 0u; i < search_args_.size(); i++) {
    codes += "    init_vars[" + std::to_string(i) + "] = std::min(std::max(dt_outputs[" + std::to_string(i) +
             "], lower_bound[" + std::to_string(i) + "]), upper_bound[" + std::to_string(i) + "]);\n";
  }
  // codes += "  #endif\n";
  return codes;
}

std::string GeneralSolverGen::InitiateValue() {
  const uint32_t init_offset = 4;
  std::vector<std::string> upper_expr;
  std::vector<std::string> lower_expr;
  std::vector<std::string> init_expr;
  std::vector<std::string> update_last;
  std::string codes;
  size_t num_var = search_args_.size();
  for (size_t i = 0u; i < num_var; i++) {
    if (min_value_[search_args_[i]] == nullptr || max_value_[search_args_[i]] == nullptr) {
      continue;
    }
    if (fixed_args_.find(i) == fixed_args_.end()) {
      std::string max_value_str = "static_cast<uint64_t>(" + max_value_[search_args_[i]]->Str() + ")";
      upper_expr.emplace_back(max_value_str);
      lower_expr.emplace_back("static_cast<uint64_t>(" + min_value_[search_args_[i]]->Str() + ")");
      init_expr.emplace_back(
          init_value_.empty() ? max_value_str : ("static_cast<uint64_t>(" + init_value_[search_args_[i]]->Str() + ")"));
      update_last.emplace_back(innest_dim_[i] ? "true" : "false");
    }
  }
  codes += AddAnotationLine("可修改参数:待求解变量的上界,过大的上界将导致搜索范围与耗时增加,过小的上界更有可能获得较差的局部最优解\n", "    ");
  for (size_t i = 0u; i < upper_expr.size(); i++) {
    codes += "    uint_space[" + std::to_string(i) + "] = " + upper_expr[i] + ";\n";
  }
  codes += AddAnotationLine("可修改参数:待求解变量的下界,过小的下界将导致搜索范围与耗时增加,过大的下界更有可能获得较差的局部最优解\n", "    ");
  for (size_t i = 0u; i < lower_expr.size(); i++) {
    codes += "    uint_space[" + std::to_string(i + upper_expr.size()) + "] = " + lower_expr[i] + ";\n";
  }
  codes += AddAnotationLine("可修改参数:待求解变量的初始值,算法趋向于求初始值附近的局部最优解\n", "    ");
  for (size_t i = 0u; i < init_expr.size(); i++) {
    codes += "    uint_space[" + std::to_string(i + init_offset * upper_expr.size()) + "] = " + init_expr[i] + ";\n";
  }
  codes += "    uint64_t* upper_bound = uint_space;\n";
  codes += "    uint64_t* lower_bound = uint_space + " + std::to_string(num_var) + ";\n";
  codes += "    uint64_t* init_vars = uint_space + " + std::to_string(init_offset * num_var) + ";\n";
  if (open_dt_ && !training_) {
    codes += GenDTInit();
  }
  codes += AddAnotationLine("可修改参数:最后更新的待求解变量,设置为true的对应变量会更接近初始值\n", "    ");
  for (size_t i = 0u; i < update_last.size(); i++) {
    codes += "    bool_space[" + std::to_string(i) + "] = " + update_last[i] + ";\n";
  }
  return codes;
}

bool GeneralSolverGen::CheckUseful(Expr arg) {
  bool used = false;
  for (const auto pair : min_value_) {
    if (pair.second->ContainVar(arg)) {
      used = true;
    }
  }
  for (const auto &pair : max_value_) {
    if (pair.second->ContainVar(arg)) {
      used = true;
    }
  }
  for (const auto &pair : init_value_) {
    if (pair.second->ContainVar(arg)) {
      used = true;
    }
  }
  return used;
}

std::string GeneralSolverGen::InitiateDefArgs(std::vector<Expr> args) {
  bool used;
  std::string codes = "";
  for (const auto &arg : args) {
    if (CheckUseful(arg)) {
      codes += "    uint64_t " + arg->Str() + " = tiling_data.get_" + arg->Str() + "();\n";
    }
  }
  return codes;
}

std::string GeneralSolverGen::InitiateDefInputs() {
  bool used;
  std::string codes = "";
  for (const auto &arg : input_args_) {
    if (arg != nullptr && CheckUseful(arg)) {
      codes += "    uint64_t " + arg->Str() + " = tiling_data.get_" + arg->Str() + "();\n";
      codes += GenAlignInput(arg, "    ");
    }
  }
  return codes;
}

std::string GeneralSolverGen::InitiateMemoryPool() {
  std::string codes;
  codes += "    size_t uint_size = 6 * static_cast<size_t>(num_var) * sizeof(uint64_t);\n";
  codes += "    size_t double_size = 2 * static_cast<size_t>(num_leq + num_var) * sizeof(double);\n";
  codes += "    size_t bool_size = 2 * static_cast<size_t>(num_var) * sizeof(bool);\n";
  codes += "    size_t VarVal_size = sizeof(VarVal) + (sizeof(uint64_t) * static_cast<size_t>(num_var));\n";
  codes += "    size_t total_VarVal_size = static_cast<size_t>(2 * cfg_top_num + 1) * VarVal_size;\n";
  codes += "    size_t ret_size = static_cast<size_t>(num_var * cfg_top_num) * sizeof(uint64_t);\n";
  codes += "    size_t visited_size = static_cast<size_t>(num_var * cfg_iterations) * sizeof(uint64_t);\n";
  codes += "    void* memory_pool = malloc(uint_size + double_size + bool_size"
                    " + sizeof(VarInfo) + sizeof(ConsInfo)"
                    " + sizeof(Momentum) + total_VarVal_size + sizeof(Result)"
                    " + ret_size + visited_size + sizeof(VisitedNode));\n";
  codes += "    size_t offset_uint = 0;\n";
  codes += "    size_t offset_double = offset_uint + uint_size;\n";
  codes += "    size_t offset_bool = offset_double + double_size;\n";
  codes += "    size_t offset_var_info = offset_bool + bool_size;\n";
  codes += "    size_t offset_cons_info = offset_var_info + sizeof(VarInfo);\n";
  codes += "    size_t offset_momentum = offset_cons_info + sizeof(ConsInfo);\n";
  codes += "    size_t offset_varVal = offset_momentum + sizeof(Momentum);\n";
  codes += "    size_t offset_temp = offset_varVal + VarVal_size;\n";
  codes += "    size_t offset_solution = offset_temp + cfg_top_num * VarVal_size;\n";
  codes += "    size_t offset_result = offset_solution + cfg_top_num * VarVal_size;\n";
  codes += "    size_t offset_ret = offset_result + sizeof(Result);\n";
  codes += "    size_t offset_visited = offset_ret + ret_size;\n";
  codes += "    size_t offset_node = offset_visited + visited_size;\n";
  return codes;
}

std::string GeneralSolverGen::GenMemoryPool() {
  std::string codes;
  codes += InitiateMemoryPool();
  codes += "    uint64_t* uint_space = (uint64_t*)((char*)memory_pool + offset_uint);\n";
  codes += "    double* double_space = (double*)((char*)memory_pool + offset_double);\n";
  codes += "    bool* bool_space = (bool*)((char*)memory_pool + offset_bool);\n";
  codes += InitiateValue();
  codes += "    VarInfo* var_info = (VarInfo*)((char*)memory_pool + offset_var_info);\n";
  codes += "    ConsInfo* cons_info = (ConsInfo*)((char*)memory_pool + offset_cons_info);\n";
  codes += "    Momentum* momentum = (Momentum*)((char*)memory_pool + offset_momentum);\n";
  codes += "    VarVal* varval;\n";
  codes += "    size_t offset;\n";
  codes += "    for (uint64_t i = 0u; i < 2 * cfg_top_num + 1; i++) {\n";
  codes += "        offset = offset_varVal + i * VarVal_size;\n";
  codes += "        varval = (VarVal*)((char*)memory_pool + offset);\n";
  codes += "        varval->var_num = num_var;\n";
  codes += "        varval->vars = (uint64_t*)((char*)memory_pool + offset + sizeof(VarVal));\n";
  codes += "    }\n";
  codes += "    Result* result = (Result*)((char*)memory_pool + offset_result);\n";
  codes += "    uint64_t* solution = (uint64_t*)((char*)memory_pool + offset_ret);\n";
  codes += "    uint64_t* visited_head = (uint64_t*)((char*)memory_pool + offset_visited);\n";
  codes += "    VisitedNode* visited_node = (VisitedNode*)((char*)memory_pool + offset_node);\n";
  
  codes += "    var_info->SetVarInfo(num_var, uint_space, bool_space);\n";
  codes += "    cons_info->SetConsInfo(num_leq, double_space);\n";
  codes += "    momentum->SetMomentum(num_var, num_leq, double_space, bool_space);\n";
  codes += "    result->SetResult(cfg_top_num, num_var, (VarVal*)((char*)memory_pool + offset_varVal),"
                    "((char*)memory_pool + offset_temp), ((char*)memory_pool + offset_solution));\n";
  codes += "    visited_node->SetVisitedNode(num_var, visited_head);\n";
  return codes;
}

bool GeneralSolverGen::CreateInput() {
  uint32_t idx = 0;
  std::string add_log;
  std::string arg_name;
  std::string search_arg_str;
  invokeCodes_ += AddAnotationLine("以下参数若未注明是可修改参数,则不建议修改\n", "    ");
  invokeCodes_ += InitiateDefInputs();
  invokeCodes_ += InitiateDefArgs(hardware_args_);
  invokeCodes_ += InitiateDefArgs(solved_args_);
  invokeCodes_ += AddAnotationLine("由modelinfo传入的待求解变量个数\n", "    ");
  invokeCodes_ += "    int32_t num_var = " + std::to_string(search_args_.size() - fixed_args_.size()) + ";\n";
  invokeCodes_ += AddAnotationLine("由modelinfo传入的不等式约束个数\n", "    ");
  invokeCodes_ += "    int32_t num_leq = " + std::to_string(leqs_.size()) + ";\n";
  for (size_t i = 0u; i < search_args_.size(); i++) {
    if (search_args_[i] != nullptr) {
      if (fixed_args_.find(i) == fixed_args_.end()) {
        arg_name = search_args_[i]->Str();
        search_arg_str += (idx == 0 ? "" : ", ") + arg_name;
        add_log += "    OP_LOGD(OP_NAME, \"" + arg_name + "->init value: %lu, range: [%lu, %lu].\", init_vars[" +
                   std::to_string(idx) + "], lower_bound[" + std::to_string(idx) + "], upper_bound[" +
                   std::to_string(idx) + "]);\n";
        ++idx;
      }
    }
  }
  invokeCodes_ += "    OP_LOGD(OP_NAME, \"The number of variable is %d(" + search_arg_str +
                  "), the number of constraints is %d.\", num_var, num_leq);\n";
  invokeCodes_ += AddAnotationLine("初始化解的个数为0\n", "    ");
  invokeCodes_ += "    int32_t solution_num = 0;\n";
  invokeCodes_ += GenMemoryPool();
  invokeCodes_ += AddAnotationLine("通用求解器的输入参数\n", "    ");
  invokeCodes_ += "    SolverInput input;\n";
  invokeCodes_ += "    input.corenum = corenum_;\n";
  invokeCodes_ += "    input.var_info = var_info;\n";
  invokeCodes_ += "    input.cons_info = cons_info;\n";
  invokeCodes_ += "    input.momentum = momentum;\n";
  invokeCodes_ += "    input.result = result;\n";
  invokeCodes_ += "    input.visited_node = visited_node;\n";
  invokeCodes_ += add_log;
  invokeCodes_ += "\n";
  return true;
}

bool GeneralSolverGen::RunSolver(bool is_dt) {
  std::string class_name = "GeneralSolver" + tiling_case_id_;
  invokeCodes_ += "    std::shared_ptr<"+ class_name + "> solver = std::make_shared<" + class_name + ">(cfg, tiling_data);\n";

  invokeCodes_ += "    if (solver != nullptr) {\n";
  invokeCodes_ += AddAnotationLine("导入通用求解器的输入参数并完成初始化\n", "        ");
  invokeCodes_ += "        OP_LOGD(OP_NAME, \"Start initializing the input.\");\n";
  invokeCodes_ += "        if (solver -> Init(input)) {\n";
  invokeCodes_ += AddAnotationLine("运行通用求解器并获取算法的解\n", "            ");
  invokeCodes_ += "            OP_LOGD(OP_NAME, \"Intialization finished, start running the solver.\");\n";
  invokeCodes_ += "            if (solver -> Run(solution_num, solution)) {\n";
  invokeCodes_ += "                solver -> GetResult(solution_num, solution, tiling_data);\n";
  if (is_dt) {
    for (uint32_t i = 0; i < search_args_.size(); i++) {
      invokeCodes_ += "                output_tilings.emplace_back(solution[" + std::to_string(i) + "]);\n";
    }
  }
  invokeCodes_ += "                free(memory_pool);\n";
  invokeCodes_ += "                OP_LOGD(OP_NAME, \"The solver executed successfully.\");\n";
  invokeCodes_ += "                return true;\n";
  invokeCodes_ += "            }\n";
  invokeCodes_ += "            OP_LOGW(OP_NAME, \"Failed to find any solution.\");\n";
  invokeCodes_ += "        }\n";
  invokeCodes_ += "    }\n";
  invokeCodes_ += "    free(memory_pool);\n";
  return true;
}

bool GeneralSolverGen::CreateConfig() {
  invokeCodes_ += "    SolverConfig cfg;\n";
  invokeCodes_ += "    cfg.top_num = cfg_top_num;\n";
  invokeCodes_ += "    cfg.search_length = cfg_search_length;\n";
  invokeCodes_ += "    cfg.iterations = cfg_iterations;\n";
  invokeCodes_ += "    cfg.simple_ver = cfg_simple_ver;\n";
  invokeCodes_ +=
      "    cfg.momentum_factor = cfg_momentum_factor > 1 ? 1 : (cfg_momentum_factor < 0 ? 0 : cfg_momentum_factor);\n";
  invokeCodes_ += "    OP_LOGD(OP_NAME, \"Record a maximum of %lu solutions.\", cfg.top_num);\n";
  invokeCodes_ += "    OP_LOGD(OP_NAME, \"The searching range covers %lu unit(s).\", cfg.search_length);\n";
  invokeCodes_ += "    OP_LOGD(OP_NAME, \"The maximum number of iterations is %lu.\", cfg.iterations);\n";
  invokeCodes_ += "    if (cfg.simple_ver) {\n";
  invokeCodes_ += "        OP_LOGD(OP_NAME, \"Using high-efficiency version.\");\n";
  invokeCodes_ += "    } else {\n";
  invokeCodes_ += "        OP_LOGD(OP_NAME, \"Using high-performance version.\");\n";
  invokeCodes_ += "    }\n";
  invokeCodes_ += "    OP_LOGD(OP_NAME, \"The momentum factor is %f.\", cfg.momentum_factor);\n";
  invokeCodes_ += "\n";
  return true;
}

std::string GeneralSolverGen::GenSolverClassImpl() {
  GenClassDef();
  GenBuffFunc();
  GenGetFunc(FuncType::OBJ);
  GenGetSmoothObj();
  GenGetFunc(FuncType::BUFFER);
  GenGetWeightedDiff(FuncType::BUFFER);
  GenGetWeightedDiff(FuncType::LEQ);
  GenLeqInfo();
  GenDisplayVarVal();
  GenMapVarVal();
  GenInit();
  GenGetResult();
  return implCodes_;
}

std::string GeneralSolverGen::GenSolverFuncInvoke() {
  std::string strs = "";
  strs += "    if (!ExecuteGeneralSolver(tiling_data)) {\n";
  strs += "      OP_LOGW(OP_NAME, \"Failed to execute general solver for tilingCaseId " + tiling_case_id_ + ".\");\n";
  strs += "      return false;\n";
  strs += "    }\n";
  strs += "    OP_LOGD(OP_NAME, \"Execute general solver for tilingCaseId " + tiling_case_id_ + " successfully.\");\n";
  return strs;
}

std::string GeneralSolverGen::GenSolverDTInvoke() {
  std::string strs = "";
  strs += "    if (!ExecuteGeneralSolverForDT(tiling_data, output_tilings)) {\n";
  strs += "        OP_LOGW(OP_NAME, \"Failed to execute dt general solver for tilingCaseId " + tiling_case_id_ + "!\");\n";
  strs += "        return false;\n";
  strs += "    }\n";
  strs += "    OP_LOGD(OP_NAME, \"Execute general solver for tilingCaseId " + tiling_case_id_ + " successfully.\");\n";
  return strs;
}

std::string GeneralSolverGen::GenSolverFuncImpl() {
  invokeCodes_ += "  bool ExecuteGeneralSolver(" + type_name_ + "& tiling_data) {\n";
  CreateConfig();
  CreateInput();
  RunSolver();
  invokeCodes_ += "    OP_LOGW(OP_NAME, \"The solver executed failed.\");\n";
  invokeCodes_ += "    return false;\n";
  invokeCodes_ += "  }\n";
  return invokeCodes_;
}

std::string GeneralSolverGen::GenSolverDTImpl() {
  invokeCodes_ += "  bool ExecuteGeneralSolverForDT(" + type_name_ + " &tiling_data, std::vector<uint64_t> &output_tilings) {\n";
  CreateConfig();
  CreateInput();
  RunSolver(true);
  invokeCodes_ += "    OP_LOGW(OP_NAME, \"The solver for decision tree executed failed.\");\n";
  invokeCodes_ += "    return false;\n";
  invokeCodes_ += "  }\n";
  return invokeCodes_;
}
}  // namespace att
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
void GeneralSolverGen::SetSearchArgs(std::vector<Expr> search_args) {
  for (const auto &arg : search_args) {
    search_args_.emplace_back(arg);
  }
}

void GeneralSolverGen::SetConstArgs(std::map<Expr, uint32_t> const_args) {
  for (const auto &pair : const_args) {
    const_args_.emplace_back(pair.first);
  }
}

void GeneralSolverGen::SetObj(Expr obj) { obj_ = obj; }

void GeneralSolverGen::SetMaxValue(std::map<Expr, Expr> max_value) {
  for (const auto &pair : max_value) {
    max_value_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetInitValue(std::map<Expr, Expr> init_value) {
  for (const auto &pair : init_value) {
    init_value_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetBufferCons(std::map<HardwareDef, Expr> buffer_cons) {
  Expr penalty;
  Expr remain;
  Expr cons_expr;
  Expr hardware_expr;
  for (const auto &pair : buffer_cons) {
    std::string hardware = g_hardware_name_map.at(pair.first);
    hardware_expr = Var(hardware, true, false);
    cons_expr = Sub(pair.second, hardware_expr);
    remain = Min(cons_expr, IntImm(0));
    penalty = Max(cons_expr, IntImm(0));
    buffer_cost_ = Add(buffer_cost_, Mul(remain, remain));
    leq_cost_ = Add(leq_cost_, Mul(penalty, penalty));
    leqs_.emplace_back(cons_expr);
    const_args_.emplace_back(hardware_expr);
  }
}

void GeneralSolverGen::SetCutCons(std::vector<Expr> cut_cons) {
  Expr penalty;
  for (const auto &cons_expr : cut_cons) {
    penalty = Max(cons_expr, IntImm(0));
    leq_cost_ = Add(leq_cost_, Mul(penalty, penalty));
    leqs_.emplace_back(cons_expr);
  }
}

void GeneralSolverGen::SetExprRelation(std::map<Expr, Expr> expr_relation) {
  for (const auto &pair : expr_relation) {
    expr_relation_[pair.first] = pair.second;
  }
}

void GeneralSolverGen::SetInnestDim(std::vector<Expr> innest_dim) {
  bool has_found;
  for (const auto &arg : search_args_) {
    has_found = false;
    for (const auto &innest_arg : innest_dim) {
      if (arg->Str() == innest_arg->Str()) {
        has_found = true;
        break;
      }
    }
    innest_dim_.push_back(has_found);
  }
}

std::string GeneralSolverGen::GetDoubleVars(std::string indent) {
  std::string arg;
  std::string codes;
  for (size_t i = 0; i < search_args_.size(); i++) {
    arg = search_args_[i]->Str();
    codes += indent + "double " + arg + " = static_cast<double>(vars[" +
             std::to_string(i) + "]);\n";
  }
  return codes;
}

bool GeneralSolverGen::GenClassDef() {
  std::string str_arg;
  std::string construct_func;
  implCodes_ +=
      "class " + tiling_case_id_ + "GeneralSolver : public GeneralSolver\n";
  implCodes_ += "{\n";

  implCodes_ += "public:\n";
  construct_func =
      tiling_case_id_ + "GeneralSolver(const SolverConfig& config, const "
                        "TilingData& tilingData) : GeneralSolver(config) {\n";
  for (const auto &const_arg : const_args_) {
    str_arg = const_arg->Str();
    construct_func +=
        "        " + str_arg + " = tilingData.get_" + str_arg + "();\n";
  }
  construct_func += "    }\n";
  implCodes_ += "    " + construct_func + "\n";
  implCodes_ += "    void MapVarVal(unsigned int vars[]) override;\n";
  implCodes_ += "    double GetObj(unsigned int vars[]) override;\n";
  implCodes_ += "    double GetBuffCost(unsigned int vars[]) override;\n";
  implCodes_ += "    double GetLeqCost(unsigned int vars[]) override;\n";
  implCodes_ += "    bool CheckLocalValid(double leqs[], int idx) override;\n";
  implCodes_ += "    void UpdateLeqs(unsigned int vars[], int idx, double "
                "leqs[]) override;\n";

  implCodes_ +=
      "    void GetResult(int solution_num, unsigned int* solution);\n";

  implCodes_ += "private:\n";
  for (const auto &const_arg : const_args_) {
    implCodes_ += "    unsigned int " + const_arg->Str() + ";\n";
  }
  implCodes_ += "};\n";
  return true;
}

bool GeneralSolverGen::GenGetFunc(FuncType func_type) {
  std::string func_name;
  Expr expr;
  if (func_type == FuncType::OBJ) {
    func_name = "GetObj";
    expr = obj_;
  } else if (func_type == FuncType::BUFFER) {
    func_name = "GetBuffCost";
    expr = buffer_cost_;
  } else if (func_type == FuncType::LEQ) {
    func_name = "GetLeqCost";
    expr = leq_cost_;
  } else {
    return false;
  }
  implCodes_ += "double " + tiling_case_id_ + "GeneralSolver::" + func_name +
                "(unsigned int vars[])\n";
  implCodes_ += "{\n";
  implCodes_ += GetDoubleVars("    ");
  implCodes_ += "    return " + expr->Str() + ";\n";
  implCodes_ += "}\n";
  return true;
}

bool GeneralSolverGen::GetLeqInfo(int i, std::string &local_valid_func,
                                  std::string &update_func) {
  std::string temp;
  if (i == 0) {
    temp = "    if (idx == " + std::to_string(i) + ") {\n";
  } else {
    temp = "    } else if (idx == " + std::to_string(i) + ") {\n";
  }
  local_valid_func += temp;
  update_func += temp;
  temp = "";
  for (size_t j = 0; j < leqs_.size(); j++) {
    if (leqs_[j]->Contains(search_args_[i])) {
      temp += temp.size() > 0 ? " && " : "";
      temp += "leqs[" + std::to_string(j) + "] <= 0";
      update_func += "        leqs[" + std::to_string(j) +
                     "] = " + leqs_[j]->Str() + ";\n";
    }
  }
  local_valid_func += "        return " + temp + ";\n";
  return true;
}

bool GeneralSolverGen::GenLeqInfo() {
  std::string local_valid_func;
  std::string update_func;
  local_valid_func =
      "bool " + tiling_case_id_ +
      "GeneralSolver::CheckLocalValid(double leqs[], int idx)\n{\n";
  update_func = "void " + tiling_case_id_ +
                "GeneralSolver::UpdateLeqs(unsigned int vars[], int idx, "
                "double leqs[])\n{\n";
  update_func += GetDoubleVars("    ");
  for (size_t i = 0; i < search_args_.size(); i++) {
    GetLeqInfo(i, local_valid_func, update_func);
  }
  update_func += "    } else if (idx == -1) {\n";
  for (size_t j = 0; j < leqs_.size(); j++) {
    update_func +=
        "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
  }
  local_valid_func += "    }\n}\n\n";
  update_func += "    }\n}\n\n";
  implCodes_ += local_valid_func;
  implCodes_ += update_func;
  return true;
}

bool GeneralSolverGen::GenMapVarVal() {
  implCodes_ += "void " + tiling_case_id_ +
                "GeneralSolver::MapVarVal(unsigned int vars[])\n{\n";
  implCodes_ += GetDoubleVars("    ");
  for (const auto &pair : expr_relation_) {
    implCodes_ += "    std::cout << \"" + pair.first->Str() + " = \" << " +
                  pair.second->Str() + " << std::endl;\n";
  }
  implCodes_ += "}\n\n";
  return true;
}

bool GeneralSolverGen::GenGetResult() {
  implCodes_ +=
      "void " + tiling_case_id_ +
      "GeneralSolver::GetResult(int solution_num, unsigned int* solution)\n{\n";
  implCodes_ +=
      "    std::cout << \"solution num = \" << solution_num << std::endl;\n";
  implCodes_ += "    for (int i = 0; i < solution_num; i++) {\n";
  implCodes_ +=
      "        std::cout << \"Top\" << (i + 1) << \":\" << std::endl;\n";
  implCodes_ += "        MapVarVal(solution + i * GetVarNum());\n";
  implCodes_ += "        std::cout << std::endl;\n";
  implCodes_ += "    }\n";
  implCodes_ += "}\n\n";
  return true;
}

bool GeneralSolverGen::CreateInput() {
  std::string str_arg;
  std::string upper_expr;
  std::string init_expr;
  std::string update_last;
  for (const auto &const_arg : const_args_) {
    str_arg = const_arg->Str();
    invokeCodes_ += "    unsigned int " + str_arg + " = tilingData.get_" +
                    str_arg + "();\n";
  }
  invokeCodes_ +=
      "    int num_var = " + std::to_string(search_args_.size()) + ";\n";
  invokeCodes_ += "    int num_leq = " + std::to_string(leqs_.size()) + ";\n";

  for (size_t i = 0; i < search_args_.size(); i++) {
    if (i != 0) {
      upper_expr += ", ";
      init_expr += ", ";
      update_last += ", ";
    }
    upper_expr += max_value_[search_args_[i]]->Str();
    init_expr += init_value_.size() > 0 ? init_value_[search_args_[i]]->Str()
                                        : max_value_[search_args_[i]]->Str();
    update_last += innest_dim_[i] ? "true" : "false";
  }
  invokeCodes_ +=
      "    unsigned int init_vars[num_var] = {" + init_expr + "};\n";
  invokeCodes_ +=
      "    unsigned int upper_bound[num_var] = {" + upper_expr + "};\n";
  invokeCodes_ += "    bool update_last[num_var] = {" + update_last + "};\n";

  invokeCodes_ += "    int solution_num = 0;\n";
  invokeCodes_ +=
      "    unsigned int* solution = new unsigned int[num_var * top_num];\n";
  invokeCodes_ += "    SolverInput input = {num_var, num_leq, upper_bound, "
                  "init_vars, update_last};\n";
  invokeCodes_ += "\n";
  return true;
}

bool GeneralSolverGen::RunSolver() {
  invokeCodes_ += "    " + tiling_case_id_ + "GeneralSolver* solver = new " +
                  tiling_case_id_ + "GeneralSolver(cfg, tilingData);\n";

  invokeCodes_ += "    if (solver -> Init(input)) {\n";
  invokeCodes_ += "        if (solver -> Run(solution_num, solution)) {\n";
  invokeCodes_ += "            solver -> GetResult(solution_num, solution);\n";
  invokeCodes_ += "            return true;\n";
  invokeCodes_ += "        }\n";
  invokeCodes_ += "    }\n";

  invokeCodes_ += "    delete solver;\n";
  invokeCodes_ += "    delete[] solution;\n";
  return true;
}

bool GeneralSolverGen::CreateConfig() {
  invokeCodes_ += "    int top_num = 5;\n";
  invokeCodes_ += "    int search_length = 1;\n";
  invokeCodes_ += "    int iterations = 3;\n";
  invokeCodes_ += "    bool get_log = false;\n";
  invokeCodes_ += "    bool simple_ver = false;\n";
  invokeCodes_ += "    double momentum_factor = 0.9;\n";

  invokeCodes_ += "    SolverConfig cfg = {top_num, search_length, iterations, "
                  "simple_ver, get_log, momentum_factor};\n";
  invokeCodes_ += "\n";
  return true;
}

std::string GeneralSolverGen::GenSolverImpl() {
  GenClassDef();
  GenGetFunc(FuncType::OBJ);
  GenGetFunc(FuncType::BUFFER);
  GenGetFunc(FuncType::LEQ);
  GenLeqInfo();
  GenMapVarVal();
  GenGetResult();
  return implCodes_;
}

std::string GeneralSolverGen::GenSolverInvoke() {
  invokeCodes_ += "bool GenGeneralSolver(TilingData& tilingData)\n";
  invokeCodes_ += "{\n";

  CreateConfig();
  CreateInput();
  RunSolver();

  invokeCodes_ += "    return false;\n";
  invokeCodes_ += "}\n";
  invokeCodes_ += "\n";
  return invokeCodes_;
}
} // namespace att

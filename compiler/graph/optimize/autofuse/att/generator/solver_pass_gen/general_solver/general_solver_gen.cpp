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
#include <iostream>

namespace att
{
    bool GeneralSolverGen::IsRelated(const Expr &expr)
    {
        bool related = false;
        for (const auto &arg : search_args_)
        {
            if (expr->Contains(arg))
            {
                related = true;
            }
        }
        return related;
    }

    void GeneralSolverGen::SetSearchArgs(const std::vector<Expr> &search_args)
    {
        for (const auto &arg : search_args)
        {
            search_args_.emplace_back(arg);
        }
    }

    void GeneralSolverGen::SetInputArgs(const std::vector<Expr> &input_args)
    {
        for (const auto &arg : input_args)
        {
            input_args_.emplace_back(arg);
        }
    }

    void GeneralSolverGen::SetSolvedArgs(const std::vector<Expr> &solved_args)
    {
        for (const auto &arg : solved_args)
        {
            input_args_.emplace_back(arg);
        }
    }

    void GeneralSolverGen::SetConstArgs(const std::map<Expr, uint32_t> &const_args)
    {
        for (const auto &pair : const_args)
        {
            const_args_[pair.first] = pair.second;
        }
    }

    void GeneralSolverGen::SetObj(const std::map<PipeType, Expr> &obj)
    {
        for (const auto &pair : obj)
        {
            auto iter = g_pipetype_name_map.find(pair.first);
            if (iter != g_pipetype_name_map.end())
            {
                std::string pipetype = iter->second;
                obj_[pipetype] = pair.second;
            }
        }
    }

    void GeneralSolverGen::SetMaxValue(const std::map<Expr, Expr> &max_value)
    {
        for (const auto &pair : max_value)
        {
            max_value_[pair.first] = pair.second;
        }
    }

    void GeneralSolverGen::SetMinValue(const std::map<Expr, Expr> &min_value)
    {
        for (const auto &pair : min_value)
        {
            min_value_[pair.first] = pair.second;
        }
    }
    void GeneralSolverGen::SetInitValue(const std::map<Expr, Expr> &init_value)
    {
        for (const auto &pair : init_value)
        {
            init_value_[pair.first] = pair.second;
        }
    }

    void GeneralSolverGen::SetBufferCons(const std::map<HardwareDef, Expr> &buffer_cons)
    {
        Expr penalty;
        Expr remain;
        Expr cons_expr;
        Expr hardware_expr;
        std::string hardware_cost;
        for (const auto &pair : buffer_cons)
        {
            auto iter = g_hardware_name_map.find(pair.first);
            if (iter != g_hardware_name_map.end())
            {
                std::string hardware = iter->second;
                hardware_expr = Var(hardware, true, false);
                cons_expr = Sub(pair.second, hardware_expr);
                if (IsRelated(cons_expr))
                {
                    hardware_cost = hardware + "_cost";
                    remain = Min(cons_expr, IntImm(0));
                    penalty = Max(cons_expr, IntImm(0));

                    buffer_cost_[hardware_cost] = cons_expr;
                    leq_cost_[hardware_cost] = cons_expr;
                    leqs_.emplace_back(cons_expr);
                    input_args_.emplace_back(hardware_expr);
                }
            }
        }
    }

    void GeneralSolverGen::SetCutCons(const std::vector<Expr> &cut_cons)
    {
        bool related;
        Expr penalty;
        Expr cons_expr;
        uint16_t leq_idx = 1;
        std::string leq_cost;
        for (const auto &cons_expr : cut_cons)
        {
            if (IsRelated(cons_expr))
            {
                leq_cost = "leq" + std::to_string(leq_idx++) + "_cost";
                leq_cost_[leq_cost] = cons_expr;
                leqs_.emplace_back(cons_expr);
            }
        }
    }

    void GeneralSolverGen::SetExprRelation(const std::map<Expr, Expr> &expr_relation, const std::map<Expr, Expr> &vars_relation)
    {
        for (const auto &pair : expr_relation)
        {
            expr_relation_[pair.first] = pair.second;
        }
        for (const auto &arg : search_args_)
        {
            if (arg == nullptr)
            {
                continue;
            }
            if (vars_relation.find(arg) == vars_relation.end())
            {
                expr_relation_[arg] = arg;
            }
        }
    }

    void GeneralSolverGen::SetInnestDim(const std::vector<Expr> &innest_dim)
    {
        bool has_found;
        for (const auto &arg : search_args_)
        {
            if (arg == nullptr)
            {
                continue;
            }
            has_found = false;
            for (const auto &innest_arg : innest_dim)
            {
                if (innest_arg != nullptr && arg->Str() == innest_arg->Str())
                {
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
    输出参数:
      var_idx:需要固定的待求解变量的下标
      lower_bound:待求解变量的下界
      upper_bound:待求解变量的上界
    */
    void GeneralSolverGen::FixRange(uint16_t var_idx, uint16_t lower_bound, uint16_t upper_bound)
    {
        if (var_idx < search_args_.size())
        {
            max_value_[search_args_[var_idx]] = IntImm(upper_bound);
            min_value_[search_args_[var_idx]] = IntImm(lower_bound);
        }
    }

    /*
    函数名:FixVar
    功能描述:
      将求解变量锁定至固定值
    注意:
      目前通用求解器仅支持固定待求解变量而非tiling_data字段
      例如存在tiling_data字段a,待求解变量x0,且有a = pow(2, x)
      若需要固定a=2,则需要将x固定为1
    输出参数:
      var_idx:需要固定的待求解变量的下标
      value:待求解变量的固定值
    */
    void GeneralSolverGen::FixVar(uint16_t var_idx, uint32_t value)
    {
        if (var_idx < search_args_.size())
        {
            fixed_args_[var_idx] = value;
            expr_relation_[search_args_[var_idx]] = IntImm(value);
        }
    }

    std::string GeneralSolverGen::GetDoubleVars(std::string &indent)
    {
        std::string arg;
        std::string codes;
        for (size_t i = 0u; i < search_args_.size(); i++)
        {
            if (search_args_[i] != nullptr)
            {
                if (fixed_args_.find(i) == fixed_args_.end())
                {
                    arg = search_args_[i]->Str();
                    codes += indent + "double " + arg + " = static_cast<double>(vars[" + arg + "_idx]);\n";
                }
            }
        }
        return codes;
    }

    bool GeneralSolverGen::GenVarDef()
    {
        for (size_t i = 0u; i < search_args_.size(); i++)
        {
            if (search_args_[i] != nullptr)
            {
                if (fixed_args_.find(i) != fixed_args_.end())
                {
                    implCodes_ += "        uint64_t " + search_args_[i]->Str() + "{" + std::to_string(fixed_args_[i]) + "};\n";
                }
                else
                {
                    implCodes_ += "        const uint64_t " + search_args_[i]->Str() + "_idx = " + std::to_string(i) + ";\n";
                }
            }
        }
        for (const auto &pair : const_args_)
        {
            if (pair.first != nullptr)
            {
                implCodes_ += "        uint64_t " + pair.first->Str() + "{" + std::to_string(pair.second) + "};\n";
            }
        }
        for (const auto &input_arg : input_args_)
        {
            if (input_arg != nullptr)
            {
                implCodes_ += "        uint64_t " + input_arg->Str() + ";\n";
            }
        }
        return true;
    }

    bool GeneralSolverGen::GenFuncDef()
    {
        implCodes_ += "        void MapVarVal(uint64_t* vars, TilingData& tiling_data) override;\n";
        implCodes_ += "        double GetObj(uint64_t* vars) override;\n";
        implCodes_ += "        double GetBuffCost(uint64_t* vars) override;\n";
        implCodes_ += "        double GetLeqCost(uint64_t* vars) override;\n";
        implCodes_ += "        bool CheckLocalValid(double* leqs, int32_t idx) override;\n";
        implCodes_ += "        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;\n";

        implCodes_ += "        void GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data);\n";
        return true;
    }

    bool GeneralSolverGen::GenClassDef()
    {
        std::string str_arg;
        std::string construct_func;
        implCodes_ += "class GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += " : public GeneralSolver\n";

        implCodes_ += "{\n";

        implCodes_ += "    public:\n";
        construct_func = "explicit GeneralSolver";
        construct_func += tiling_case_id_;
        construct_func += "(const SolverConfig& config, const TilingData& tiling_data) : GeneralSolver(config) {\n";
        for (const auto &input_arg : input_args_)
        {
            if (input_arg != nullptr)
            {
                str_arg = input_arg->Str();
                construct_func += "            " + str_arg + " = tiling_data.get_" + str_arg + "();\n";
            }
        }
        construct_func += "        }\n";
        implCodes_ += "        " + construct_func + "\n";
        GenFuncDef();
        implCodes_ += "    private:\n";
        GenVarDef();
        implCodes_ += "};\n";
        return true;
    }

    Expr GeneralSolverGen::GenFuncExpr(FuncType func_type)
    {
        Expr penalty;
        Expr expression;
        Expr expr = nullptr;
        if (func_type == FuncType::OBJ)
        {
            for (const auto &pair : obj_)
            {
                expression = Var(pair.first, true, false);
                if (expr != nullptr)
                {
                    expr = Max(expr, expression);
                }
                else
                {
                    expr = expression;
                }
            }
        }
        else if (func_type == FuncType::BUFFER)
        {
            expr = IntImm(0);
            for (const auto &pair : buffer_cost_)
            {
                expression = Var(pair.first, true, false);
                penalty = Min(expression, IntImm(0));
                expr = Add(expr, Mul(penalty, penalty));
            }
        }
        else
        {
            expr = IntImm(0);
            for (const auto &pair : leq_cost_)
            {
                expression = Var(pair.first, true, false);
                penalty = Max(expression, IntImm(0));
                expr = Add(expr, Mul(penalty, penalty));
            }
        }
        return expr;
    }

    bool GeneralSolverGen::GenSubFunc(const std::map<std::string, Expr> funcs)
    {
        for (const auto &pair : funcs)
        {
            implCodes_ += "    double " + pair.first + " = " + pair.second->Str() + ";\n";
        }
        return true;
    }

    std::string GeneralSolverGen::GenAnnotation(FuncType func_type)
    {
        std::string codes = "";
        if (func_type == FuncType::OBJ)
        {
            codes += "/*\n";
            codes += "函数名:GetObj(重要函数)\n";
            codes += "功能描述:\n";
            codes += "  根据待求解变量值输出目标函数的罚函数(sigma(max(0, leq)^2))\n";
            codes += "输入参数:\n";
            codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
            codes += "*/\n";
        }
        else if (func_type == FuncType::BUFFER)
        {
            codes += "/*\n";
            codes += "函数名:GetBuffCost(重要函数)\n";
            codes += "功能描述:\n";
            codes += "  根据待求解变量值输出缓存占用信息的罚函数(sigma(min(0, occupy-buff)^2))\n";
            codes += "输入参数:\n";
            codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
            codes += "*/\n";
        }
        else
        {
            codes += "/*\n";
            codes += "函数名:GetLeqCost(重要函数)\n";
            codes += "功能描述:\n";
            codes += "  根据待求解变量值输出不等式约束的罚函数(sigma(max(0, leq)^2))\n";
            codes += "输入参数:\n";
            codes += "  vars:一个长度为num_var的数组,对应了待求解变量\n";
            codes += "*/\n";
        }
        return codes;
    }

    bool GeneralSolverGen::GenGetFunc(FuncType func_type)
    {
        std::string func_name;
        std::string indent = "    ";
        Expr expr = nullptr;
        if (func_type == FuncType::OBJ)
        {
            func_name = "GetObj";
        }
        else if (func_type == FuncType::BUFFER)
        {
            func_name = "GetBuffCost";
        }
        else
        {
            func_name = "GetLeqCost";
        }
        expr = GenFuncExpr(func_type);
        implCodes_ += GenAnnotation(func_type);
        implCodes_ += "double GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::";
        implCodes_ += func_name;
        implCodes_ += "(uint64_t vars[])\n";
        implCodes_ += "{\n";
        if (expr != nullptr)
        {
            implCodes_ += GetDoubleVars(indent);
            if (func_type == FuncType::OBJ)
            {
                GenSubFunc(obj_);
            }
            else if (func_type == FuncType::BUFFER)
            {
                GenSubFunc(buffer_cost_);
            }
            else if (func_type == FuncType::LEQ)
            {
                GenSubFunc(leq_cost_);
            }
            implCodes_ += "    return " + expr->Str() + ";\n";
        }
        else
        {
            implCodes_ += "    return 0;\n";
        }
        implCodes_ += "}\n";
        return true;
    }

    bool GeneralSolverGen::GetLeqInfo(int32_t i, std::string &local_valid_func, std::string &update_func)
    {
        std::string temp;
        if (i == 0)
        {
            temp = "    if (idx == " + std::to_string(i) + ") {\n";
        }
        else
        {
            temp = "    } else if (idx == " + std::to_string(i) + ") {\n";
        }
        local_valid_func += temp;
        update_func += temp;
        temp = "";
        for (size_t j = 0u; j < leqs_.size(); j++)
        {
            if (leqs_[j] != nullptr)
            {
                if (leqs_[j]->Contains(search_args_[i]))
                {
                    temp += temp.size() > 0 ? " && " : "";
                    temp += "leqs[" + std::to_string(j) + "] <= 0";
                    update_func += "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
                }
            }
        }
        local_valid_func += "        return " + temp + ";\n";
        return true;
    }

    bool GeneralSolverGen::GenLeqInfo()
    {
        std::string local_valid_func;
        std::string update_func;
        std::string indent = "    ";
        local_valid_func = "bool GeneralSolver";
        local_valid_func += tiling_case_id_;
        local_valid_func += "::CheckLocalValid(double leqs[], int32_t idx)\n{\n";
        update_func = "void GeneralSolver";
        update_func += tiling_case_id_;
        update_func += "::UpdateLeqs(uint64_t vars[], int32_t idx, double leqs[])\n{\n";
        update_func += GetDoubleVars(indent);
        for (size_t i = 0u; i < search_args_.size(); i++)
        {
            if (fixed_args_.find(i) == fixed_args_.end())
            {
                GetLeqInfo(i, local_valid_func, update_func);
            }
        }
        update_func += "    } else if (idx == -1) {\n";
        for (size_t j = 0u; j < leqs_.size(); j++)
        {
            update_func += "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
        }
        local_valid_func += "    }\n";
        local_valid_func += "    return true;\n}\n\n";
        update_func += "    }\n}\n\n";
        implCodes_ += local_valid_func;
        implCodes_ += update_func;
        return true;
    }

    bool GeneralSolverGen::GenMapVarVal()
    {
        std::string indent = "    ";
        implCodes_ += "void GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::MapVarVal(uint64_t* vars, TilingData& tiling_data)\n{\n";
        implCodes_ += GetDoubleVars(indent);
        for (const auto &pair : expr_relation_)
        {
            implCodes_ += "    tiling_data.set_" + pair.first->Str() + "(" + pair.second->Str() + ");\n";
        }
        implCodes_ += "}\n\n";
        return true;
    }

    bool GeneralSolverGen::GenGetResult()
    {
        implCodes_ += "void GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data)\n{\n";
        implCodes_ += "    if (solution_num > 0) {\n";
        implCodes_ += "        MapVarVal(solution, tiling_data);\n";
        implCodes_ += "    }\n";
        implCodes_ += "}\n\n";
        return true;
    }

    bool GeneralSolverGen::CreateInput()
    {
        std::string upper_expr;
        std::string lower_expr;
        std::string init_expr;
        std::string update_last;
        for (const auto &input_arg : input_args_)
        {
            invokeCodes_ += "    uint64_t " + input_arg->Str() + " = tiling_data.get_" + input_arg->Str() + "();\n";
        }
        invokeCodes_ += "    int32_t num_var = " + std::to_string(search_args_.size() - fixed_args_.size()) + ";\n";
        invokeCodes_ += "    int32_t num_leq = " + std::to_string(leqs_.size()) + ";\n";
        for (size_t i = 0u; i < search_args_.size(); i++)
        {
            if (fixed_args_.find(i) == fixed_args_.end())
            {
                if (i != 0)
                {
                    upper_expr += ", ";
                    lower_expr += ", ";
                    init_expr += ", ";
                    update_last += ", ";
                }
                std::string max_value_str = "static_cast<uint64_t>(" + max_value_[search_args_[i]]->Str() + ")";
                upper_expr += max_value_str;
                lower_expr += "static_cast<uint64_t>(" + min_value_[search_args_[i]]->Str() + ")";
                init_expr += init_value_.size() > 0 ? ("static_cast<uint64_t>(" + init_value_[search_args_[i]]->Str() + ")") : max_value_str;
                update_last += innest_dim_[i] ? "true" : "false";
            }
        }
        invokeCodes_ += "    uint64_t init_vars[num_var] = {" + init_expr + "};\n";
        invokeCodes_ += "    uint64_t upper_bound[num_var] = {" + upper_expr + "};\n";
        invokeCodes_ += "    uint64_t lower_bound[num_var] = {" + lower_expr + "};\n";
        invokeCodes_ += "    bool update_last[num_var] = {" + update_last + "};\n";
        invokeCodes_ += "    int32_t solution_num = 0;\n";
        invokeCodes_ += "    uint64_t* solution = new uint64_t[num_var * cfg.top_num];\n";
        invokeCodes_ += "    SolverInput input;\n";
        invokeCodes_ += "    input.var_num = num_var;\n";
        invokeCodes_ += "    input.leq_num = num_leq;\n";
        invokeCodes_ += "    input.cur_vars = init_vars;\n";
        invokeCodes_ += "    input.upper_bound = upper_bound;\n";
        invokeCodes_ += "    input.lower_bound = lower_bound;\n";
        invokeCodes_ += "    input.update_last = update_last;\n";
        invokeCodes_ += "\n";
        return true;
    }

    bool GeneralSolverGen::RunSolver()
    {
        invokeCodes_ += "    GeneralSolver";
        invokeCodes_ += tiling_case_id_;
        invokeCodes_ += "* solver = new GeneralSolver";
        invokeCodes_ += tiling_case_id_;
        invokeCodes_ += "(cfg, tiling_data);\n";

        invokeCodes_ += "    if (solver != nullptr) {\n";
        invokeCodes_ += "        if (solver -> Init(input)) {\n";
        invokeCodes_ += "            if (solver -> Run(solution_num, solution)) {\n";
        invokeCodes_ += "                solver -> GetResult(solution_num, solution, tiling_data);\n";
        invokeCodes_ += "                delete solver;\n";
        invokeCodes_ += "                delete[] solution;\n";
        invokeCodes_ += "                return true;\n";
        invokeCodes_ += "            }\n";
        invokeCodes_ += "        }\n";
        invokeCodes_ += "    }\n";

        invokeCodes_ += "    delete solver;\n";
        invokeCodes_ += "    delete[] solution;\n";
        return true;
    }

    bool GeneralSolverGen::CreateConfig()
    {
        invokeCodes_ += "    SolverConfig cfg;\n";
        invokeCodes_ += "    cfg.top_num = 5;\n";
        invokeCodes_ += "    cfg.search_length = 1;\n";
        invokeCodes_ += "    cfg.iterations = 3;\n";
        invokeCodes_ += "    cfg.get_log = false;\n";
        invokeCodes_ += "    cfg.simple_ver = false;\n";
        invokeCodes_ += "    cfg.momentum_factor = 0.9;\n";

        invokeCodes_ += "\n";
        return true;
    }

    std::string GeneralSolverGen::GenSolverImpl()
    {
        GenClassDef();
        GenGetFunc(FuncType::OBJ);
        GenGetFunc(FuncType::BUFFER);
        GenGetFunc(FuncType::LEQ);
        GenLeqInfo();
        GenMapVarVal();
        GenGetResult();
        implCodes_ += GenSolverInvokeFunc();
        return implCodes_;
    }

    std::string GeneralSolverGen::GenSolverInvoke()
    {
        return "    Gen" + tiling_case_id_ + "GeneralSolver(tiling_data);\n";
    }

    std::string GeneralSolverGen::GenSolverInvokeFunc()
    {
        invokeCodes_ += "bool Gen" + tiling_case_id_ + "GeneralSolver(TilingData& tiling_data)\n";
        invokeCodes_ += "{\n";
        
        CreateConfig();
        CreateInput();
        RunSolver();

        invokeCodes_ += "    return false;\n";
        invokeCodes_ += "}\n";
        invokeCodes_ += "\n";
        return invokeCodes_;
    }
}
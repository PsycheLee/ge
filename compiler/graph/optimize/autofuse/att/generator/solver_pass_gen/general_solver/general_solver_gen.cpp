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

    void GeneralSolverGen::SetObj(const Expr &obj)
    {
        obj_ = obj;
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
                    remain = Min(cons_expr, IntImm(0));
                    penalty = Max(cons_expr, IntImm(0));
                    buffer_cost_ = Add(buffer_cost_, Mul(remain, remain));
                    leq_cost_ = Add(leq_cost_, Mul(penalty, penalty));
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
        for (const auto &cons_expr : cut_cons)
        {
            if (IsRelated(cons_expr))
            {
                penalty = Max(cons_expr, IntImm(0));
                leq_cost_ = Add(leq_cost_, Mul(penalty, penalty));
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

    std::string GeneralSolverGen::GetDoubleVars(std::string &indent)
    {
        std::string arg;
        std::string codes;
        for (size_t i = 0u; i < search_args_.size(); i++)
        {
            if (search_args_[i] != nullptr)
            {
                arg = search_args_[i]->Str();
                codes += indent + "double " + arg + " = static_cast<double>(vars[" + arg + "_idx]);\n";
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
                implCodes_ += "        const uint64_t " + search_args_[i]->Str() + "_idx = " + std::to_string(i) + ";\n";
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

    bool GeneralSolverGen::GenGetFunc(FuncType func_type)
    {
        std::string func_name;
        std::string indent = "    ";
        Expr expr;
        if (func_type == FuncType::OBJ)
        {
            func_name = "GetObj";
            expr = obj_;
        }
        else if (func_type == FuncType::BUFFER)
        {
            func_name = "GetBuffCost";
            expr = buffer_cost_;
        }
        else
        {
            func_name = "GetLeqCost";
            expr = leq_cost_;
        }
        implCodes_ += "double GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::";
        implCodes_ += func_name;
        implCodes_ += "(uint64_t vars[])\n";
        implCodes_ += "{\n";
        if (expr != nullptr)
        {
            implCodes_ += GetDoubleVars(indent);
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
            GetLeqInfo(i, local_valid_func, update_func);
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
        std::string str_arg;
        std::string upper_expr;
        std::string lower_expr;
        std::string init_expr;
        std::string update_last;
        for (const auto &input_arg : input_args_)
        {
            auto input_arg_str = input_arg->Str();
            invokeCodes_ += "    uint64_t " + input_arg_str + " = tiling_data.get_" + input_arg_str + "();\n";
        }
        invokeCodes_ += "    int32_t num_var = " + std::to_string(search_args_.size()) + ";\n";
        invokeCodes_ += "    int32_t num_leq = " + std::to_string(leqs_.size()) + ";\n";

        for (size_t i = 0u; i < search_args_.size(); i++)
        {
            if (i != 0)
            {
                upper_expr += ", ";
                lower_expr += ", ";
                init_expr += ", ";
                update_last += ", ";
            }
            std::string max_value_str = "static_cast<uint64_t>(";
            max_value_str += max_value_[search_args_[i]]->Str();
            max_value_str += ")";
            upper_expr += max_value_str;
            std::string min_value_str = "static_cast<uint64_t>(";
            min_value_str += min_value_[search_args_[i]]->Str();
            min_value_str += ")";
            lower_expr += min_value_str;
            init_expr += init_value_.size() > 0 ? ("static_cast<uint64_t>(" + init_value_[search_args_[i]]->Str() + ")") : max_value_str;
            update_last += innest_dim_[i] ? "true" : "false";
        }
        invokeCodes_ += "    uint64_t init_vars[num_var] = {" + init_expr + "};\n";
        invokeCodes_ += "    uint64_t upper_bound[num_var] = {" + upper_expr + "};\n";
        invokeCodes_ += "    uint64_t lower_bound[num_var] = {" + lower_expr + "};\n";
        invokeCodes_ += "    bool update_last[num_var] = {" + update_last + "};\n";

        invokeCodes_ += "    int32_t solution_num = 0;\n";
        invokeCodes_ += "    uint64_t* solution = new uint64_t[num_var * top_num];\n";
        invokeCodes_ += "    SolverInput input = {num_var, num_leq, upper_bound, lower_bound, init_vars, update_last};\n";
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
        invokeCodes_ += "    uint64_t top_num = 5;\n";
        invokeCodes_ += "    uint64_t search_length = 1;\n";
        invokeCodes_ += "    uint64_t iterations = 3;\n";
        invokeCodes_ += "    bool get_log = false;\n";
        invokeCodes_ += "    bool simple_ver = false;\n";
        invokeCodes_ += "    double momentum_factor = 0.9;\n";

        invokeCodes_ += "    SolverConfig cfg = {top_num, search_length, iterations, simple_ver, get_log, momentum_factor};\n";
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
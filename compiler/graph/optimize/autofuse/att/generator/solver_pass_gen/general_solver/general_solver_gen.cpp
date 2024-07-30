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

namespace att
{
    void GeneralSolverGen::SetSearchArgs(const std::vector<Expr> &search_args)
    {
        for (const auto &arg : search_args)
        {
            search_args_.emplace_back(arg);
        }
    }

    void GeneralSolverGen::SetInputArgs(const std::vector<Expr>& input_args)
    {
        input_args_ = input_args;
    }

    void GeneralSolverGen::SetConstArgs(const std::map<Expr, uint32_t> &const_args)
    {
        for (const auto &pair : const_args)
        {
            const_args_.emplace_back(pair.first);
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
            if (g_hardware_name_map.count(pair.first))
            {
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
    }

    void GeneralSolverGen::SetCutCons(const std::vector<Expr> &cut_cons)
    {
        Expr penalty;
        for (const auto &cons_expr : cut_cons)
        {
            penalty = Max(cons_expr, IntImm(0));
            leq_cost_ = Add(leq_cost_, Mul(penalty, penalty));
            leqs_.emplace_back(cons_expr);
        }
    }

    void GeneralSolverGen::SetExprRelation(const std::map<Expr, Expr> &expr_relation)
    {
        for (const auto &pair : expr_relation)
        {
            expr_relation_[pair.first] = pair.second;
        }
    }

    void GeneralSolverGen::SetInnestDim(const std::vector<Expr> &innest_dim)
    {
        bool has_found;
        for (const auto &arg : search_args_)
        {
            has_found = false;
            for (const auto &innest_arg : innest_dim)
            {
                if (arg->Str() == innest_arg->Str())
                {
                    has_found = true;
                    break;
                }
            }
            innest_dim_.push_back(has_found);
        }
    }

    std::string GeneralSolverGen::GetDoubleVars(std::string indent)
    {
        std::string arg;
        std::string codes;
        for (size_t i = 0; i < search_args_.size(); i++)
        {
            arg = search_args_[i]->Str();
            codes += indent + "double " + arg + " = static_cast<double>(vars[" + arg + "_idx]);\n";
        }
        return codes;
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
        construct_func = "GeneralSolver";
        construct_func += tiling_case_id_;
        construct_func += "(const SolverConfig& config, const TilingData& tilingData) : GeneralSolver(config) {\n";
        for (const auto &const_arg : const_args_)
        {
            str_arg = const_arg->Str();
            construct_func += "            " + str_arg + " = tilingData.get_" + str_arg + "();\n";
        }
        construct_func += "        }\n";
        implCodes_ += "        " + construct_func + "\n";
        implCodes_ += "        void MapVarVal(uint32_t vars[]) override;\n";
        implCodes_ += "        double GetObj(uint32_t vars[]) override;\n";
        implCodes_ += "        double GetBuffCost(uint32_t vars[]) override;\n";
        implCodes_ += "        double GetLeqCost(uint32_t vars[]) override;\n";
        implCodes_ += "        bool CheckLocalValid(double leqs[], int32_t idx) override;\n";
        implCodes_ += "        void UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[]) override;\n";

        implCodes_ += "        void GetResult(int32_t solution_num, uint32_t* solution);\n";

        implCodes_ += "    private:\n";
        for (size_t i = 0; i < search_args_.size(); i++)
        {
            implCodes_ += "        const uint32_t " + search_args_[i]->Str() + "_idx = " + std::to_string(i) + ";\n";
        }
        for (const auto &const_arg : const_args_)
        {
            implCodes_ += "        uint32_t " + const_arg->Str() + ";\n";
        }
        implCodes_ += "};\n";
        return true;
    }

    bool GeneralSolverGen::GenGetFunc(FuncType func_type)
    {
        std::string func_name;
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
        else if (func_type == FuncType::LEQ)
        {
            func_name = "GetLeqCost";
            expr = leq_cost_;
        }
        implCodes_ += "double GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::";
        implCodes_ += func_name;
        implCodes_ += "(uint32_t vars[])\n";
        implCodes_ += "{\n";
        implCodes_ += GetDoubleVars("    ");
        implCodes_ += "    return " + expr->Str() + ";\n";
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
        for (size_t j = 0; j < leqs_.size(); j++)
        {
            if (leqs_[j]->Contains(search_args_[i]))
            {
                temp += temp.size() > 0 ? " && " : "";
                temp += "leqs[" + std::to_string(j) + "] <= 0";
                update_func += "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
            }
        }
        local_valid_func += "        return " + temp + ";\n";
        return true;
    }

    bool GeneralSolverGen::GenLeqInfo()
    {
        std::string local_valid_func;
        std::string update_func;
        local_valid_func = "bool GeneralSolver";
        local_valid_func += tiling_case_id_;
        local_valid_func += "::CheckLocalValid(double leqs[], int32_t idx)\n{\n";
        update_func = "void GeneralSolver";
        update_func += tiling_case_id_;
        update_func += "::UpdateLeqs(uint32_t vars[], int32_t idx, double leqs[])\n{\n";
        update_func += GetDoubleVars("    ");
        for (size_t i = 0; i < search_args_.size(); i++)
        {
            GetLeqInfo(i, local_valid_func, update_func);
        }
        update_func += "    } else if (idx == -1) {\n";
        for (size_t j = 0; j < leqs_.size(); j++)
        {
            update_func += "        leqs[" + std::to_string(j) + "] = " + leqs_[j]->Str() + ";\n";
        }
        local_valid_func += "    }\n return true;\n}\n\n";
        update_func += "    }\n}\n\n";
        implCodes_ += local_valid_func;
        implCodes_ += update_func;
        return true;
    }

    bool GeneralSolverGen::GenMapVarVal()
    {
        implCodes_ += "void GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::MapVarVal(uint32_t vars[])\n{\n";
        implCodes_ += GetDoubleVars("    ");
        for (const auto &pair : expr_relation_)
        {
            implCodes_ += "    std::cout << \"" + pair.first->Str() + " = \" << " + pair.second->Str() + " << std::endl;\n";
        }
        implCodes_ += "}\n\n";
        return true;
    }

    bool GeneralSolverGen::GenGetResult()
    {
        implCodes_ += "void GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::GetResult(int32_t solution_num, uint32_t* solution)\n{\n";
        implCodes_ += "    std::cout << \"solution num = \" << solution_num << std::endl;\n";
        implCodes_ += "    for (int32_t i = 0; i < solution_num; i++) {\n";
        implCodes_ += "        std::cout << \"Top\" << (i + 1) << \":\" << std::endl;\n";
        implCodes_ += "        MapVarVal(solution + i * GetVarNum());\n";
        implCodes_ += "        std::cout << std::endl;\n";
        implCodes_ += "    }\n";
        implCodes_ += "}\n\n";
        return true;
    }

    bool GeneralSolverGen::CreateInput()
    {
        std::string str_arg;
        std::string upper_expr;
        std::string init_expr;
        std::string update_last;
        for (const auto &const_arg : const_args_)
        {
            str_arg = const_arg->Str();
            invokeCodes_ += "    uint32_t " + str_arg + " = tilingData.get_" + str_arg + "();\n";
        }
        for (const auto& input_arg : input_args_) {
            auto input_arg_str = input_arg->Str();
            invokeCodes_ += "    uint32_t " + input_arg_str + " = tilingData.get_" + input_arg_str + "();\n";
        }
        invokeCodes_ += "    int32_t num_var = " + std::to_string(search_args_.size()) + ";\n";
        invokeCodes_ += "    int32_t num_leq = " + std::to_string(leqs_.size()) + ";\n";

        for (size_t i = 0; i < search_args_.size(); i++)
        {
            if (i != 0)
            {
                upper_expr += ", ";
                init_expr += ", ";
                update_last += ", ";
            }
            std::string max_value_str = "static_cast<uint32_t>(";
            max_value_str += max_value_[search_args_[i]]->Str();
            max_value_str += ")";
            upper_expr += max_value_str;
            init_expr += init_value_.size() > 0 ? ("static_cast<uint32_t>(" + init_value_[search_args_[i]]->Str() + ")") : max_value_str;
            update_last += innest_dim_[i] ? "true" : "false";
        }
        invokeCodes_ += "    uint32_t init_vars[num_var] = {" + init_expr + "};\n";
        invokeCodes_ += "    uint32_t upper_bound[num_var] = {" + upper_expr + "};\n";
        invokeCodes_ += "    bool update_last[num_var] = {" + update_last + "};\n";

        invokeCodes_ += "    int32_t solution_num = 0;\n";
        invokeCodes_ += "    uint32_t* solution = new uint32_t[num_var * top_num];\n";
        invokeCodes_ += "    SolverInput input = {num_var, num_leq, upper_bound, init_vars, update_last};\n";
        invokeCodes_ += "\n";
        return true;
    }

    bool GeneralSolverGen::RunSolver()
    {
        invokeCodes_ += "    GeneralSolver";
        invokeCodes_ += tiling_case_id_;
        invokeCodes_ += "* solver = new GeneralSolver";
        invokeCodes_ += tiling_case_id_;
        invokeCodes_ += "(cfg, tilingData);\n";
        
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

    bool GeneralSolverGen::CreateConfig()
    {
        invokeCodes_ += "    uint32_t top_num = 5;\n";
        invokeCodes_ += "    uint32_t search_length = 1;\n";
        invokeCodes_ += "    uint32_t iterations = 3;\n";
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
        // 调用函数
        implCodes_ += GenSolverInvokeFunc();
        return implCodes_;
    }

    std::string GeneralSolverGen::GenSolverInvokeFunc()
    {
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

    std::string GeneralSolverGen::GenSolverInvoke()
    {
        std::string invoke_func = "GenGeneralSolver(tilingData);\n";
        return invoke_func;
    }
}
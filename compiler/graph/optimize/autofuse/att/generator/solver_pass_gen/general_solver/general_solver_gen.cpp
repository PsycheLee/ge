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
        implCodes_ += "        void DisplayVarVal(uint64_t* vars) override;\n";
        implCodes_ += "        double GetObj(uint64_t* vars) override;\n";
        implCodes_ += "        double GetBuffCost(uint64_t* vars) override;\n";
        implCodes_ += "        double GetLeqCost(uint64_t* vars) override;\n";
        implCodes_ += "        bool CheckLocalValid(double* leqs, int32_t idx) override;\n";
        implCodes_ += "        void UpdateLeqs(uint64_t* vars, int32_t idx, double* leqs) override;\n";

        implCodes_ += "        void MapVarVal(uint64_t* vars, TilingData& tiling_data);\n";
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
            temp = "    if (idx == " + search_args_[i]->Str() + "_idx) {\n";
        }
        else
        {
            temp = "    } else if (idx == " + search_args_[i]->Str() + "_idx) {\n";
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

    bool GeneralSolverGen::GenDisplayVarVal()
    {
        std::string indent = "    ";
        implCodes_ += "void GeneralSolver";
        implCodes_ += tiling_case_id_;
        implCodes_ += "::DisplayVarVal(uint64_t* vars)\n{\n";
        implCodes_ += GetDoubleVars(indent);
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
        implCodes_ += "::GetResult(int32_t solution_num, uint64_t* solution, TilingData& tiling_data)\n{\n";
        implCodes_ += "    if (solution_num > 0) {\n";
        implCodes_ += "        MapVarVal(solution, tiling_data);\n";
        implCodes_ += "    }\n";
        implCodes_ += "}\n\n";
        return true;
    }

    std::string GeneralSolverGen::InitiateValue()
    {
        std::string upper_expr;
        std::string lower_expr;
        std::string init_expr;
        std::string update_last;
        std::string codes = "";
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
        codes += "    // (可修改参数) 待求解变量的初始值,算法趋向于求初始值附近的局部最优解\n";
        codes += "    uint64_t init_vars[num_var] = {" + init_expr + "};\n";
        codes += "    // (可修改参数) 待求解变量的上界,过大的上界将导致搜索范围与耗时增加,过小的上界更有可能获得较差的局部最优解\n";
        codes += "    uint64_t upper_bound[num_var] = {" + upper_expr + "};\n";
        codes += "    // (可修改参数) 待求解变量的下界,过小的下界将导致搜索范围与耗时增加,过大的下界更有可能获得较差的局部最优解\n";
        codes += "    uint64_t lower_bound[num_var] = {" + lower_expr + "};\n";
        codes += "    // (可修改参数) 最后更新的待求解变量,设置为true的对应变量会更接近初始值\n";
        codes += "    bool update_last[num_var] = {" + update_last + "};\n";
        codes += "    // 初始化解的个数为0\n";
        codes += "    int32_t solution_num = 0;\n";
        codes += "    // 为求解器的输出分配内存\n";
        codes += "    uint64_t* solution = new uint64_t[num_var * cfg.top_num];\n";
        codes += "    // 通用求解器的输入参数\n";
        return codes;
    }

    bool GeneralSolverGen::CreateInput()
    {
        invokeCodes_ += "    // 以下参数若未注明是可修改参数,则不建议修改\n";
        for (const auto &input_arg : input_args_)
        {
            invokeCodes_ += "    uint64_t " + input_arg->Str() + " = tiling_data.get_" + input_arg->Str() + "();\n";
        }
        invokeCodes_ += "    // 由modelinfo传入的待求解变量个数\n";
        invokeCodes_ += "    int32_t num_var = " + std::to_string(search_args_.size() - fixed_args_.size()) + ";\n";
        invokeCodes_ += "    // 由modelinfo传入的不等式约束个数\n";
        invokeCodes_ += "    int32_t num_leq = " + std::to_string(leqs_.size()) + ";\n";
        invokeCodes_ += InitiateValue();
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
        invokeCodes_ += "        // 导入通用求解器的输入参数并完成初始化\n";
        invokeCodes_ += "        if (solver -> Init(input)) {\n";
        invokeCodes_ += "            // 运行通用求解器并获取算法的解\n";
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
        invokeCodes_ += "    /*\n";
        invokeCodes_ += "    (可修改变量)\n";
        invokeCodes_ += "    SolverConfig:用于控制通用求解器求解质量的超参数\n";
        invokeCodes_ += "      top_num:保留目标函数最优的前top_num个解,用户可以打印这些解并从中选取较优项(默认值为5)\n";
        invokeCodes_ += "      search_length:在可行域内执行局部搜索的搜索范围,当搜索范围内存在更优的解时会将该解视为候选\n";
        invokeCodes_ += "        搜索范围越大,越有可能获取更优的解,但求解耗时更长(默认值为1)\n";
        invokeCodes_ += "      iterations:启发式求解算法的迭代轮次上限,算法最多执行iterations次,并在满足早停逻辑时提前退出\n";
        invokeCodes_ += "        在不满足早停逻辑的前提下,设置更大的iterations算法有机会取得更好的解,但求解耗时更长(默认值为500)\n";
        invokeCodes_ += "      get_log:在每轮循环时输出tiling_data当前状态信息\n";
        invokeCodes_ += "      simple_ver:用户可以选择使用的求解器版本(高效率版/高性能版)\n";
        invokeCodes_ += "        高效率版采用二分搜索逻辑搜索更优解,变量求解顺序相对简单\n";
        invokeCodes_ += "        高性能版会检查搜索范围内所有的可行解,同时采用更精细的变量求解顺序\n";
        invokeCodes_ += "        高性能版的耗时相对更长,但是可能取到比高效率版更优的解(默认采用高效率版)\n";
        invokeCodes_ += "      momentum_factor:更新变量信息时所采用的动量因子\n";
        invokeCodes_ += "        在选取变量时,变量的动量值为momentum * momentum_factor + update_value * (1 - momentum_factor)\n";
        invokeCodes_ += "        动量因子越大,求解器越可能反复选取同一个变量进行更新(默认值为0.9)\n";
        invokeCodes_ += "    */\n";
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
        GenDisplayVarVal();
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
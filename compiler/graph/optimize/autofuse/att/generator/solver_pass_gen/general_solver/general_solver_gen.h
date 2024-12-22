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
#ifndef ATT_GENERAL_SOLVER_GEN_H_
#define ATT_GENERAL_SOLVER_GEN_H_
#include <map>
#include <set>
#include <vector>
#include "base/base_types.h"
#include "util/code_printer.h"
#include "util/base_types_printer.h"
#include "generator/solver_pass_gen/solver_gen.h"
namespace att
{
  enum class FuncType
  {
    OBJ = 0,
    LEQ = 1,
    BUFFER = 2,
  };

  class GeneralSolverGen : public SolverGen
  {
  public:
    explicit GeneralSolverGen(const std::string &tiling_caseId, const std::string &type_name, bool open_dt = false, bool training = false)
      : SolverGen(tiling_caseId, type_name), open_dt_(open_dt), training_(training) {}
    ~GeneralSolverGen() = default;
    std::string GenSolverClassImpl() override;
    std::string GenSolverFuncImpl() override;
    std::string GenSolverFuncInvoke() override;
    
    std::string GenSolverDTImpl();
    std::string GenSolverDTInvoke();

    void SetSearchArgs(const std::vector<Expr> &search_args);
    void SetSolvedArgs(const std::vector<Expr> &solved_args);
    void SetConstArgs(const std::map<Expr, uint32_t> &const_args);
    void SetInputAlign(const std::map<Expr, uint32_t> &input_align);

    void SetObj(const std::map<PipeType, Expr> &obj);
    void SetBufferCons(const std::map<HardwareDef, Expr> &buffer_cons);
    void SetCutCons(const std::vector<Expr> &cut_cons);
    void SetExprRelation(const std::map<Expr, Expr> &expr_relation, const std::map<Expr, Expr> &vars_relation);
    void SetMaxValue(const std::map<Expr, Expr> &max_value);
    void SetMinValue(const std::map<Expr, Expr> &min_value);
    void SetInitValue(const std::map<Expr, Expr> &init_value);
    void SetInputArgs(const std::vector<Expr> &input_args);
    void SetInnestDim(const std::vector<Expr> &innest_dim);

    void FixVar(uint64_t var_idx, uint32_t value);
    void FixRange(uint64_t var_idx, uint16_t lower_bound, uint16_t upper_bound);

    void SetClassName(const std::string &class_name);

  private:
    bool CheckUseful(Expr arg);
    bool GetLeqInfo(int i, std::string &local_valid_func, std::string &update_func);
    
    std::string GetDoubleVars(const std::string &indent, const std::vector<Expr> &related_expr);
    std::string GetUIntVars(const std::string &indent);
    std::string GenAnnotation(FuncType func_type);
    std::string GenDiffAnnotation(FuncType func_type);
    std::string GetWeightedDiff(FuncType func_type);
    std::string InitiateMemoryPool();
    std::string GenMemoryPool();
    std::string InitiateValue();
    std::string InitiateDefInputs();
    std::string GenClassAnotataion();
    std::string GenArgDef(std::vector<Expr> args);
    std::string InitiateArgs(std::vector<Expr> args);
    std::string InitiateDefArgs(std::vector<Expr> args);
    
    std::string GenAlignInput(const Expr arg, const std::string indent);
    std::string GenDTInit();
    bool GenVarDef();
    bool GenFuncDef();

    bool GenConstVars();
    bool GenClassDef();
    bool GenBuffFunc();
    bool GenBuffExpr();
    bool GenInit();
    Expr GenFuncExpr(FuncType func_type);
    bool GenSubFunc(const std::map<std::string, Expr> &funcs);
    
    bool GenGetFunc(FuncType func_type);
    bool GenGetSmoothObj();
    bool GenGetWeightedDiff(FuncType func_type);
    bool GenLeqInfo();
    bool GenMapVarVal();
    bool GenDisplayVarVal();
    bool GenGetResult();

    bool CreateInput();
    bool CreateConfig();
    bool RunSolver(bool is_dt = false);
    bool IsRelated(const Expr &expr);

    std::vector<Expr> search_args_;
    std::vector<Expr> input_args_;
    std::vector<Expr> solved_args_;
    std::vector<Expr> hardware_args_;
    std::vector<bool> innest_dim_;
    std::map<uint64_t, uint32_t> fixed_args_;
    std::map<Expr, uint32_t> const_args_;
    std::map<Expr, uint32_t> input_align_;
    std::map<Expr, Expr> expr_relation_;
    std::map<Expr, Expr> max_value_;
    std::map<Expr, Expr> min_value_;
    std::map<Expr, Expr> init_value_;

    std::map<std::string, Expr> obj_;
    std::map<std::string, Expr> buffer_cost_;
    std::map<std::string, Expr> leq_cost_;
    std::map<std::string, uint64_t> leq_map_;
    std::vector<Expr> leqs_;
    bool open_dt_{false};
    bool training_{false};

    std::string implCodes_ = "";
    std::string invokeCodes_ = "";
  };
} // namespace att
#endif

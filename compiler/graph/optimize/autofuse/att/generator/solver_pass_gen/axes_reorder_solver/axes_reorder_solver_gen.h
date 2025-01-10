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
#ifndef ATT_AXES_REORDER_SOLVER_GEN_H_
#define ATT_AXES_REORDER_SOLVER_GEN_H_
#include <map>
#include <vector>
#include <string>
#include <algorithm>
#include "base/base_types.h"
#include "util/code_printer.h"
#include "util/base_types_printer.h"
#include "generator/solver_pass_gen/solver_gen.h"
namespace att {
  enum class ConsType
  {
    BUFFER = 0,
    CUT = 1,
    MCMIXED = 2,
    ALL = 3,
  };

  enum class InputType
  {
    INPUT = 0,
    TILING = 1,
  };

  enum class VarsType
  {
    PUREMC = 0,
    LOCALBUFFER = 1,
  };

  class AxesReorderSolverGen : public SolverGen
  {
  public:
    explicit AxesReorderSolverGen(const std::string &tiling_case_id, const std::string &type_name)
        : SolverGen(tiling_case_id, type_name) {}
    ~AxesReorderSolverGen() = default;
    std::string GenSolverClassImpl() override;
    std::string GenSolverFuncImpl() override;
    std::string GenSolverFuncInvoke() override;

    void SetInputArgs(const std::vector<Expr> &input_args) { input_args_ = input_args; }
    void SetConstArgs(const std::map<Expr, uint32_t, ExprCmp> &const_vars) {
      std::vector<Expr> const_args;
      const_vars_map_ = const_vars;
      for (const auto &pair : const_vars_map_) {
        const_args.push_back(pair.first);
      }
      const_args_ = const_args;
    }
    void SetBufferUseAlg(const std::map<HardwareDef, Expr> &hardware_use_map) {
      hardware_use_map_ = hardware_use_map;
    }
    void SetArgAlignMap(const std::map<Expr, uint32_t, ExprCmp> &arg_align_map) {
      arg_align_map_ = arg_align_map;
    }
    void SetInputAlign(const std::map<Expr, uint32_t> &input_align);
    void SetTotalCutCons(const std::vector<Expr> &total_cut_cons) { total_cut_cons_ = total_cut_cons; }
    void SetFromAxesMap(const std::map<Expr, std::vector<Expr>, ExprCmp> &from_axes_map) { from_axes_map_ = from_axes_map; }
    void SetVarPriority(const std::map<Expr, uint32_t, ExprCmp> &priority) { priority_map_ = priority; }
    void Arrange();
  private:
    static bool VarCmp(Expr &a, Expr &b);
    void ReorderVars();
    void GetMCArgs();
    void GetLocalBufferTilingVars();
    void GetLargestAlign(const Expr &arg, uint32_t &max_align);
    bool IsBindMulticore(const Expr &arg);
    bool IsMulticoreArg(const Expr &arg);
    std::pair<std::vector<Expr>, std::vector<Expr>> SortConsArgs(const Expr &expr, bool &is_mc_mixed);
    std::string ObtainRelatedVars(Expr &expr);
    std::string InitiateArgs();
    std::string InitiateBufferConsArgs(uint32_t cons_idx, HardwareDef hardware, const Expr &cons);
    std::string InitiateCutConsArgs(uint32_t cons_idx, const Expr &cons, bool &is_mc_mixed);
    std::string GenConsFunc(uint32_t cons_idx, ConsType cons_type, const Expr &cons, const std::vector<Expr> &rel_tiling_vars, const std::vector<Expr> &rel_cons_vars);
    std::string SetVarCons(const Expr &arg, const std::vector<Expr> &all_cons);
    std::string GenUpperBoundFunc(const Expr &var);
    std::string GenUpperBoundInfo(const Expr &var);
    std::string SetInputVars(InputType input_type);
    std::string SetInputCons(std::vector<Expr> cons);
    std::string SetTilingVars(VarsType var_type);
    std::string GenInputInfo(std::vector<Expr> &all_cons, std::vector<Expr> &local_buffer_cons, std::vector<Expr> &mc_mixed_cons);
    std::string GenInput(std::vector<Expr> &all_cons, std::vector<Expr> &local_buffer_cons, std::vector<Expr> &mc_mixed_cons);
    std::string GenSetTiling();
    std::vector<uint32_t> GetArgRelateCons(const Expr &arg, const std::vector<Expr> &all_cons);
    std::vector<Expr> mc_args_;
    std::vector<Expr> input_args_;
    std::vector<Expr> const_args_;
    std::vector<Expr> total_cut_cons_;
    std::vector<Expr> local_buffer_tiling_vars_;
    std::map<Expr, uint32_t, ExprCmp> input_align_;
    std::map<Expr, uint32_t, ExprCmp> const_vars_map_;
    std::map<Expr, uint32_t, ExprCmp> arg_align_map_;
    std::map<HardwareDef, Expr> hardware_use_map_;
    std::map<Expr, std::vector<Expr>, ExprCmp> from_axes_map_;
    static std::map<Expr, uint32_t, ExprCmp> priority_map_;
  };
}
#endif
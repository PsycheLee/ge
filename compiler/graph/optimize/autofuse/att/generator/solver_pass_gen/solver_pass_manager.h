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
#ifndef ATT_SOLVER_PASS_MANAGER_H_
#define ATT_SOLVER_PASS_MANAGER_H_
#include <string>
#include <utility>
#include <algorithm>
#include "base/base_types.h"
#include "generator/preprocess/args_manager.h"
#include "generator/solver_pass/solver.h"
#include "generator/solver_pass_gen/general_solver/general_solver_gen.h"
#include "generator/solver_pass_gen/l0_solver/l0_solver_gen.h"
#include "generator/solver_pass_gen/l2_solver/l2_solver_gen.h"
#include "util/base_types_printer.h"

namespace att
{
  class SolverPassManager
  {
  public:
    static std::string
    GenCommonBaseClasses(std::vector<ArgsManager> args_managers, bool open_dt=false);
    SolverPassManager(ArgsManager args_manager, uint32_t case_id, const std::string &type_name, bool open_dt=false, bool training=false)
        : args_manager_(args_manager), case_id_(case_id), tiling_data_type_(type_name), open_dt_(open_dt), training_(training) {}
    std::pair<std::string, std::string> GenPass();
    std::string GenDTInvokeCodes();
    std::string GetReadWriteTiling();
  private:
    // solver pass
    static bool CheckArgExist(Expr newArg, std::vector<Expr> args);
    static std::vector<Expr> GetL0Args(ArgsManager args_manager, bool is_solved);
    static bool IsNeedSolver(std::vector<ArgsManager> args_managers,
                             SolverType type);
    static std::string GenBaseClass(SolverType type);

    std::map<Expr, uint32_t> GetInputsAlign();

    std::pair<std::string, std::string> SolverPassGen(SolverType type);
    std::pair<std::string, std::string> L0SolverPassGen();
    std::pair<std::string, std::string> L2SolverPassGen();
    std::pair<std::string, std::string> GeneralSolverPassGen();
    ArgsManager args_manager_;
    uint32_t case_id_;
    std::string tiling_data_type_;
    bool open_dt_{false};
    bool training_{false};
  };
} // namespace att
#endif
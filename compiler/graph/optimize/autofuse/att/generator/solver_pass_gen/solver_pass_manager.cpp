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
#include "solver_pass_manager.h"

namespace att
{
  const uint32_t SUCCESS = 0;
  const uint32_t FAILED = 1;
  bool SolverPassManager::CheckArgExist(Expr new_arg, std::vector<Expr> args)
  {
    for (auto arg : args)
    {
      if (new_arg->Str() == arg->Str())
      {
        return true;
      }
    }
    return false;
  }

  std::vector<Expr> SolverPassManager::GetL0Args(ArgsManager args_manager, bool is_solved = false)
  {
    std::vector<Expr> l0_args;
    if (is_solved)
    {
      const std::vector<Expr> &solved_args = args_manager.GetSolvedVars();
      for (const auto &arg : solved_args)
      {
        const auto &related_hardware = args_manager.GetRelatedHardware(arg);
        if ((std::find(related_hardware.begin(), related_hardware.end(), HardwareDef::L0A) != related_hardware.end()) ||
            (std::find(related_hardware.begin(), related_hardware.end(), HardwareDef::L0B) != related_hardware.end()) ||
            (std::find(related_hardware.begin(), related_hardware.end(), HardwareDef::L0C) != related_hardware.end()))
        {
          l0_args.emplace_back(arg);
        }
      }
      return l0_args;
    }
    std::vector<Expr> l0A_args = args_manager.GetSearchableVars(HardwareDef::L0A);
    std::vector<Expr> l0B_args = args_manager.GetSearchableVars(HardwareDef::L0B);
    std::vector<Expr> l0C_args = args_manager.GetSearchableVars(HardwareDef::L0C);
    for (auto arg : l0C_args)
    {
      if (!CheckArgExist(arg, l0_args))
      {
        l0_args.emplace_back(arg);
      }
    }
    for (auto arg : l0A_args)
    {
      if (!CheckArgExist(arg, l0_args))
      {
        l0_args.emplace_back(arg);
      }
    }
    for (auto arg : l0B_args)
    {
      if (!CheckArgExist(arg, l0_args))
      {
        l0_args.emplace_back(arg);
      }
    }
    return l0_args;
  }

  std::pair<std::string, std::string> SolverPassManager::L0SolverPassGen()
  {
    std::string impl_codes,invoke_codes = "";
    std::pair<std::string, std::string> codes;
    std::vector<Expr> l0_args = GetL0Args(args_manager_);
    if (l0_args.size() == 0)
    {
      codes = std::make_pair(impl_codes, invoke_codes);
      return codes;
    }
    std::map<HardwareDef, Expr> buffer_use_map;
    std::vector<Expr> mc_args;
    std::map<Expr, Expr, ExprCmp> father_args_map, arg_max_value_map;
    std::map<Expr, uint32_t, ExprCmp> arg_align_map;
    buffer_use_map = args_manager_.GetTotalHardwareCons();
    mc_args = args_manager_.GetSearchableVars(HardwareDef::CORENUM);
    auto search_args = args_manager_.GetSearchableVars();
    for (auto arg : search_args)
    {
      auto father_arg = args_manager_.GetParentVars(arg);
      if (!father_arg.empty()) {
        father_args_map[arg] = father_arg[0];
      }
      uint32_t align = args_manager_.GetVarAlignValue(arg);
      arg_align_map[arg] = align;
      arg_max_value_map[arg] = args_manager_.GetMaxValue(arg);
    }
    for (auto it : father_args_map)
    {
      auto father_arg = it.second;
      if (arg_align_map.find(father_arg) == arg_align_map.end())
      {
        uint32_t align = args_manager_.GetVarAlignValue(father_arg);
        arg_align_map[father_arg] = align;
      }
    }
    L0TileSolverGen solverGen("case" + std::to_string(case_id_));
    solverGen.SetL0Args(l0_args);
    solverGen.SetBufferUseAlg(buffer_use_map);
    solverGen.SetMulticoreArgs(mc_args);
    solverGen.SetFatherArgsMap(father_args_map);
    solverGen.SetArgAlignMap(arg_align_map);
    solverGen.SetConstVars(args_manager_.GetConstVars());
    solverGen.SetArgtMaxValueMap(arg_max_value_map);
    impl_codes = solverGen.GenSolverImpl();
    invoke_codes = solverGen.GenSolverInvoke();
    codes = std::make_pair(impl_codes, invoke_codes);
    args_manager_.SetSolvedVars(l0_args);
    return codes;
  }

  std::pair<std::string, std::string> SolverPassManager::L2SolverPassGen()
  {
    std::string impl_codes = "";
    std::string invoke_codes = "";
    std::pair<std::string, std::string> codes;
    std::vector<Expr> l0_args = GetL0Args(args_manager_, true);
    std::vector<Expr> l2_args = args_manager_.GetSearchableVars(HardwareDef::L2);
    if (l2_args.size() == 0) {
      return codes;
    }
    auto buffer_use_map = args_manager_.GetTotalHardwareCons();
    std::vector<Expr> input_args = args_manager_.GetInputVars();
    Expr l2_use = buffer_use_map[HardwareDef::L2];
    auto search_args = args_manager_.GetSearchableVars();
    std::map<Expr, uint32_t, ExprCmp> arg_align_map;
    std::map<Expr, Expr, ExprCmp> arg_max_value_map;
    for (auto arg : search_args)
    {
      uint32_t align = args_manager_.GetVarAlignValue(arg);
      arg_align_map[arg] = align;
      arg_max_value_map[arg] = args_manager_.GetMaxValue(arg);
    }
    for (auto arg : l0_args)
    {
      uint32_t align = args_manager_.GetVarAlignValue(arg);
      arg_align_map[arg] = align;
      arg_max_value_map[arg] = args_manager_.GetMaxValue(arg);
    }
    L2TileSolverGen solverGen("case" + std::to_string(case_id_));
    solverGen.SetArgAlignMap(arg_align_map);
    solverGen.SetL0Args(l0_args);
    solverGen.SetL2Args(l2_args);
    solverGen.SetL2Use(l2_use);
    solverGen.SetConstVars(args_manager_.GetConstVars());
    solverGen.SetArgtMaxValueMap(arg_max_value_map);
    solverGen.SetInputArgs(input_args);
    impl_codes = solverGen.GenSolverImpl();
    invoke_codes = solverGen.GenSolverInvoke();
    codes = std::make_pair(impl_codes, invoke_codes);
    args_manager_.SetSolvedVars(l2_args);
    return codes;
  }

  std::pair<std::string, std::string>
  SolverPassManager::SolverPassGen(SolverType type)
  {
    std::pair<std::string, std::string> codes;
    if (type == SolverType::L0_TILE)
    {
      codes = L0SolverPassGen();
    }
    else if (type == SolverType::L2_TILE)
    {
      codes = L2SolverPassGen();
    }
    else if (type == SolverType::SEARCH_TILE)
    {
      args_manager_.DoVarsReplace();
      codes = GeneralSolverPassGen();
    }
    else
    {
      ATTLOGE(FAILED, "Solver type is invalid");
    }
    return codes;
  }

  std::pair<std::string, std::string> SolverPassManager::GenPass()
  {
    std::string impl_codes = "";
    std::string invoke_codes = "";
    std::pair<std::string, std::string> pass_codes;
    args_manager_.Process(false);
    for (uint32_t i = 0; i < static_cast<std::uint32_t>(SolverType::ERROR); i++)
    {
      SolverType type = static_cast<SolverType>(i);
      auto codes = SolverPassGen(type);
      impl_codes += codes.first;
      invoke_codes += codes.second;
    }
    pass_codes = std::make_pair(impl_codes, invoke_codes);
    return pass_codes;
  }

  bool SolverPassManager::IsNeedSolver(std::vector<ArgsManager> args_managers,
                                       SolverType type)
  {
    if (type == SolverType::L0_TILE)
    {
      for (auto args_manager : args_managers)
      {
        std::vector<Expr> l0_args = GetL0Args(args_manager);
        if (l0_args.size() > 0)
        {
          return true;
        }
      }
      return false;
    }
    if (type == SolverType::L2_TILE)
    {
      for (auto args_manager : args_managers)
      {
        std::vector<Expr> l2_args =
            args_manager.GetSearchableVars(HardwareDef::L2);
        if (l2_args.size() > 0)
        {
          return true;
        }
      }
      return false;
    }
    if (type == SolverType::SEARCH_TILE)
    {
      for (auto args_manager : args_managers)
      {
        std::vector<Expr> l0_args = GetL0Args(args_manager);
        std::vector<Expr> l2_args =
            args_manager.GetSearchableVars(HardwareDef::L2);
        if (l0_args.size() + l2_args.size() <
            args_manager.GetSearchableVars().size())
        {
          return true;
        }
      }
      return false;
    }
    return false;
  }

  std::pair<std::string, std::string> SolverPassManager::GeneralSolverPassGen()
  {
    std::string impl_codes = "";
    std::string invoke_codes = "";
    std::pair<std::string, std::string> codes;
    Expr obj;
    std::vector<Expr> search_args;
    std::vector<Expr> solved_args;
    std::vector<Expr> input_args;
    std::vector<Expr> cut_cons;
    std::vector<Expr> innest_dim;
    std::map<Expr, uint32_t> const_args;
    std::map<Expr, Expr> expr_relation;
    std::map<Expr, Expr> max_value;
    std::map<HardwareDef, Expr> buffer_cons;

    search_args = args_manager_.GetSearchableVars();
    input_args = args_manager_.GetInputVars();
    solved_args = args_manager_.GetSolvedVars();
    const_args = args_manager_.GetConstVars();
    expr_relation = args_manager_.GetExprRelations();
    obj = args_manager_.GetObjectFunc();
    buffer_cons = args_manager_.GetTotalHardwareCons();
    cut_cons = args_manager_.GetTotalCutCons();
    innest_dim = args_manager_.GetNodeInnerestDimSizes();

    for (const auto &arg : search_args)
    {
      max_value[arg] = args_manager_.GetMaxValue(arg);
    }

    GeneralSolverGen solver_gen("case" + std::to_string(case_id_));

    solver_gen.SetSearchArgs(search_args);
    solver_gen.SetExprRelation(expr_relation);
    solver_gen.SetConstArgs(const_args);
    solver_gen.SetSolvedArgs(solved_args);
    solver_gen.SetObj(obj);
    solver_gen.SetBufferCons(buffer_cons);
    solver_gen.SetInputArgs(input_args);
    solver_gen.SetCutCons(cut_cons);
    solver_gen.SetMaxValue(max_value);
    solver_gen.SetInnestDim(innest_dim);

    impl_codes = solver_gen.GenSolverImpl();
    invoke_codes = solver_gen.GenSolverInvoke();
    codes = std::make_pair(impl_codes, invoke_codes);
    args_manager_.SetSolvedVars(search_args);
    return codes;
  }

  std::string SolverPassManager::GenCommonBaseClasses(
      std::vector<ArgsManager> args_managers)
  {
    std::string base_classes = "";
    for (uint32_t i = 0; i < static_cast<std::uint32_t>(SolverType::ERROR); i++)
    {
      SolverType type = static_cast<SolverType>(i);
      if (IsNeedSolver(args_managers, type))
      {
        base_classes += GetSolver(type);
      }
    }
    return base_classes;
  }
} // namespace att
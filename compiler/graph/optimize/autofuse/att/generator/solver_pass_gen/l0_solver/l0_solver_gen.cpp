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
#include "l0_solver_gen.h"

namespace att
{
  const uint32_t SUCCESS = 0;
  const uint32_t FAILED = 1;
  std::string L0TileSolverGen::GenSolverImpl()
  {
    std::stringstream ss;
    ss << "class " << tiling_case_id_ << "L0TileSolver : public L0TileSolver {\n";
    ss << "  public:\n";
    ss << "    explicit " << tiling_case_id_ << "L0TileSolver(L0TileInput &input) : L0TileSolver(input) {};\n";
    for (auto buffer_use : buffer_use_map_)
    {
      auto hardware = buffer_use.first;
      ss << "    void Set" << BaseTypeUtils::DumpHardware(hardware) << "(uint32_t &value) { " << BaseTypeUtils::DumpHardware(hardware) << "_ = value; }\n";
    }
    ss << "    bool CheckBufferUseValid() override;\n";
    ss << "  private:\n";
    for (auto buffer_use : buffer_use_map_)
    {
      auto hardware = buffer_use.first;
      ss << "    uint32_t " << BaseTypeUtils::DumpHardware(hardware) << "_;\n";
    }
    for (auto const_var : const_vars_)
    {
      ss << "    uint32_t " << const_var.first->Str() << "{" << const_var.second << "};\n";
    }
    ss << "};\n";
    ss << "bool " << tiling_case_id_ << "L0TileSolver::CheckBufferUseValid() {\n";
    for (uint32_t i = 0; i < l0_args_.size(); i++)
    {
      ss << "  if ((input_.l0_vars == nullptr) || (" << i << " >= " << l0_args_.size() << ")) {\n";
      ss << "  #ifdef DEBUG\n";
      ss << "      ATT_LOG(\"l0_vars is nullptr or overflow\");\n";
      ss << "  #endif\n";
      ss << "      return false;\n" << "   }\n";
      ss << "  uint32_t " << l0_args_[i]->Str() << " = input_.l0_vars[" << std::to_string(i) << "].value;\n";
    }
    for (auto buffer_use : buffer_use_map_)
    {
      auto hardware = buffer_use.first;
      auto expr = buffer_use.second;
      if ((hardware != HardwareDef::L0A) && (hardware != HardwareDef::L0B) && (hardware != HardwareDef::L0C))
      {
        continue;
      }
      ss << "  uint32_t " << BaseTypeUtils::DumpHardware(hardware) << " =  " << expr->Str() << ";\n";
      ss << "  if (" << BaseTypeUtils::DumpHardware(hardware) << " > " << BaseTypeUtils::DumpHardware(hardware) << "_) {\n";
      ss << "    return false;\n" << "   };\n";
    }
    ss << "  return true;\n" << "}\n" << GenSolverInvokeFunc();
    return ss.str();
  }

  void L0TileSolverGen::GetLargestAlign(const Expr &arg, uint32_t &max_align)
  {
    if (father_args_map_.find(arg) != father_args_map_.end())
    {
      Expr father_arg = father_args_map_[arg];
      if (arg_align_map_.find(father_arg) == arg_align_map_.end())
      {
        ATTLOGE(FAILED, "arg align map does not find arg [%s]",
                father_arg->Str().c_str());
        max_align = 0;
        return;
      }
      uint32_t align = arg_align_map_[father_arg];
      max_align = std::max(max_align, align);
      GetLargestAlign(father_arg, max_align);
    }
  }

  bool L0TileSolverGen::IsMulticoreArg(const Expr &arg)
  {
    for (auto mc_arg : mc_args_)
    {
      if (mc_arg->Str() == arg->Str())
      {
        return true;
      }
    }
    return false;
  }

  bool L0TileSolverGen::IsBindMulticore(const Expr &arg)
  {
    if (IsMulticoreArg(arg))
    {
      return true;
    }
    if (father_args_map_.find(arg) == father_args_map_.end())
    {
      return false;
    }
    return IsBindMulticore(father_args_map_[arg]);
  }

  std::string L0TileSolverGen::GenSolverInvoke()
  {
    return "    Gen" + tiling_case_id_ + "L0Solver(tiling_data);\n";
  }

  std::string L0TileSolverGen::GenSolverInvokeFunc()
  {
    std::stringstream ss;
    ss << "bool Gen" << tiling_case_id_ << "L0Solver(TilingData& tiling_data)\n" << "{\n" << "  L0TileInput l0_input;\n" << "  l0_input.l0_vars = new(std::nothrow) L0Var[" << std::to_string(l0_args_.size()) << "];\n" << "  l0_input.size = " << std::to_string(l0_args_.size()) << ";\n" << "  l0_input.core_num = tiling_data.get_CORENUM();\n";
    for (uint32_t i = 0; i < l0_args_.size(); i++)
    {
      auto l0_arg = l0_args_[i];
      ss << "  L0Var " << l0_arg->Str() << ";\n";
      if (arg_max_value_map_.find(l0_arg) == arg_max_value_map_.end())
      {
        ATTLOGE(FAILED, "Ori arg map does not find l0 arg [%s]", l0_arg->Str().c_str());
        return SOLVER_GEN_ERROR;
      }
      ss << "  " << l0_arg->Str() << ".max_value = tiling_data.get_" << arg_max_value_map_[l0_arg]->Str() << "();\n";
      std::string true_or_false = IsBindMulticore(l0_arg) ? "true" : "false";
      ss << "  " << l0_arg->Str() << ".bind_multicore = "<< true_or_false << ";\n" << "  " << l0_arg->Str() << ".align = " << std::to_string(arg_align_map_[l0_arg]) << ";\n";
      if (arg_align_map_.find(l0_arg) == arg_align_map_.end())
      {
        ATTLOGE(FAILED, "Arg align map does not find l0 arg [%s]", l0_arg->Str().c_str());
        return SOLVER_GEN_ERROR;
      }
      uint32_t max_align = arg_align_map_[l0_arg];
      if (max_align == 0)
      {
        ATTLOGE(FAILED, "l0 arg [%s] align is 0", l0_arg->Str().c_str());
        return SOLVER_GEN_ERROR;
      }
      GetLargestAlign(l0_arg, max_align);
      if (max_align == 0)
      {
        ATTLOGE(FAILED, "Get largest align failed");
        return SOLVER_GEN_ERROR;
      }
      ss << "  " << l0_arg->Str() << ".prompt_align = " << std::to_string(max_align) << ";\n" << "  l0_input.l0_vars[" << std::to_string(i) << "] = " << l0_arg->Str() << ";\n";
    }
    ss << "  " << tiling_case_id_ << "L0TileSolver solver(l0_input);\n";
    for (auto buffer_use : buffer_use_map_)
    {
      auto hardware = buffer_use.first;
      auto expr = buffer_use.second;
      ss << "  solver.Set" << BaseTypeUtils::DumpHardware(hardware) << "(tiling_data." << BaseTypeUtils::DumpHardware(hardware) << ");\n";
    }
    ss << "  if (!solver.Run()) {\n" << "  #ifdef DEBUG\n" << "    ATT_LOG(\"l0 solver run failed\");\n" << "  #endif\n" << "    return false;\n" << "  }\n" << "  uint32_t *output = solver.GetOutput();\n";
    for (uint32_t i = 0; i < l0_args_.size(); i++)
    {
      auto l0_arg = l0_args_[i];
      ss << "  if ((output == nullptr) || (" << i << " >= " << l0_args_.size() << ")) {\n" << "  #ifdef DEBUG\n" << "      ATT_LOG(\"output is nullptr or overflow\");\n" << "  #endif\n" << "    return false;\n" << "  }\n" << "  tiling_data.set_" << l0_arg->Str() << "(output[" << std::to_string(i) << "]);\n";
    }
    ss << "  return true;\n" << "}\n";
    return ss.str();
  }
} // namespace att

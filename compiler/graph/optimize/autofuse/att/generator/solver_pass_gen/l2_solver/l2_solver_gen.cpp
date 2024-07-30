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
#include "l2_solver_gen.h"

namespace att {
const uint32_t SUCCESS = 0;
const uint32_t FAILED = 1;
bool L2TileSolverGen::IsRepeatArgs(const Expr &arg) {
  if (l2_use_->ContainVar(arg)) {
    return true;
  }
  return false;
}

bool L2TileSolverGen::IsClashPossible() {
  for (uint32_t i = 0; i < input_args_.size(); i++) {
    bool has_repeat_input_arg = true;
    for (auto l2_arg : l2_args_) {
      if (input_args_[i]->Eq(arg_max_value_map_[l2_arg])) {
        has_repeat_input_arg = false;
      }
    }
    if (has_repeat_input_arg) {
      if (IsRepeatArgs(input_args_[i])) {
        return true;
      }
    }
  }
  return false;
}

std::string L2TileSolverGen::GenSolverImpl() {
  std::stringstream ss;
  ss <<
      "class " << tiling_case_id_ << "L2TileSolver : public L2TileSolver {\n";
  ss << "  public:\n";
  ss << "    explicit " << tiling_case_id_ <<
                 "L2TileSolver(L2TileInput &input, TilingData &tilingData) : "
                 "L2TileSolver(input), tilingData_(tilingData) {};\n";
  ss << "    uint32_t GetL2Use() override;\n";
  ss << "    bool IsClash(const uint32_t idx) override;\n";
  for (auto const_var : const_vars_) {
    ss <<"    uint32_t " << const_var.first->Str() << "{" << const_var.second << "};\n";
  }
  ss << "TilingData tilingData_;\n";
  ss << "};\n";

  ss << "uint32_t " << tiling_case_id_ << "L2TileSolver::GetL2Use() {\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    ss << "  uint32_t " << l2_args_[i]->Str() << " = input_.l2_vars[" <<
                   std::to_string(i) << "].value;\n";
  }
  for (uint32_t i = 0; i < input_args_.size(); i++) {
    if (l2_use_->ContainVar(input_args_[i])) {
      ss << "  uint32_t " << input_args_[i]->Str() <<
                     " = tilingData_.get_" << input_args_[i]->Str() << "();\n";
    }
  }

  ss << "  uint32_t l2_size = " << l2_use_->Str() << ";\n";
  ss << "  return l2_size;\n";
  ss << "}\n";
  ss <<
      "bool " << tiling_case_id_ << "L2TileSolver::IsClash(const uint32_t idx) {\n";
  if (!IsClashPossible()) {
    ss << "  return false;\n";
  } else {
    ss << "  if (blockNumPerTile_[idx] % (usedCoreNum_ / 2) == 0) {\n";
    ss << "    return true;\n";
    ss << "  }\n";
    ss << "  auto blockNumTail = totalBlockNum_[idx] - (tileNum_[idx] "
                   "- 1) * blockNumPerTile_[idx];\n";
    ss << "  if (blockNumPerTile_[idx] % (usedCoreNum_ / 2) == 0) {\n";
    ss << "    return true;\n";
    ss << "  }\n";
    ss << "  return false;\n";
  }
  ss << "}\n";
  ss << GenSolverInvokeFunc();
  return ss.str();
}

Expr L2TileSolverGen::GetRelateL0Arg(const Expr &l2_arg) {
  if (arg_max_value_map_.find(l2_arg) == arg_max_value_map_.end()) {
    ATTLOGE(FAILED,"Ori arg map does not find l2 arg[%s]",l2_arg->Str().c_str());
    return nullptr;
  }
  Expr ori_l2_arg = arg_max_value_map_[l2_arg];
  for (auto l0_arg : l0_args_) {
    if (arg_max_value_map_.find(l0_arg) == arg_max_value_map_.end()) {
      ATTLOGE(FAILED,"Ori arg map does not find l0 arg[%s]",l0_arg->Str().c_str());
      return nullptr;
    }
    if (arg_max_value_map_[l0_arg]->Eq(ori_l2_arg)) {
      return l0_arg;
    }
  }
  return nullptr;
}

std::string L2TileSolverGen::GenSolverInvoke()
{
  return "GenL2Solver(tilingData);\n";
}

std::string L2TileSolverGen::GenSolverInvokeFunc() {
  std::stringstream ss;
  ss << "bool GenL2Solver(TilingData& tilingData)\n";
  ss << "{\n";
  ss << "  L2TileInput l2_input;\n";
  ss <<
      "  l2_input.l2_vars = new(std::nothrow) L2Var[" << std::to_string(l2_args_.size()) << "];\n";
  ss << "  l2_input.size = " << std::to_string(l2_args_.size()) << ";\n";
  ss << "  l2_input.core_num = tilingData.get_CORENUM();\n";
  ss << "  l2_input.l2_size = 128 * 1024 * 1024;\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    auto l2_arg = l2_args_[i];
    ss << "  L2Var " << l2_arg->Str() << ";\n";
    ss << "  " << l2_arg->Str() << ".max_value = tilingData.get_" <<
                     arg_max_value_map_[l2_arg]->Str() << "();\n";
    if (arg_align_map_.find(l2_arg) == arg_align_map_.end()) {
      ATTLOGE(FAILED,"Arg align map does not find l2 arg[%s]",l2_arg->Str().c_str());
      return SOLVER_GEN_ERROR;
    }
    ss << "  " << l2_arg->Str() <<
                     ".align = " << std::to_string(arg_align_map_[l2_arg]) <<
                     ";\n";
    if (GetRelateL0Arg(l2_arg) == nullptr) {
      ATTLOGE(FAILED,"Get relate l0 arg failed");
      return SOLVER_GEN_ERROR;
    }
    ss << "  " << l2_arg->Str() << ".base_val = tilingData.get_" <<
                     GetRelateL0Arg(l2_arg)->Str() << "();\n";
    ss <<
        "  l2_input.l2_vars[" << std::to_string(i) << "] = " << l2_arg->Str() << ";\n";
  }
  ss <<
      "  " << tiling_case_id_ << "L2TileSolver l2Solver(l2_input, tilingData);\n";
  ss << "  l2Solver.Run();\n";
  ss << "  uint32_t *output = l2Solver.GetL2Tile();\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    auto l2_arg = l2_args_[i];
    ss << "  tilingData.set_" << l2_arg->Str() << "(output[" <<
                     std::to_string(i) << "]);\n";
  }
  ss << "return true;\n";
  ss << "}\n";
  return ss.str();
}
} // namespace att

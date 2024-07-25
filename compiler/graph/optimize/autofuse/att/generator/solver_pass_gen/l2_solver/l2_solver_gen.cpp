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
<<<<<<< Updated upstream
bool L2TileSolverGen::IsRepeatArgs(const Expr &arg) {
=======
bool L2TileSolverGen::IsRepeatArgs(const Expr &arg) const {
>>>>>>> Stashed changes
  if (l2_use_->ContainVar(arg)) {
    return true;
  }
  return false;
}

<<<<<<< Updated upstream
bool L2TileSolverGen::IsClashPossible() {
=======
bool L2TileSolverGen::IsClashPossible() const {
>>>>>>> Stashed changes
  for (uint32_t i = 0; i < input_args_.size(); i++) {
    bool has_repeat_input_arg = true;
    for (auto l2_arg : l2_args_) {
      if (input_args_[i]->Str() == ori_arg_map_[l2_arg]) {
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
  ss << "    bool IsClash() override;\n";
  ss << "};\n";

  ss << "uint32_t " << tiling_case_id_ << "L2TileSolver::GetL2Use() {\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    ss << "  uint32_t " << l2_args_[i]->Str() << " = input_.l2Vars[" <<
                   std::to_string(i) << "].value;\n";
  }
  for (uint32_t i = 0; i < input_args_.size(); i++) {
    if (l2_use_->ContainVar(input_args_[i])) {
      ss << "  uint32_t " << input_args_[i]->Str() <<
                     " = tilingData_.get_" << input_args_[i]->Str() << "();\n";
    }
  }

  ss << "  uint32_t l2Size = " << l2_use_->Str() << ";\n";
  ss << "  return l2Use;\n";
  ss << "}\n";
  ss <<
      "bool " << tiling_case_id_ << "L2TileSolver::IsClash(uint32_t &idx) {\n";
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
  return ss.str();
}

Expr L2TileSolverGen::GetRelateL0Arg(const Expr &l2_arg) {
  if (ori_arg_map_.find(l2_arg) == ori_arg_map_.end()) {
    ATTLOGE(FAILED,"Ori arg map does not find l2 arg[%s]",l2_arg->Str().c_str());
    return nullptr;
  }
  std::string ori_l2_arg = ori_arg_map_[l2_arg];
  for (auto l0_arg : l0_args_) {
    if (ori_arg_map_.find(l0_arg) == ori_arg_map_.end()) {
      ATTLOGE(FAILED,"Ori arg map does not find l0 arg[%s]",l0_arg->Str().c_str());
      return nullptr;
    }
    if (ori_arg_map_[l0_arg] == ori_l2_arg) {
      return l0_arg;
    }
  }
  return nullptr;
}

std::string L2TileSolverGen::GenSolverInvoke() {
  std::stringstream ss;
  ss << "  L2TileInput input;\n";
  ss <<
      "  input.l2Vars = new(std::nothrow) L2Var[" << std::to_string(l2_args_.size()) << "];\n";
  ss << "  input.size = " << std::to_string(l2_args_.size()) << ";\n";
  ss << "  input.coreNum = tilingData.hardwareInfo.get_coreNum();\n";
  ss << "  input.l2Size = 128 * 1024 * 1024;\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    auto l2_arg = l2_args_[i];
    ss << "  L2Var " << l2_arg->Str() << ";\n";
    ss << "  " << l2_arg->Str() << ".maxValue = tilingData.get_" <<
                     ori_arg_map_[l2_arg] << "();\n";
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
    ss << "  " << l2_arg->Str() << ".baseVal = tilingData.get_" <<
                     GetRelateL0Arg(l2_arg)->Str() << "();\n";
    ss <<
        "  input.l2Vars[" << std::to_string(i) << "] = " << l2_arg->Str() << ";\n";
  }
  ss <<
      "  " << tiling_case_id_ << "L2TileSolver l2Solver(input, tilingData);\n";
  ss << "  l2Solver.Run();\n";
  ss << "  uint32_t *output = l2Solver.GetL2Tile();\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    auto l2_arg = l2_args_[i];
    ss << "  tilingData.set_" << l2_arg->Str() << "(output[" <<
                     std::to_string(i) << "]);\n";
  }
  return ss.str();
}
} // namespace att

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
bool L2TileSolverGen::IsRepeatArgs(Expr arg) {
  if (l2_use_->Contains(arg)) {
    return true;
  }
  return false;
}

bool L2TileSolverGen::IsClashPossible() {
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
  impl_codes_ +=
      "class " + tiling_case_id_ + "L2TileSolver : public L2TileSolver {\n";
  impl_codes_ += "  public:\n";
  impl_codes_ += "    explicit " + tiling_case_id_ +
                 "L2TileSolver(L2TileInput input, TilingData tilingData) : "
                 "L2TileSolver(input), tilingData_(tilingData) {};\n";
  impl_codes_ += "    uint32_t GetL2Use() override;\n";
  impl_codes_ += "    bool IsClash() override;\n";
  impl_codes_ += "};\n";

  impl_codes_ += "uint32_t " + tiling_case_id_ + "L2TileSolver::GetL2Use() {\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    impl_codes_ += "  uint32_t " + l2_args_[i]->Str() + " = input_.l2Vars[" +
                   std::to_string(i) + "].value;\n";
  }
  for (uint32_t i = 0; i < input_args_.size(); i++) {
    if (l2_use_->Contains(input_args_[i])) {
      impl_codes_ += "  uint32_t " + input_args_[i]->Str() +
                     " = tilingData_.get_" + input_args_[i]->Str() + "();\n";
    }
  }

  impl_codes_ += "  uint32_t l2Size = " + l2_use_->Str() + ";\n";
  impl_codes_ += "  return l2Use;\n";
  impl_codes_ += "}\n";
  impl_codes_ +=
      "bool " + tiling_case_id_ + "L2TileSolver::IsClash(uint32_t idx) {\n";
  if (!IsClashPossible()) {
    impl_codes_ += "  return false;\n";
  } else {
    impl_codes_ += "  if (blockNumPerTile_[idx] % (usedCoreNum_ / 2) == 0) {\n";
    impl_codes_ += "    return true;\n";
    impl_codes_ += "  }\n";
    impl_codes_ += "  auto blockNumTail = totalBlockNum_[idx] - (tileNum_[idx] "
                   "- 1) * blockNumPerTile_[idx];\n";
    impl_codes_ += "  if (blockNumPerTile_[idx] % (usedCoreNum_ / 2) == 0) {\n";
    impl_codes_ += "    return true;\n";
    impl_codes_ += "  }\n";
    impl_codes_ += "  return false;\n";
  }
  impl_codes_ += "}\n";
  return impl_codes_;
}

Expr L2TileSolverGen::GetRelateL0Arg(Expr l2_arg) {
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
  invoke_codes_ += "  L2TileInput input;\n";
  invoke_codes_ +=
      "  input.l2Vars = new L2Var[" + std::to_string(l2_args_.size()) + "];\n";
  invoke_codes_ += "  input.size = " + std::to_string(l2_args_.size()) + ";\n";
  invoke_codes_ += "  input.coreNum = tilingData.hardwareInfo.get_coreNum();\n";
  invoke_codes_ += "  input.l2Size = 128 * 1024 * 1024;\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    auto l2_arg = l2_args_[i];
    invoke_codes_ += "  L2Var " + l2_arg->Str() + ";\n";
    invoke_codes_ += "  " + l2_arg->Str() + ".maxValue = tilingData.get_" +
                     ori_arg_map_[l2_arg] + "();\n";
    if (arg_align_map_.find(l2_arg) == arg_align_map_.end()) {
      ATTLOGE(FAILED,"Arg align map does not find l2 arg[%s]",l2_arg->Str().c_str());
      return SOLVER_GEN_ERROR;
    }
    invoke_codes_ += "  " + l2_arg->Str() +
                     ".align = " + std::to_string(arg_align_map_[l2_arg]) +
                     ";\n";
    if (GetRelateL0Arg(l2_arg) == nullptr) {
      ATTLOGE(FAILED,"Get relate l0 arg failed");
      return SOLVER_GEN_ERROR;
    }
    invoke_codes_ += "  " + l2_arg->Str() + ".baseVal = tilingData.get_" +
                     GetRelateL0Arg(l2_arg)->Str() + "();\n";
    invoke_codes_ +=
        "  input.l2Vars[" + std::to_string(i) + "] = " + l2_arg->Str() + ";\n";
  }
  invoke_codes_ +=
      "  " + tiling_case_id_ + "L2TileSolver l2Solver(input, tilingData);\n";
  invoke_codes_ += "  l2Solver.Run();\n";
  invoke_codes_ += "  uint32_t *output = l2Solver.GetL2Tile();\n";
  for (uint32_t i = 0; i < l2_args_.size(); i++) {
    auto l2_arg = l2_args_[i];
    invoke_codes_ += "  tilingData.set_" + l2_arg->Str() + "(output[" +
                     std::to_string(i) + "]);\n";
  }
  return invoke_codes_;
}
} // namespace att

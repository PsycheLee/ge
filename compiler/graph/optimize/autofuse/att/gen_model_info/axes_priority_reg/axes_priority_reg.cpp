/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "axes_priority_reg.h"
#include <string>
#include <algorithm>
#include <numeric>
#include "common/checker.h"

namespace att {
static const std::string kMatMul = "MatMul";
static const std::string kFlashSoftmax = "FlashSoftmax";
static const std::string kCalcMeanSlice = "CalcMeanSlice";
static const std::string kCalcMean = "CalcMean";
static const std::string kReduction = "Reduction";
static const std::string kBroadcast = "Broadcast";
static const std::string kStoreReduce = "Store_Reduction";
static const std::string kCast = "Cast";
static const std::string kAbs = "Abs";
static const std::string kAdd = "Add";
static const std::string kSub = "Sub";
static const std::string kMul = "Mul";
static const std::string kDiv = "Div";
static const std::string kExp = "Exp";
static const std::string kMax = "Max";
static const std::string kSum = "Sum";
static const std::string kMuls = "Muls";
static const std::string kWhere = "Where";
static const std::string kNeg = "Neg";
static const std::string kRsqrt = "Rsqrt";
static const std::string kSelect = "Select";
static const std::string kDropout = "Dropout";
static const std::string kToType = "To_Type";
static const std::string kSigmoid = "Sigmoid";
static const std::string kConstant = "Constant";
static const std::string kCalcy = "CalcY";
static const std::string kCalcRstd = "CalcRstd";
static const std::string kCalcRstdSlice = "CalcRstdSlice";
static const std::string kVFWelfordPart1Update = "VFWelfordPart1Update";
static const std::string kVFWelfordPart1Finalize = "VFWelfordPart1Finalize";
static const std::string kVFCalcYWelford = "VFCalcYWelford";
static const std::string kLoad = "Load";
static const std::string kStore = "Store";

AxesPriorityReg &AxesPriorityReg::Instance() {
  static AxesPriorityReg axes_priority_reg;
  return axes_priority_reg;
}

void AxesPriorityReg::RegisterAxesPriority(const std::string &op_type, const AxesPriority &priority) {
  op_type_list_.emplace_back(op_type);
  op_priority_[op_type] = op_type_list_.size();
  priority_container_[op_type] = priority;
}

AxesPriority AxesPriorityReg::GetAxesPriority(const std::string &op_type) {
  auto it = priority_container_.find(op_type);
  if (it == priority_container_.end()) {
    AxesPriority priority;
    return priority;
  }
  return it->second;
}

uint32_t AxesPriorityReg::GetNodePriority(const std::string &op_type) {
  auto it = op_priority_.find(op_type);
  if (it == op_priority_.end()) {
    return -1;
  }
  return it->second;
}

const std::vector<std::string> &AxesPriorityReg::GetOpTypeList() {
  return op_type_list_;
}

const AxesPriority &GetMatmulAxesPriority() {
  static AxesPriority mm_axes_priority;
  mm_axes_priority.emplace_back(std::make_tuple(true, 0, 1));
  return mm_axes_priority;
}

const AxesPriority &GetDefaultPriority() {
  static AxesPriority axes_priority;
  return axes_priority;
}

REGISTER_AXES_PRIORITY(kMatMul, GetMatmulAxesPriority());
REGISTER_AXES_PRIORITY(kFlashSoftmax, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kCalcMeanSlice, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kCalcMean, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kReduction, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kBroadcast, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kStoreReduce, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kMax, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kSum, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kCast, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kAbs, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kAdd, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kSub, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kMul, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kDiv, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kExp, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kMuls, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kNeg, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kRsqrt, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kWhere, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kSelect, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kDropout, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kToType, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kSigmoid, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kConstant, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kCalcy, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kCalcRstd, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kCalcRstdSlice, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kVFWelfordPart1Update, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kVFWelfordPart1Finalize, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kVFCalcYWelford, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kLoad, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kStore, GetDefaultPriority());
} // namespace att

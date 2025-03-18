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
static const std::string matMul = "MatMul";
static const std::string flashsoftmax = "FlashSoftmax";
static const std::string calcmeanslice = "CalcMeanSlice";
static const std::string calcmean = "CalcMean";
static const std::string reduction = "Reduction";
static const std::string broadcast = "Broadcast";
static const std::string storereduce = "Store_Reduction";
static const std::string cast = "Cast";
static const std::string abs = "Abs";
static const std::string add = "Add";
static const std::string sub = "Sub";
static const std::string mul = "Mul";
static const std::string div = "Div";
static const std::string exp = "Exp";
static const std::string max = "Max";
static const std::string sum = "Sum";
static const std::string muls = "Muls";
static const std::string where = "Where";
static const std::string neg = "Neg";
static const std::string rsqrt = "Rsqrt";
static const std::string select = "Select";
static const std::string dropout = "Dropout";
static const std::string totype = "To_Type";
static const std::string sigmoid = "Sigmoid";
static const std::string constant = "Constant";
static const std::string calcy = "CalcY";
static const std::string calcrstd = "CalcRstd";
static const std::string calcrstdslice = "CalcRstdSlice";
static const std::string kVFWelfordPart1Update = "VFWelfordPart1Update";
static const std::string kVFWelfordPart1Finalize = "VFWelfordPart1Finalize";
static const std::string kVFCalcYWelford = "VFCalcYWelford";
static const std::string load = "Load";
static const std::string store = "Store";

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

REGISTER_AXES_PRIORITY(matMul, GetMatmulAxesPriority());
REGISTER_AXES_PRIORITY(flashsoftmax, GetDefaultPriority());
REGISTER_AXES_PRIORITY(calcmeanslice, GetDefaultPriority());
REGISTER_AXES_PRIORITY(calcmean, GetDefaultPriority());
REGISTER_AXES_PRIORITY(reduction, GetDefaultPriority());
REGISTER_AXES_PRIORITY(broadcast, GetDefaultPriority());
REGISTER_AXES_PRIORITY(storereduce, GetDefaultPriority());
REGISTER_AXES_PRIORITY(max, GetDefaultPriority());
REGISTER_AXES_PRIORITY(sum, GetDefaultPriority());
REGISTER_AXES_PRIORITY(cast, GetDefaultPriority());
REGISTER_AXES_PRIORITY(abs, GetDefaultPriority());
REGISTER_AXES_PRIORITY(add, GetDefaultPriority());
REGISTER_AXES_PRIORITY(sub, GetDefaultPriority());
REGISTER_AXES_PRIORITY(mul, GetDefaultPriority());
REGISTER_AXES_PRIORITY(div, GetDefaultPriority());
REGISTER_AXES_PRIORITY(exp, GetDefaultPriority());
REGISTER_AXES_PRIORITY(muls, GetDefaultPriority());
REGISTER_AXES_PRIORITY(neg, GetDefaultPriority());
REGISTER_AXES_PRIORITY(rsqrt, GetDefaultPriority());
REGISTER_AXES_PRIORITY(where, GetDefaultPriority());
REGISTER_AXES_PRIORITY(select, GetDefaultPriority());
REGISTER_AXES_PRIORITY(dropout, GetDefaultPriority());
REGISTER_AXES_PRIORITY(totype, GetDefaultPriority());
REGISTER_AXES_PRIORITY(sigmoid, GetDefaultPriority());
REGISTER_AXES_PRIORITY(constant, GetDefaultPriority());
REGISTER_AXES_PRIORITY(calcy, GetDefaultPriority());
REGISTER_AXES_PRIORITY(calcrstd, GetDefaultPriority());
REGISTER_AXES_PRIORITY(calcrstdslice, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kVFWelfordPart1Update, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kVFWelfordPart1Finalize, GetDefaultPriority());
REGISTER_AXES_PRIORITY(kVFCalcYWelford, GetDefaultPriority());
REGISTER_AXES_PRIORITY(load, GetDefaultPriority());
REGISTER_AXES_PRIORITY(store, GetDefaultPriority());
} // namespace att
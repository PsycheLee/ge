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

#ifndef AXES_PRIORITY_REGISTER_AXES_PRIORITY_REG_H_
#define AXES_PRIORITY_REGISTER_AXES_PRIORITY_REG_H_

#include <map>
#include <unordered_map>
#include <sstream>
#include "base/base_types.h"

namespace att {
inline const std::string kMatMul = "MatMul";
inline const std::string kFlashSoftmax = "FlashSoftmax";
inline const std::string kCalcMeanSlice = "CalcMeanSlice";
inline const std::string kCalcMean = "CalcMean";
inline const std::string kReduction = "Reduction";
inline const std::string kBroadcast = "Broadcast";
inline const std::string kStoreReduce = "Store_Reduction";
inline const std::string kCast = "Cast";
inline const std::string kAbs = "Abs";
inline const std::string kAdd = "Add";
inline const std::string kSub = "Sub";
inline const std::string kMul = "Mul";
inline const std::string kDiv = "Div";
inline const std::string kExp = "Exp";
inline const std::string kMax = "Max";
inline const std::string kSum = "Sum";
inline const std::string kMuls = "Muls";
inline const std::string kWhere = "Where";
inline const std::string kNeg = "Neg";
inline const std::string kRsqrt = "Rsqrt";
inline const std::string kSelect = "Select";
inline const std::string kDropout = "Dropout";
inline const std::string kToType = "To_Type";
inline const std::string kSigmoid = "Sigmoid";
inline const std::string kConstant = "Constant";
inline const std::string kCalcy = "CalcY";
inline const std::string kCalcRstd = "CalcRstd";
inline const std::string kCalcRstdSlice = "CalcRstdSlice";
inline const std::string kVFWelfordPart1Update = "VFWelfordPart1Update";
inline const std::string kVFWelfordPart1Finalize = "VFWelfordPart1Finalize";
inline const std::string kVFCalcYWelford = "VFCalcYWelford";
inline const std::string kLoad = "Load";
inline const std::string kStore = "Store";

using IsInput = bool;
using InputIdx = int32_t;
using AxisIdx = int32_t;
using AxesPriority = std::vector<std::tuple<IsInput, InputIdx, AxisIdx>>;

class AxesPriorityReg {
public:
  static AxesPriorityReg &Instance();
  void RegisterAxesPriority(const std::string &op_type, const AxesPriority &priority);
  AxesPriority GetAxesPriority(const std::string &op_type);
  uint32_t GetNodePriority(const std::string &op_type);
  const std::vector<std::string> &GetOpTypeList();

private:
  AxesPriorityReg() = default;
  ~AxesPriorityReg() = default;
  std::vector<std::string> op_type_list_;
  std::map<std::string, int32_t> op_priority_;
  std::unordered_map<std::string, AxesPriority> priority_container_;
};

class AxesPriorityRegister {
public:
  AxesPriorityRegister(const std::string &op_type, const AxesPriority &priority)
  {
    AxesPriorityReg::Instance().RegisterAxesPriority(op_type, priority);
  }
  
  ~AxesPriorityRegister() = default;
};

#define REGISTER_AXES_PRIORITY(op_type, axes_priority) \
  AxesPriorityRegister reg_##op_type(op_type, axes_priority)
} // namespace att
#endif // AXES_PRIORITY_REGISTER_AXES_PRIORITY_REG_H_

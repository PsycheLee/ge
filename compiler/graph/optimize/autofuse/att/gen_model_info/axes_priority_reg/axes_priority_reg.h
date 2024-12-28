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
#include "base_types.h"
#include "error_code.h"

namespace att {
using IsInput = bool;
using InputIdx = int32_t;
using AxisIdx = int32_t;
using AxesPriority = std::vector<std::tuple<IsInput, InputIdx, AxisIdx>>;

class AxesPriorityReg {
public:
  static AxesPriorityReg &Instance()
  {
    static AxesPriorityReg axes_priority_reg;
    return axes_priority_reg;
  }

  void RegisterAxesPriority(const std::string &op_type, const AxesPriority &priority)
  {
    op_type_list_.emplace_back(op_type);
    op_priority_[op_type] = op_type_list_.size();
    prioriy_container_[op_type] = priority;
  }

  AxesPriority GetAxesPriority(const std::string &op_type)
  {
    auto it = prioriy_container_.find(op_type);
    return it->second;
  }
  uint32_t GetNodePriority(const std::string &op_type) 
  {
    auto it = op_priority_.find(op_type);
    return it->second;
  }
  
  std::vector<std::string> GetOpTypeList() {
    return op_type_list_;
  }

private:
  AxesPriorityReg() = default;
  ~AxesPriorityReg() = default;
  std::vector<std::string> op_type_list_;
  std::map<std::string, int32_t> op_priority_;
  std::unordered_map<std::string, AxesPriority> prioriy_container_;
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
#endif // EXPR_GEN_ARG_LIST_MANAGER_H_

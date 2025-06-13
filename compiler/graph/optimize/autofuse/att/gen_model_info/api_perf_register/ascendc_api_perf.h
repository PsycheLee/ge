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

#ifndef API_PERF_REGISTER_ASCENDC_API_PERF_H_
#define API_PERF_REGISTER_ASCENDC_API_PERF_H_

#include <map>
#include <unordered_map>
#include <sstream>
#include "base/model_info.h"
#include "util/tenary_op.h"
#include "utils/api_perf_utils.h"

namespace att {
class EvalCosts {
public:
  static EvalCosts &Instance();

  void RegisterFunc(const std::string &op_type, const Perf &perf_func)
  {
    op_type_list_.emplace_back(op_type);
    func_container_[op_type] = perf_func;
  }

  Perf GetFunc(const std::string &op_type)
  {
    if (func_container_.find(op_type) == func_container_.end()) {
      return nullptr;
    }
    return func_container_[op_type];
  }

private:
  EvalCosts() = default;
  ~EvalCosts() = default;

private:
  std::vector<std::string> op_type_list_;
  std::unordered_map<std::string, Perf> func_container_;
};

class FuncRegister {
public:
  FuncRegister(const std::string &op_type, const Perf &func)
  {
    EvalCosts::Instance().RegisterFunc(op_type, func);
  }
  ~FuncRegister() = default;
};

Perf GetPerfFunc(const std::string &op_type);

#define REGISTER_EVAL_FUNC(op_type, func_name) \
  FuncRegister eval_##op_type(op_type, func_name)
} // namespace att
#endif // EXPR_GEN_ARG_LIST_MANAGER_H_

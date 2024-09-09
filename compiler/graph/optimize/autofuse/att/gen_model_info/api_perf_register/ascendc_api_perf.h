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
#include "base_expr.h"
#include "base_types.h"
#include "error_code.h"

namespace att {
struct TensorShapeInfo {
  inline std::string GetDimExpr() const
  {
    std::stringstream ss;
    for (size_t i = 0U; i < dims.size(); i++) {
      if (i == (dims.size() - 1U)) {
        ss << dims[i]->Str();
      } else {
        ss << dims[i]->Str() << ",";
      }
    }
    return ss.str();
  }
#ifndef FORMULAS_PERF
  inline std::string GetHashKey() const
  {
    std::stringstream ss;
    ss << "D" << data_type_size << "P" << static_cast<uint32_t>(loc) << "L" << dims.size();
    return ss.str();
  }
#endif
  uint32_t data_type_size;
  std::string data_type;
  HardwareDef loc;
  std::vector<Expr> dims;
};

typedef std::map<PipeType, Expr> (*perf)(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                         const std::vector<TensorShapeInfo> &output_shapes,
                                         const std::map<HardwareDef, Expr> &left_space);

class EvalCosts {
public:
  static EvalCosts &Instance()
  {
    static EvalCosts eval_costs;
    return eval_costs;
  }

  void RegisterFunc(const std::string &op_type, const perf &perf_func, const PipeType type)
  {
    op_type_list_.emplace_back(op_type);
    func_container_[op_type] = perf_func;
    pipeline_map_[op_type] = type;
  }

  perf GetFunc(const std::string &op_type)
  {
    if (func_container_.find(op_type) == func_container_.end()) {
      return nullptr;
    }
    return func_container_[op_type];
  }

  PipeType GetPipeType(const std::string &op_type)
  {
    if (pipeline_map_.find(op_type) == pipeline_map_.end()) {
      return PipeType::PIPE_NONE;
    }
    return pipeline_map_[op_type];
  }

private:
  EvalCosts() = default;
  ~EvalCosts() = default;

private:
  std::vector<std::string> op_type_list_;
  std::unordered_map<std::string, perf> func_container_;
  std::map<std::string, PipeType> pipeline_map_;
};

class FuncRegister {
public:
  FuncRegister(const std::string &op_type, const perf &func, const PipeType type)
  {
    EvalCosts::Instance().RegisterFunc(op_type, func, type);
  }
  ~FuncRegister() = default;
};

perf GetPerfFunc(const std::string &op_type);

#define REGISTER_EVAL_FUNC(op_type, func_name, pipe_type) \
  FuncRegister eval_##op_type(op_type, func_name, pipe_type)
} // namespace att
#endif // EXPR_GEN_ARG_LIST_MANAGER_H_

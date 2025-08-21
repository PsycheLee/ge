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

// 1.用于获取AscendC API的性能函数
// 2.默认ASCIR的性能函数也通过该接口获取
Perf GetPerfFunc(const std::string &op_type);

namespace ascendcperf {
ge::Status GetDatasize(const TensorShapeInfo &shape, Expr &dim_product);
ge::Status GetStoreCase(const NodeDetail &node_info, Expr &case1, Expr &case2, Expr &case3, int32_t &use_case);
ge::Status GetLoadCase(const NodeDetail &node_info, Expr &data_size, int32_t &use_case);
ge::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status AbsPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status AddsPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status AddPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status AndPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status BlockReduceMaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status BlockReduceMinPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status BrcbPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CastPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CopyUbtoUbPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CopyPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareEQPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareScalarEQPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareGEPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareScalarGEPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareGTPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareScalarGTPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareLEPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareScalarLEPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareLTPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareScalarLTPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareNEPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status CompareScalarNEPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status DivPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status DuplicatePerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status ErfPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status ExpPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status GatherPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status GatherMaskPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status MaxsPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status MaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status MinsPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status MinPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status MulsPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status MulPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status OrPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status PairReduceSumPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status ReciprocalPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status ReluPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status RsqrtPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status SelectPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status SigmoidPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status SignPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status SqrtPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status SubPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status TanhPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status WholeReduceSumPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status WholeReduceMaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
ge::Status WholeReduceMinPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
}
// AscendC和ASCIR均可以使用下面的宏注册
#define REGISTER_EVAL_FUNC(op_type, func_name) \
  FuncRegister eval_##op_type(op_type, func_name)
} // namespace att
#endif // API_PERF_REGISTER_ASCENDC_API_PERF_H_

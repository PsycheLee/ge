/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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

#include <string>
#include <numeric>
#include "common/checker.h"
#include "base/att_const_values.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "api_perf_register/api_perf_factory.h"
namespace att {
namespace {
// 暂时使用V1的性能公式，待V2性能公式完善后替换
ge::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  const auto load_perf_func = GetAscendCPerfFunc(kLoad);
  GE_ASSERT_NOTNULL(load_perf_func);
  return load_perf_func(node_info, perf);
}

ge::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  const auto store_perf_func = GetAscendCPerfFunc(kStore);
  GE_ASSERT_NOTNULL(store_perf_func);
  return store_perf_func(node_info, perf);
}
REGISTER_ASCENDC_EVAL_FUNC_TAG(kLoad, V2, LoadPerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kStore, V2, StorePerf);
}
}
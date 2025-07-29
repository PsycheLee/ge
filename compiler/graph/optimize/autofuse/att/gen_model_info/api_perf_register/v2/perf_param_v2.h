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

#ifndef ATT_UTIL_PARAMS_V2_H_
#define ATT_UTIL_PARAMS_V2_H_

#include <string>
// TTODO V2暂时引用V1的参数依赖
#include "api_perf_register/v1/perf_param_v1.h"

namespace att {
// TTODO 暂时使用V1的参数，待后续完成性能测试后，刷新为V2的参
[[maybe_unused]] const std::string kParamV2Info(att::kParamV1Info);
}  // namespace att
#endif  // ATT_UTIL_PARAMS_V2_H_
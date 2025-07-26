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

#include "ascendc_regbase_perf.h"
#include "api_perf_register/reg_perf_manager.h"
#include "perf_param_v2.h"

namespace att {
// TTODO 用于实现regbase的性能模型
std::vector<MicroApiPerf> GetAscendCRegBasePerf([[maybe_unused]] std::vector<att::NodeInfo> &node_infos) {
  return {};
}
REG_VF_CALL_FUNC(GetAscendCRegBasePerf);
}

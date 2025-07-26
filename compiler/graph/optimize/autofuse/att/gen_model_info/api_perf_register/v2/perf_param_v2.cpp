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

#include "perf_param_v2.h"
// TTODO V2暂时引用V1的参数依赖
#include "api_perf_register/v1/perf_param_v1.h"
#include "api_perf_register/reg_perf_manager.h"

namespace att {
// TTODO 暂时使用V1的参数，待后续完成性能测试后，刷新为V2的参数
[[maybe_unused]] const std::string kParamV2Info = att::kParamV1Info;

const std::map<MicroApiType, std::vector<MicroApiPerf>> kMicroApiPerfTable = {
    {att::MicroApiType::MICRO_API_ADD,
     {MicroApiPerf{{ge::DataType::DT_UINT8, ge::DataType::DT_INT8, ge::DataType::DT_UINT16, ge::DataType::DT_INT16,
                    ge::DataType::DT_UINT32, ge::DataType::DT_INT32},
                   4,
                   2}}},
    {att::MicroApiType::MICRO_API_ADD,
     {MicroApiPerf{{ge::DataType::DT_FLOAT, ge::DataType::DT_FLOAT16, ge::DataType::DT_BF16}, 4, 1}}},
    {att::MicroApiType::MICRO_API_SUB,
     {MicroApiPerf{{ge::DataType::DT_UINT8, ge::DataType::DT_INT8, ge::DataType::DT_UINT16, ge::DataType::DT_INT16,
                    ge::DataType::DT_UINT32, ge::DataType::DT_INT32},
                   4,
                   2}}},
    {att::MicroApiType::MICRO_API_SUB,
     {MicroApiPerf{{ge::DataType::DT_FLOAT, ge::DataType::DT_FLOAT16, ge::DataType::DT_BF16}, 4, 1}}},
    // 待详细补充
};
REG_MICRO_API_PERF(att::kMicroApiPerfTable);
}  // namespace att
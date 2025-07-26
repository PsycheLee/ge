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

#ifndef ATT_API_PERF_REGISTER_ASCIR_API_PERF_V2_H_
#define ATT_API_PERF_REGISTER_ASCIR_API_PERF_V2_H_

#include "api_perf_register/v1/ascir_api_perf_v1.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "base/att_const_values.h"
namespace att {
#define REG_ASC_IR_ATT_V2_CLASS_DEFINE(ir_name)       \
  class ir_name##IrAttV2 : public AscIrAttDefaultV1 { \
   public:                                            \
    ir_name##IrAttV2() = default;                     \
    ~ir_name##IrAttV2() = default;                    \
    void *GetApiPerf();                               \
  }
}
#endif // ATT_API_PERF_REGISTER_ASCIR_API_PERF_V2_H_
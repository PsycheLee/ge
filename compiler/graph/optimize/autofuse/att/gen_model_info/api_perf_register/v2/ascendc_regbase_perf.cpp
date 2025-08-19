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
namespace att {
// 若rebase版本的性能模型与非regbase版本的需要区分，则在当前文件注册
#define REG_ASC_IR_ATT_GET_MICRO_API_PERF(ir_name, function)     \
  void *JOIN(ir_name, AscIrAttImplV2)::GetMicroApiPerf() const { \
    return ge::ValueToPtr(ge::PtrToValue(&func));                \
  }
}  // namespace att

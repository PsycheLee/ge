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
#include "ascir_api_perf_v2.h"
#include "perf_param_v2.h"
#include "api_perf_register/ascendc_api_perf.h"
namespace att {
void *AscIrAttDefaultImplV2::GetMicroApiPerf() const {
  return nullptr;
}

void *AscIrAttDefaultImplV2::GetAscendCApiPerfTable() const {
  static PerfParamTableV2 perf_param_table_v2;
  return ge::ValueToPtr(ge::PtrToValue(&perf_param_table_v2));
}
// 暂时使用V1的性能公式，待后续完成性能测试后，刷新为V2的性能公式
#define REG_ASC_IR_ATT_GET_API_PERF_V2(ir_name)                                         \
  void *JOIN(ir_name, AscIrAttImplV2)::GetApiPerf() const {                               \
    static auto func = [](const std::string &op_type) {                                 \
      return GetPerfFunc(op_type);                                                      \
    };                                                                                  \
    return ge::ValueToPtr(ge::PtrToValue(&func));                                    \
  }
REG_ASC_IR_ATT_GET_API_PERF_V2(Add)
REG_ASC_IR_ATT_GET_API_PERF_V2(Gather)
REG_ASC_IR_ATT_GET_API_PERF_V2(Abs)
REG_ASC_IR_ATT_GET_API_PERF_V2(Broadcast)
REG_ASC_IR_ATT_GET_API_PERF_V2(Cast)
REG_ASC_IR_ATT_GET_API_PERF_V2(Div)
REG_ASC_IR_ATT_GET_API_PERF_V2(Erf)
REG_ASC_IR_ATT_GET_API_PERF_V2(Exp)
REG_ASC_IR_ATT_GET_API_PERF_V2(LogicalAnd)
REG_ASC_IR_ATT_GET_API_PERF_V2(LogicalOr)
REG_ASC_IR_ATT_GET_API_PERF_V2(LogicalNot)
REG_ASC_IR_ATT_GET_API_PERF_V2(Maximum)
REG_ASC_IR_ATT_GET_API_PERF_V2(Minimum)
REG_ASC_IR_ATT_GET_API_PERF_V2(Min)
REG_ASC_IR_ATT_GET_API_PERF_V2(Mul)
REG_ASC_IR_ATT_GET_API_PERF_V2(Neg)
REG_ASC_IR_ATT_GET_API_PERF_V2(Reciprocal)
REG_ASC_IR_ATT_GET_API_PERF_V2(Relu)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceAll)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceAny)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceMax)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceMean)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceMin)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceSum)
REG_ASC_IR_ATT_GET_API_PERF_V2(ReduceProd)
REG_ASC_IR_ATT_GET_API_PERF_V2(RemovePad)
REG_ASC_IR_ATT_GET_API_PERF_V2(Rsqrt)
REG_ASC_IR_ATT_GET_API_PERF_V2(Sign)
REG_ASC_IR_ATT_GET_API_PERF_V2(Sqrt)
REG_ASC_IR_ATT_GET_API_PERF_V2(Sub)
REG_ASC_IR_ATT_GET_API_PERF_V2(Sum)
REG_ASC_IR_ATT_GET_API_PERF_V2(Tanh)
REG_ASC_IR_ATT_GET_API_PERF_V2(Where)
REG_ASC_IR_ATT_GET_API_PERF_V2(Ge);
REG_ASC_IR_ATT_GET_API_PERF_V2(Eq);
REG_ASC_IR_ATT_GET_API_PERF_V2(Ne);
REG_ASC_IR_ATT_GET_API_PERF_V2(Gt);
REG_ASC_IR_ATT_GET_API_PERF_V2(Le);
REG_ASC_IR_ATT_GET_API_PERF_V2(Lt);
REG_ASC_IR_ATT_GET_API_PERF_V2(Ub2ub)
}
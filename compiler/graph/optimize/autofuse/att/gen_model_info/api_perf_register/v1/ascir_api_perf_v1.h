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

#ifndef ATT_API_PERF_REGISTER_ASCIR_API_PERF_V1_H_
#define ATT_API_PERF_REGISTER_ASCIR_API_PERF_V1_H_

#include "api_perf_register/ascendc_api_perf.h"
#include "base/att_const_values.h"
namespace att {
// TTODO 这里定义各个ASCIR对应的AscIrAtt类
class AscIrAttDefaultV1 {
 public:
  AscIrAttDefaultV1() = default;
  ~AscIrAttDefaultV1() = default;
  void *GetApiPerf();
  void *GetMicroApiPerf();
  void *GetAscendCApiPerfTable();
};
#define REG_ASC_IR_ATT_V1_CLASS_DEFINE(ir_name)       \
  class ir_name##IrAttV1 : public AscIrAttDefaultV1 { \
   public:                                            \
    ir_name##IrAttV1() = default;                     \
    ~ir_name##IrAttV1() = default;                    \
    void *GetApiPerf();                               \
  }
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Add);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Gather);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Abs);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Broadcast);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Cast);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Div);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Erf);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Exp);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(LogicalAnd);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(LogicalOr);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(LogicalNot);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Maximum);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Minimum);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Min);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Mul);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Neg);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Reciprocal);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Relu);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceAll);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceAny);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceMax);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceMean);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceMin);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceSum);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(ReduceProd);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(RemovePad);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Rsqrt);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Select);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Sign);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Sqrt);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Sub);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Sum);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Tanh);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Where);
REG_ASC_IR_ATT_V1_CLASS_DEFINE(Ub2ub);
}
#endif // ATT_API_PERF_REGISTER_ASCIR_API_PERF_V1_H_
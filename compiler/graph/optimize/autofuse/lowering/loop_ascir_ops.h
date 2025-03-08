/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_ASCIR_OPS_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_ASCIR_OPS_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

// todo: 删除这个文件，使用asc ir ops标准定义

namespace ge {
namespace ascir {
#define END(x)                                                                                                     \
  N();                                                                                                             \
  }                                                                                                                \
                                                                                                                   \
 public:                                                                                                           \
  static constexpr const char *Type = #x;                                                                          \
  static graphStatus InferDataType(const std::vector<ge::DataType> &inputs, std::vector<ge::DataType> &outputs) {  \
    if (!outputs.empty()) {                                                                                        \
      return GRAPH_SUCCESS;                                                                                        \
    }                                                                                                              \
    if (inputs.empty()) {                                                                                          \
      return GRAPH_FAILED;                                                                                         \
    }                                                                                                              \
    outputs.emplace_back(inputs[0]);                                                                               \
    return GRAPH_SUCCESS;                                                                                          \
  }                                                                                                                \
                                                                                                                   \
 private:                                                                                                          \
  static_assert(                                                                                                   \
      std::is_same<x, _THIS_TYPE>::value,                                                                          \
      "The class name entered into the OP_END_FACTORY_REG needs to be the same as the operator name you define."); \
  }                                                                                                                \
  ;                                                                                                                \
  }

#define OUT(X) OUTPUT(X, TensorType::ALL())
#define IN(X) INPUT(X, TensorType::ALL())
#define DYN_IN(X) DYNAMIC_INPUT(X, TensorType::ALL())
#define REG_ASC_OP_2(T) REG_OP(T).IN(x1).IN(x2).OUT(y).END(T)
#define REG_ASC_OP_1(T) REG_OP(T).IN(x).OUT(y).END(T)

REG_OP(Data).REQUIRED_ATTR(index, Int).OUT(y).END(Data);
REG_OP(Output).REQUIRED_ATTR(index, Int).IN(x).END(Output);
REG_OP(Workspace).IN(x).OUT(y).END(Workspace);

REG_OP(Load).IN(x).OUT(y).END(Load);
REG_OP(Store).IN(x).OUT(y).END(Store);

REG_OP(Cast).IN(x).OUT(y).END(Cast);
REG_OP(Scalar).REQUIRED_ATTR(value, String).OUT(y).END(Scalar);

// pointwise ir ops
REG_ASC_OP_1(Abs);
REG_ASC_OP_1(Erf);
REG_ASC_OP_1(Exp);
REG_ASC_OP_1(IsNan);
REG_ASC_OP_1(Log);
REG_ASC_OP_1(LogicalNot);
REG_ASC_OP_1(Neg);
REG_ASC_OP_1(Reciprocal);
REG_ASC_OP_1(Relu);
REG_ASC_OP_1(Rsqrt);
REG_ASC_OP_1(Sigmoid);
REG_ASC_OP_1(Sign);
REG_ASC_OP_1(Sqrt);
REG_ASC_OP_1(Tanh);

REG_ASC_OP_2(Add);
REG_ASC_OP_2(Div);
REG_ASC_OP_2(Eq);
REG_ASC_OP_2(Ge);
REG_ASC_OP_2(Gt);
REG_ASC_OP_2(Le);
REG_ASC_OP_2(LogicalAnd);
REG_ASC_OP_2(LogicalOr);
REG_ASC_OP_2(Maximum);
REG_ASC_OP_2(Minimum);
REG_ASC_OP_2(Mul);
REG_ASC_OP_2(Ne);
REG_ASC_OP_2(Sub);
REG_ASC_OP_2(TrueDiv);

REG_OP(Where).IN(x1).IN(x2).IN(x3).OUT(y).END(Where);

// reduction ir ops
REG_ASC_OP_1(Sum);
REG_ASC_OP_1(Max);
REG_ASC_OP_1(Min);
REG_ASC_OP_1(Mean);

// loop ir ops
REG_OP(Concat).DYN_IN(x).OUT(y).END(Concat);
}  // namespace ascir
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_ASCIR_OPS_H_
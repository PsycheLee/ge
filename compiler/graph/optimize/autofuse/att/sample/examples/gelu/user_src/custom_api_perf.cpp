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
#include <iostream>
#include <numeric>
#include "custom_ascend_graph.h"
#include "ascendc_api_perf.h"
namespace att {
constexpr char kVfCall1[] = "VfCall1";
constexpr char kVfCall2[] = "VfCall2";
std::map<PipeType, Expr> VfCall1Compute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  (void)output_shapes;
  (void)left_space;
  std::map<PipeType, Expr> perf;
  Expr t = CreateExpr(4232.45f);
  Expr a = CreateExpr(0.0f);
  Expr b = CreateExpr(0.0f);
  Expr c = CreateExpr(146.72f);
  Expr h = CreateExpr(1.04f);
  auto dims = input_shapes[0].dims;
  Expr dim_product =
      std::accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr &a, Expr &b) { return ge::sym::Mul(a, b); });
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[EvalCosts::Instance().GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> VfCall2Compute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  (void)output_shapes;
  (void)left_space;
  std::map<PipeType, Expr> perf;
  Expr t = CreateExpr(4232.45f);
  Expr h = CreateExpr(1.04f);
  auto dims = input_shapes[0].dims;
  Expr dim_product = std::accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr &a, Expr &b) { return ge::sym::Mul(a, b);});
  auto cycles = ge::sym::Mul(dim_product, t);
  perf[EvalCosts::Instance().GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

REGISTER_EVAL_FUNC(kVfCall1, VfCall1Compute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVfCall2, VfCall2Compute, PipeType::AICORE_VEC);
}

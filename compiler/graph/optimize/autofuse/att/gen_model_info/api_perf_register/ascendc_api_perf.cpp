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

#include "ascendc_api_perf.h"
#include <string>
#include <algorithm>
#include <numeric>
#include "log.h"

namespace att {
static std::string kMoveGmToL1 = "T_LoadTscm";
static std::string kMoveL2ToL1 = "CopyL2ToL1";
static std::string kMoveL1ToL0a = "T_LoadA";
static std::string kMoveL1ToL0b = "T_LoadB";
static std::string kMoveL0cToL2 = "CopyL0CToL2";
static std::string kMoveL0cToGm = "T_FixPipeTrans";
static std::string kComputeVector = "VectorCompute";
static std::string kComputeCube = "T_Mmad";
static std::string kMoveGmToUb = "Load";
static std::string kMoveUbToGm = "Store";
static std::string kAbs = "Abs";
static std::string kSub = "Sub";
static std::string kDiv = "Div";
static std::string kExp = "Exp";
static std::string kMax = "Max";
static std::string kSum = "Sum";
static std::string kCast = "Cast";
static std::string kBroadcast = "Broadcast";
static std::string kMul = "Mul";
static std::string kAdd = "Add";
static std::string kWhere = "Where";
static std::string kNeg = "Neg";
static std::string kRsqrt = "Rsqrt";
static std::string kConstant = "Constant";
static std::string kReduction = "Reduction";
static std::string kStoreReduce = "Store_Reduction";
static std::string kToType = "To_Type";
static std::string kSigmoid = "Sigmoid";
static std::string kMuls = "Muls";
static std::string kFlashSoftmax = "FlashSoftmax";
static std::string kDropOut = "Dropout";
static std::string kMatMul = "MatMul";
static std::string kSelect = "Select";
static std::string kCalcMean = "CalcMean";
static std::string kCalcRstd = "CalcRstd";
static std::string kCalcY = "CalcY";
static std::string kCalcMeanSlice = "CalcMeanSlice";
static std::string kCalcRstdSlice = "CalcRstdSlice";
static std::string kVFWelfordPart1Update = "VFWelfordPart1Update";
static std::string kVFWelfordPart1Finalize = "VFWelfordPart1Finalize";
static std::string kVFCalcYWelford = "VFCalcYWelford";
const std::map<std::string, Expr> kBandwidthMap = {
  {kMoveGmToL1, IntImm(32U)},
  {kMoveL2ToL1, IntImm(110U)},
  {kMoveL1ToL0a, IntImm(512U)},
  {kMoveL1ToL0b, IntImm(256U)},
  {kMoveL0cToL2, IntImm(86U)},
  {kMoveL0cToGm, IntImm(32U)},
  {kMoveGmToUb, IntImm(32U)},
  {kMoveUbToGm, IntImm(32U)}
};

const auto kNd2NzStartCost = IntImm(210U);
const auto kMte1StartCost = IntImm(26U);
const auto kHeadCost = IntImm(4U);
const auto kInitA = IntImm(1U);
const auto kInitB = IntImm(1U);

#ifndef FORMULAS_PERF
std::string GetPerfFuncKey(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                           const std::vector<TensorShapeInfo> &output_shapes) {
  std::stringstream ss;
  ss << op_type << "_";
  for (const auto &input : input_shapes) {
    ss << "I" << input.GetHashKey();
  }
  for (const auto &output : output_shapes) {
    ss << "O" << output.GetHashKey();
  }
  ss << "(";
  for (size_t i = 0U; i < input_shapes.size(); ++i) {
    if (i == (input_shapes.size() - 1U)) {
      ss << input_shapes[i].GetDimExpr();
    } else {
      ss << input_shapes[i].GetDimExpr() << ",";
    }
  }
  ss << ",";
  for (size_t i = 0U; i < output_shapes.size(); ++i) {
    if (i == (output_shapes.size() - 1U)) {
      ss << output_shapes[i].GetDimExpr();
    } else {
      ss << output_shapes[i].GetDimExpr() << ",";
    }
  }
  ss << ")";
  return ss.str();
}
#endif

perf GetPerfFunc(const std::string &op_type) {
  return EvalCosts::Instance().GetFunc(op_type);
}

PipeType GetPipeType(const std::string &op_type) {
  return EvalCosts::Instance().GetPipeType(op_type);
}

std::map<PipeType, Expr> Copy(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                              const std::vector<TensorShapeInfo> &output_shapes,
                              const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U || output_shapes.size() == 0U) {
    return perf;
  }
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  auto input_dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr inputDimProduct = accumulate(input_dims.begin(), input_dims.end(), IntImm(1),
                                    [](Expr a, Expr b) { return Mul(a, b); });
  if (op_type == kMoveL0cToGm) {
    dim_product = inputDimProduct;
  }
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, IntImm(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens->Eq(IntImm(0))) {
    dens = IntImm(1);
  }
  auto weight = Div(IntImm(256), dens);
  perf[GetPipeType(op_type)] = Mul(cycles, weight);
  return perf;
}

std::map<PipeType, Expr> CopyGMtoL1(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U || output_shapes.size() == 0U) {
    return perf;
  }
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, IntImm(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  cycles = Add(cycles, kNd2NzStartCost);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens->Eq(IntImm(0))) {
    dens = IntImm(1);
  }
  auto weight = Div(IntImm(256), dens);
  perf[GetPipeType(op_type)] = Mul(cycles, weight);
  return perf;
}

std::map<PipeType, Expr> CopyFromL1(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U || output_shapes.size() == 0U) {
    return perf;
  }
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, IntImm(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  cycles = Add(cycles, kMte1StartCost);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens->Eq(IntImm(0))) {
    dens = IntImm(1);
  }
  auto weight = Div(IntImm(256), dens);
  perf[GetPipeType(op_type)] = Mul(cycles, weight);
  return perf;
}

std::map<PipeType, Expr> CubeCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                     const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() < 2U || output_shapes.size() == 0U) {
    return perf;
  }
  auto a_shape = input_shapes[0].dims;
  auto b_shape = input_shapes[1].dims;
  auto output_dims = output_shapes[0].dims;
  auto cycles = IntImm(1);
  if (a_shape.size() >= 2U) {
    for (uint32_t i = 0U; i < a_shape.size(); i++) {
      auto length = input_shapes[0].dims[i];
      cycles = Mul(cycles, Div(Add(length, IntImm(15)), IntImm(16)));
    }
    for (uint32_t i = 1U; i < b_shape.size(); i++) {
      auto length = input_shapes[1].dims[i];
      cycles = Mul(cycles, Div(Add(length, IntImm(15)), IntImm(16)));
    }
  }
  perf[GetPipeType(op_type)] = cycles;
  return perf;
}

std::map<PipeType, Expr> VectorCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U || output_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims.size() >= output_shapes[0].dims.size() ?
              input_shapes[0].dims : output_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size > output_shapes[0].data_type_size ?
                        input_shapes[0].data_type_size : output_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, IntImm(data_type_size));
  auto cycles = Div(data_size, IntImm(128));
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens->Eq(IntImm(0))) {
    dens = IntImm(1);
  }
  auto weight = Div(IntImm(256), dens);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, kHeadCost);
  return perf;
}

std::map<PipeType, Expr> Sigmoid(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  perf = VectorCompute(op_type, input_shapes, output_shapes, left_space);
  perf[GetPipeType(op_type)] = Mul(perf[GetPipeType(op_type)], IntImm(3));
  return perf;
}

std::map<PipeType, Expr> MatmulCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
#ifdef FORMULAS_PERF
  (void)left_space;
  if (input_shapes.size() < 2U || output_shapes.size() == 0U) {
    return perf;
  }
  auto a_shape = input_shapes[0].dims;
  auto b_shape = input_shapes[1].dims;
  auto c_shape = output_shapes[0].dims;
  (void) op_type;
  auto input_size = a_shape.size();
  auto output_size = c_shape.size();
  if (input_size < 2U || output_size < 2U) {
      ATTLOGW("MatMul input/output shape is not valid.");
      return perf;
  }
  auto m = c_shape[output_size - 2U];
  auto k = a_shape[input_size - 1U];
  auto n = c_shape[output_size - 1U];
  m = Div(m, IntImm(16));
  k = Div(k, IntImm(16));
  n = Div(n, IntImm(16));
  auto bw_gm = DoubleImm(4.7087f);
  auto bw_l2 = DoubleImm(62.2890f);
  auto alpha_a = DoubleImm(0.9504f);
  auto beta_a = DoubleImm(20.0944f);
  auto gamma_a = DoubleImm(1.2069f);
  auto alpha_b = DoubleImm(0.8999f);
  auto beta_b = DoubleImm(0.3985f);
  auto gamma_b = DoubleImm(0.9217f);
  auto eps_a = DoubleImm(0.0000000014f);
  auto eps_b = DoubleImm(0.0000000026f);
  auto factor_a = Add(Mul(k, gamma_a), eps_a);
  auto factor_b = Add(Mul(n, gamma_b), eps_b);
  auto repeat_a = Add(Mul(n, alpha_a), beta_a);
  auto repeatB = Add(Mul(m, alpha_b), beta_b);
  auto load_a_gm = Div(Mul(m, k), bw_gm);
  auto load_a_l2 = Mul(Div(Mul(m, k), bw_l2), repeat_a);
  auto load_b_gm = Div(Mul(k, n), bw_gm);
  auto load_b_l2 = Mul(Div(Mul(k, n), bw_l2), repeatB);
  auto mte2_cycle = Add(Mul(Add(load_a_gm, load_a_l2), factor_a), Mul(Add(load_b_gm, load_b_l2), factor_b));
  auto factor1 = DoubleImm(0.005784f);
  auto factor2 = DoubleImm(0.003456f);
  auto factor3 = DoubleImm(0.009211f);
  auto ratio_m = Mul(m, factor1);
  auto ratio_n = Mul(n, factor2);
  auto ratio_k = Mul(k, factor3);
  auto factor4 = DoubleImm(37316800400.0f);
  auto factor5 = DoubleImm(172892216000.0f);
  auto factor6 = DoubleImm(87941155700.0f);
  auto ratio_a = Div(Mul(m, k), factor4);
  auto ratio_b = Div(Mul(n, k), factor6);
  auto ratio_c = Div(Mul(m, n), factor5);
  auto ratio = Add(Add(ratio_a, ratio_b), ratio_c);
  ratio = Add(ratio, Add(Add(ratio_m, ratio_n), ratio_k));
  mte2_cycle = Div(mte2_cycle, ratio);
  perf[PipeType::AIC_MTE2] = mte2_cycle;
#else
  auto func_key = GetPerfFuncKey(op_type, input_shapes, output_shapes);
  auto func_key_expr = Var(func_key);
  perf[PipeType::AIC_MTE2] = func_key_expr;
#endif
  return perf;
}

std::map<PipeType, Expr> AddCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(62.17f);
  Expr a = DoubleImm(0.0f);
  Expr b = DoubleImm(0.0f);
  Expr c = DoubleImm(0.81f);
  Expr h = DoubleImm(34.94f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> MulsCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                     const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(2425.89f);
  Expr a = DoubleImm(0.02f);
  Expr b = DoubleImm(-64.0f);
  Expr c = DoubleImm(13.13f);
  Expr h = DoubleImm(54.00f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> MulCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(483.11f);
  Expr a = DoubleImm(0.0f);
  Expr b = DoubleImm(0.0f);
  Expr c = DoubleImm(6.29f);
  Expr h = DoubleImm(37.93f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> DropoutCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(50.05f);
  Expr a = DoubleImm(0.0f);
  Expr b = DoubleImm(0.0f);
  Expr c = DoubleImm(0.99f);
  Expr h = DoubleImm(74.52f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> SelectCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(4.75f);
  Expr a = DoubleImm(1.05f);
  Expr b = DoubleImm(-47.27f);
  Expr c = DoubleImm(0.06f);
  Expr h = DoubleImm(101.88f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> DivCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(0.80f);
  Expr a = DoubleImm(4.10f);
  Expr b = DoubleImm(174.38f);
  Expr c = DoubleImm(0.02f);
  Expr h = DoubleImm(55.06f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> CastCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                     const std::map<HardwareDef, Expr> &left_space) {
  Expr constant = IntImm(18);
  std::map<PipeType, Expr> perf;
  perf[GetPipeType(op_type)] = constant;
  return perf;
}

std::map<PipeType, Expr> SoftmaxFlashV2(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t = DoubleImm(0.89f);
  Expr a = DoubleImm(6.14f);
  Expr b = DoubleImm(-5.60f);
  Expr c = DoubleImm(0.06f);
  Expr h = DoubleImm(44.39f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> LoadApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  Expr t;
  Expr a;
  Expr b;
  Expr c;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].loc == HardwareDef::GM) {
    if (output_shapes[0].data_type == "float16") {
      t = DoubleImm(51.17f);
      a = DoubleImm(1.12f);
      b = DoubleImm(41.40f);
      c = DoubleImm(0.89f);
      h = DoubleImm(11.50f);
    } else if (output_shapes[0].data_type == "float32") {
      t = DoubleImm(30421.24f);
      a = DoubleImm(5.01f);
      b = DoubleImm(27240.69f);
      c = DoubleImm(1051.66f);
      h = DoubleImm(13.12f);
    } else if (output_shapes[0].data_type == "uint8") {
      t = DoubleImm(43072.54f);
      a = DoubleImm(0.01f);
      b = DoubleImm(-64.00f);
      c = DoubleImm(377.21f);
      h = DoubleImm(7.79f);
    }
  } else if (input_shapes[0].loc == HardwareDef::L2) {
    if (output_shapes[0].data_type == "float16") {
      t = DoubleImm(862.13f);
      a = DoubleImm(0.00f);
      b = DoubleImm(0.00f);
      c = DoubleImm(6.30f);
      h = DoubleImm(7.97f);
    } else if (output_shapes[0].data_type == "float32") {
      t = DoubleImm(19.91f);
      a = DoubleImm(1.35f);
      b = DoubleImm(1377.44f);
      c = DoubleImm(0.29f);
      h = DoubleImm(4.85f);
    } else if (output_shapes[0].data_type == "uint8") {
      t = DoubleImm(290.75f);
      a = DoubleImm(2.16f);
      b = DoubleImm(478.44f);
      c = DoubleImm(1.04f);
      h = DoubleImm(9.90f);
    }
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> StoreApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  Expr t;
  Expr a;
  Expr b;
  Expr c;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type == "float16") {
    t = DoubleImm(9453.09f);
    a = DoubleImm(0.00f);
    b = DoubleImm(0.00f);
    c = DoubleImm(164.63f);
    h = DoubleImm(0.22f);
  } else {
    t = DoubleImm(4232.45f);
    a = DoubleImm(0.0f);
    b = DoubleImm(0.0f);
    c = DoubleImm(146.72f);
    h = DoubleImm(1.04f);
  }
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntImm(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

EvalCosts &EvalCosts::Instance() {
  static EvalCosts eval_costs;
  return eval_costs;
}

REGISTER_EVAL_FUNC(kMoveGmToL1, CopyGMtoL1, PipeType::AICORE_MTE2);
REGISTER_EVAL_FUNC(kMoveL2ToL1, Copy, PipeType::AICORE_MTE2);
REGISTER_EVAL_FUNC(kMoveL1ToL0a, CopyFromL1, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kMoveL1ToL0b, CopyFromL1, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kMoveL0cToL2, Copy, PipeType::AIC_FIXPIPE);
REGISTER_EVAL_FUNC(kMoveL0cToGm, Copy, PipeType::AIC_FIXPIPE);
REGISTER_EVAL_FUNC(kComputeVector, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kComputeCube, CubeCompute, PipeType::AICORE_CUBE);
REGISTER_EVAL_FUNC(kAbs, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMoveUbToGm, StoreApi, PipeType::AIV_MTE3);
REGISTER_EVAL_FUNC(kMoveGmToUb, LoadApi, PipeType::AIV_MTE2);
REGISTER_EVAL_FUNC(kExp, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSub, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kDiv, DivCompute, PipeType::AICORE_VEC);
// reduce类算子要按输入来计算代价
REGISTER_EVAL_FUNC(kMax, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSum, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCast, CastCompute, PipeType::AICORE_VEC);
// broadcast要按输出size来计算代价
REGISTER_EVAL_FUNC(kBroadcast, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMul, MulCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kNeg, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kAdd, AddCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kWhere, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kRsqrt, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kConstant, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kReduction, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kStoreReduce, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kToType, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSigmoid, Sigmoid, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMuls, MulsCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kFlashSoftmax, SoftmaxFlashV2, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kDropOut, DropoutCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSelect, SelectCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMatMul, MatmulCompute, PipeType::AIC_MTE2);
REGISTER_EVAL_FUNC(kCalcMean, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcRstd, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcY, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcMeanSlice, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcRstdSlice, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVFWelfordPart1Update, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVFWelfordPart1Finalize, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVFCalcYWelford, VectorCompute, PipeType::AICORE_VEC);
} // namespace att


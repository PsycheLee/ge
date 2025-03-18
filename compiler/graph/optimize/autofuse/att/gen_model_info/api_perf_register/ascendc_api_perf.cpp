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
#include "common/checker.h"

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

static std::string kUnitVector = "UnitVector";
static std::string kUnitMTE1 = "UnitMTE1";
static std::string kUnitMTE2 = "UnitMTE2";
static std::string kUnitMTE3 = "UnitMTE3";
static std::string kUnitScalar = "UnitScalar";
static std::string kUnitCube = "UnitCube";
const std::map<std::string, Expr> kBandwidthMap = {
  {kMoveGmToL1, CreateExpr(32U)},
  {kMoveL2ToL1, CreateExpr(110U)},
  {kMoveL1ToL0a, CreateExpr(512U)},
  {kMoveL1ToL0b, CreateExpr(256U)},
  {kMoveL0cToL2, CreateExpr(86U)},
  {kMoveL0cToGm, CreateExpr(32U)},
  {kMoveGmToUb, CreateExpr(32U)},
  {kMoveUbToGm, CreateExpr(32U)}
};

Expr One = ge::sym::kSymbolOne;
// TTODO:转成auto One的形式，现在会报错
const auto kNd2NzStartCost = CreateExpr(210U);
const auto kMte1StartCost = CreateExpr(26U);
const auto kHeadCost = CreateExpr(4U);
const auto kInitA = CreateExpr(1U);
const auto kInitB = CreateExpr(1U);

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

/*
Copy算子的性能公式：
  1. 计算数据大小：data_size = tensor的元素数 * data_type_size
  2. 计算cycles：cycles = data_size / 算子所对应的带宽，带宽值参见kBandwidthMap
  3. 计算weight：weight = 256 / (尾轴的元素数 - 1)
  4. 计算性能公式：perf = weight * cycles
*/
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  Expr inputDimProduct = accumulate(input_dims.begin(), input_dims.end(), One,
                                    [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (op_type == kMoveL0cToGm) {
    dim_product = inputDimProduct;
  }
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = ge::sym::Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = ge::sym::Div(data_size, kBandwidthMap.at(op_type));
  Expr dens = ge::sym::Sub(ge::sym::Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = One;
  }
  auto weight = ge::sym::Div(CreateExpr(256), dens);
  perf[GetPipeType(op_type)] = ge::sym::Mul(cycles, weight);
  return perf;
}

/*
CopyGMtoL1算子的性能公式：
  1. 计算数据大小：data_size = tensor的元素数 * data_type_size
  2. 计算cycles：cycles = data_size / 算子所对应的带宽 + 头开销(kNd2NzStartCost)
  3. 计算weight：weight = 256 / (尾轴的元素数 - 1)
  4. 计算性能公式：perf = weight * cycles
*/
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = ge::sym::Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = ge::sym::Div(data_size, kBandwidthMap.at(op_type));
  cycles = ge::sym::Add(cycles, kNd2NzStartCost);
  Expr dens = ge::sym::Sub(ge::sym::Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = One;
  }
  auto weight = ge::sym::Div(CreateExpr(256), dens);
  perf[GetPipeType(op_type)] = ge::sym::Mul(cycles, weight);
  return perf;
}

/*
CopyFromL1算子的性能公式：
  1. 计算数据大小：data_size = tensor的元素数 * data_type_size
  2. 计算cycles：cycles = data_size / 算子所对应的带宽 + 头开销(kMte1StartCost)
  3. 计算weight：weight = 256 / (尾轴的元素数 - 1)
  4. 计算性能公式：perf = weight * cycles
*/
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = ge::sym::Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = ge::sym::Div(data_size, kBandwidthMap.at(op_type));
  cycles = ge::sym::Add(cycles, kMte1StartCost);
  Expr dens = ge::sym::Sub(ge::sym::Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = One;
  }
  auto weight = ge::sym::Div(CreateExpr(256), dens);
  perf[GetPipeType(op_type)] = ge::sym::Mul(cycles, weight);
  return perf;
}

/*
Cube算子的性能公式：
  1. 计算cycles_a：cycles_a = ceiling(a[0] / 16) * ceiling(a[1] / 16)
  2. 计算cycles_b：cycles_b = ceiling(b[0] / 16) * ceiling(b[1] / 16)
  3. 计算性能公式：perf = cycles_a * cycles_b
*/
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
  auto cycles = One;
  if (a_shape.size() >= 2U) {
    for (uint32_t i = 0U; i < a_shape.size(); i++) {
      auto length = input_shapes[0].dims[i];
      cycles = ge::sym::Mul(cycles, ge::sym::Div(ge::sym::Add(length, CreateExpr(15)), CreateExpr(16)));
    }
    for (uint32_t i = 1U; i < b_shape.size(); i++) {
      auto length = input_shapes[1].dims[i];
      cycles = ge::sym::Mul(cycles, ge::sym::Div(ge::sym::Add(length, CreateExpr(15)), CreateExpr(16)));
    }
  }
  perf[GetPipeType(op_type)] = cycles;
  return perf;
}

/*
Vector算子的性能公式：
  1. 计算数据大小：data_size = 输入输出中dim更大的那个tensor的元素数 * data_type_size
  2. 计算cycles：cycles = data_size / 128, 这里的128被视作带宽
  3. 计算weight：weight = 256 / (尾轴的元素数 - 1)
  4. 计算性能公式：perf = cycles * weight
*/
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = ge::sym::Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = ge::sym::Div(data_size, CreateExpr(128));
  Expr dens = ge::sym::Sub(ge::sym::Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = One;
  }
  auto weight = ge::sym::Div(CreateExpr(256), dens);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, kHeadCost);
  return perf;
}

/*
Sigmoid算子的性能公式：
  Sigmoid算子被视作调用了3次Vector算子，所以性能公式为Vector算子性能公式的3倍
*/
std::map<PipeType, Expr> Sigmoid(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  perf = VectorCompute(op_type, input_shapes, output_shapes, left_space);
  perf[GetPipeType(op_type)] = ge::sym::Mul(perf[GetPipeType(op_type)], CreateExpr(3));
  return perf;
}

/*
Matmul算子的性能公式：
  a.使用查表法，查询不同input shape对应的matmul性能
  b.(当且仅当编译选项FORMULAS_PERF打开时) 保留的通用性能公式，目前不采用这套方案
*/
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
    GELOGW("MatMul input/output shape is not valid.");
      return perf;
  }
  auto m = c_shape[output_size - 2U];
  auto k = a_shape[input_size - 1U];
  auto n = c_shape[output_size - 1U];
  m = ge::sym::Div(m, CreateExpr(16));
  k = ge::sym::Div(k, CreateExpr(16));
  n = ge::sym::Div(n, CreateExpr(16));
  auto bw_gm = CreateExpr(4.7087f);
  auto bw_l2 = CreateExpr(62.2890f);
  auto alpha_a = CreateExpr(0.9504f);
  auto beta_a = CreateExpr(20.0944f);
  auto gamma_a = CreateExpr(1.2069f);
  auto alpha_b = CreateExpr(0.8999f);
  auto beta_b = CreateExpr(0.3985f);
  auto gamma_b = CreateExpr(0.9217f);
  auto eps_a = CreateExpr(0.0000000014f);
  auto eps_b = CreateExpr(0.0000000026f);
  auto factor_a = ge::sym::Add(ge::sym::Mul(k, gamma_a), eps_a);
  auto factor_b = ge::sym::Add(ge::sym::Mul(n, gamma_b), eps_b);
  auto repeat_a = ge::sym::Add(ge::sym::Mul(n, alpha_a), beta_a);
  auto repeatB = ge::sym::Add(ge::sym::Mul(m, alpha_b), beta_b);
  auto load_a_gm = ge::sym::Div(ge::sym::Mul(m, k), bw_gm);
  auto load_a_l2 = ge::sym::Mul(ge::sym::Div(ge::sym::Mul(m, k), bw_l2), repeat_a);
  auto load_b_gm = ge::sym::Div(ge::sym::Mul(k, n), bw_gm);
  auto load_b_l2 = ge::sym::Mul(ge::sym::Div(ge::sym::Mul(k, n), bw_l2), repeatB);
  auto mte2_cycle = ge::sym::Add(ge::sym::Mul(ge::sym::Add(load_a_gm, load_a_l2), factor_a), ge::sym::Mul(ge::sym::Add(load_b_gm, load_b_l2), factor_b));
  auto factor1 = CreateExpr(0.005784f);
  auto factor2 = CreateExpr(0.003456f);
  auto factor3 = CreateExpr(0.009211f);
  auto ratio_m = ge::sym::Mul(m, factor1);
  auto ratio_n = ge::sym::Mul(n, factor2);
  auto ratio_k = ge::sym::Mul(k, factor3);
  auto factor4 = CreateExpr(37316800400.0f);
  auto factor5 = CreateExpr(172892216000.0f);
  auto factor6 = CreateExpr(87941155700.0f);
  auto ratio_a = ge::sym::Div(ge::sym::Mul(m, k), factor4);
  auto ratio_b = ge::sym::Div(ge::sym::Mul(n, k), factor6);
  auto ratio_c = ge::sym::Div(ge::sym::Mul(m, n), factor5);
  auto ratio = ge::sym::Add(ge::sym::Add(ratio_a, ratio_b), ratio_c);
  ratio = ge::sym::Add(ratio, ge::sym::Add(ge::sym::Add(ratio_m, ratio_n), ratio_k));
  mte2_cycle = ge::sym::Div(mte2_cycle, ratio);
  perf[PipeType::AIC_MTE2] = mte2_cycle;
#else
  auto func_key = GetPerfFuncKey(op_type, input_shapes, output_shapes);
  auto func_key_expr = CreateExpr(func_key);
  perf[PipeType::AIC_MTE2] = func_key_expr;
#endif
  return perf;
}

/*
Add算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> AddCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(62.17f);
  Expr a = CreateExpr(0.0f);
  Expr b = CreateExpr(0.0f);
  Expr c = CreateExpr(0.81f);
  Expr h = CreateExpr(34.94f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Muls算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> MulsCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                     const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(2425.89f);
  Expr a = CreateExpr(0.02f);
  Expr b = CreateExpr(-64.0f);
  Expr c = CreateExpr(13.13f);
  Expr h = CreateExpr(54.00f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Mul算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> MulCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(483.11f);
  Expr a = CreateExpr(0.0f);
  Expr b = CreateExpr(0.0f);
  Expr c = CreateExpr(6.29f);
  Expr h = CreateExpr(37.93f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Dropout算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> DropoutCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(50.05f);
  Expr a = CreateExpr(0.0f);
  Expr b = CreateExpr(0.0f);
  Expr c = CreateExpr(0.99f);
  Expr h = CreateExpr(74.52f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Select算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> SelectCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(4.75f);
  Expr a = CreateExpr(1.05f);
  Expr b = CreateExpr(-47.27f);
  Expr c = CreateExpr(0.06f);
  Expr h = CreateExpr(101.88f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Div算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> DivCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(0.80f);
  Expr a = CreateExpr(4.10f);
  Expr b = CreateExpr(174.38f);
  Expr c = CreateExpr(0.02f);
  Expr h = CreateExpr(55.06f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Cast算子的性能公式：
  返回常数值18
*/
std::map<PipeType, Expr> CastCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                     const std::map<HardwareDef, Expr> &left_space) {
  (void)input_shapes;
  (void)output_shapes;
  (void)left_space;
  Expr constant = CreateExpr(18);
  std::map<PipeType, Expr> perf;
  perf[GetPipeType(op_type)] = constant;
  return perf;
}

/*
Softmax算子的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
*/
std::map<PipeType, Expr> SoftmaxFlashV2(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(0.89f);
  Expr a = CreateExpr(6.14f);
  Expr b = CreateExpr(-5.60f);
  Expr c = CreateExpr(0.06f);
  Expr h = CreateExpr(44.39f);

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Loadapi的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
  其中t, a, b, c, h根据输入的position及输出的datatype改变
*/
std::map<PipeType, Expr> LoadApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  Expr t;
  Expr a;
  Expr b;
  Expr c;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].loc == HardwareDef::GM) {
    if (output_shapes[0].data_type == "float16") {
      t = CreateExpr(51.17f);
      a = CreateExpr(1.12f);
      b = CreateExpr(41.40f);
      c = CreateExpr(0.89f);
      h = CreateExpr(11.50f);
    } else if (output_shapes[0].data_type == "float32") {
      t = CreateExpr(30421.24f);
      a = CreateExpr(5.01f);
      b = CreateExpr(27240.69f);
      c = CreateExpr(1051.66f);
      h = CreateExpr(13.12f);
    } else if (output_shapes[0].data_type == "uint8") {
      t = CreateExpr(43072.54f);
      a = CreateExpr(0.01f);
      b = CreateExpr(-64.00f);
      c = CreateExpr(377.21f);
      h = CreateExpr(7.79f);
    } else if (output_shapes[0].data_type == "bfloat16") {
      t = CreateExpr(51.17f);
      a = CreateExpr(1.12f);
      b = CreateExpr(41.40f);
      c = CreateExpr(0.89f);
      h = CreateExpr(11.50f);
    } else {
      // TTODO:缺省值，需要补充
      t = CreateExpr(51.17f);
      a = CreateExpr(1.12f);
      b = CreateExpr(41.40f);
      c = CreateExpr(0.89f);
      h = CreateExpr(11.50f);
    }
  } else if (input_shapes[0].loc == HardwareDef::L2) {
    if (output_shapes[0].data_type == "float16") {
      t = CreateExpr(862.13f);
      a = CreateExpr(0.00f);
      b = CreateExpr(0.00f);
      c = CreateExpr(6.30f);
      h = CreateExpr(7.97f);
    } else if (output_shapes[0].data_type == "float32") {
      t = CreateExpr(19.91f);
      a = CreateExpr(1.35f);
      b = CreateExpr(1377.44f);
      c = CreateExpr(0.29f);
      h = CreateExpr(4.85f);
    } else if (output_shapes[0].data_type == "uint8") {
      t = CreateExpr(290.75f);
      a = CreateExpr(2.16f);
      b = CreateExpr(478.44f);
      c = CreateExpr(1.04f);
      h = CreateExpr(9.90f);
    } else {
      // TTODO:缺省值,需要补充
      t = CreateExpr(862.13f);
      a = CreateExpr(0.00f);
      b = CreateExpr(0.00f);
      c = CreateExpr(6.30f);
      h = CreateExpr(7.97f);
    }
  } else {
    // TTODO:缺省值,需要补充
    t = CreateExpr(862.13f);
    a = CreateExpr(0.00f);
    b = CreateExpr(0.00f);
    c = CreateExpr(6.30f);
    h = CreateExpr(7.97f);
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
  return perf;
}

/*
Storeapi的性能公式：
  1. cycles = 输入的一个tensor的元素数 / t
  2. weight = a / (尾轴的元素数 + b) + c
  3. perf = cycles * weight + h
  其中t, a, b, c, h根据输入的datatype改变
*/
std::map<PipeType, Expr> StoreApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  Expr t;
  Expr a;
  Expr b;
  Expr c;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type == "float16") {
    t = CreateExpr(9453.09f);
    a = CreateExpr(0.00f);
    b = CreateExpr(0.00f);
    c = CreateExpr(164.63f);
    h = CreateExpr(0.22f);
  } else {
    // TTODO:缺省值,需要补充
    t = CreateExpr(4232.45f);
    a = CreateExpr(0.0f);
    b = CreateExpr(0.0f);
    c = CreateExpr(146.72f);
    h = CreateExpr(1.04f);
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), One, [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = ge::sym::Div(dim_product, t);
  auto weight = ge::sym::Add(ge::sym::Div(a, ge::sym::Add(dims.back(), b)), c);
  cycles = ge::sym::Mul(cycles, weight);
  perf[GetPipeType(op_type)] = ge::sym::Add(cycles, h);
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

// TTODO:缺省值
REGISTER_EVAL_FUNC(kUnitVector, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kUnitMTE1, CopyFromL1, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kUnitMTE2, LoadApi, PipeType::AIV_MTE2);
REGISTER_EVAL_FUNC(kUnitMTE3, StoreApi, PipeType::AIV_MTE3);
REGISTER_EVAL_FUNC(kUnitScalar, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kUnitCube, CubeCompute, PipeType::AICORE_CUBE);
} // namespace att


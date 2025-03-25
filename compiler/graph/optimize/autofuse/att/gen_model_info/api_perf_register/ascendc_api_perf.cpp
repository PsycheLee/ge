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

using namespace ge::sym;
namespace att {
// mte
static const std::string kMoveGmToL1 = "T_LoadTscm";
static const std::string kMoveL2ToL1 = "CopyL2ToL1";
static const std::string kMoveL1ToL0a = "T_LoadA";
static const std::string kMoveL1ToL0b = "T_LoadB";
static const std::string kMoveL0cToL2 = "CopyL0CToL2";
static const std::string kMoveL0cToGm = "T_FixPipeTrans";
static const std::string kMoveGmToUb = "Load";
static const std::string kMoveUbToGm = "Store";
// cube
static const std::string kComputeCube = "T_Mmad";
static const std::string kMatMul = "MatMul";
// vec
static const std::string kComputeVector = "VectorCompute";
static const std::string kAbs = "Abs";
static const std::string kAdds = "Adds";
static const std::string kAdd = "Add";
static const std::string kAnd = "And";
static const std::string kBroadcast = "Broadcast";
static const std::string kCast = "Cast";
static const std::string kCompareScalarEQ = "CompareScalarEQ";
static const std::string kCompareScalarGE = "CompareScalarGE";
static const std::string kCompareScalarGT = "CompareScalarGT";
static const std::string kCompareScalarLE = "CompareScalarLE";
static const std::string kCompareScalarNE = "CompareScalarNE";
static const std::string kDiv = "Div";
static const std::string kDuplicate = "Duplicate";
static const std::string kErf = "Erf";
static const std::string kExp = "Exp";
static const std::string kLogicalAnd = "LogicalAnd";
static const std::string kLogicalOr = "LogicalOr";
static const std::string kMaximum = "Maximum";
static const std::string kMaxs = "Maxs";
static const std::string kMax = "Max";
static const std::string kMinimum = "Minimum";
static const std::string kMins = "Mins";
static const std::string kMin = "Min";
static const std::string kMuls = "Muls";
static const std::string kMul = "Mul";
static const std::string kNeg = "Neg";
static const std::string kReciprocal = "Reciprocal";
static const std::string kRelu = "Relu";
static const std::string kRsqrt = "Rsqrt";
static const std::string kSelect = "Select";
static const std::string kSetVectorMask = "SetVectorMask";
static const std::string kSigmoid = "Sigmoid";
static const std::string kSign = "Sign";
static const std::string kSqrt = "Sqrt";
static const std::string kSub = "Sub";
static const std::string kSum = "Sum";
static const std::string kTanh = "Tanh";
static const std::string kWholeReduceMax = "WholeReduceMax";
static const std::string kWholeReduceMin = "WholeReduceMin";
static const std::string kWholeReduceSum = "WholeReduceSum";
static const std::string kZerosLike = "ZerosLike";
static const std::string kWhere = "Where";
static const std::string kConstant = "Constant";
static const std::string kReduction = "Reduction";
static const std::string kStoreReduce = "Store_Reduction";
static const std::string kToType = "To_Type";
static const std::string kFlashSoftmax = "FlashSoftmax";
static const std::string kDropOut = "Dropout";
static const std::string kCalcMean = "CalcMean";
static const std::string kCalcRstd = "CalcRstd";
static const std::string kCalcY = "CalcY";
static const std::string kCalcMeanSlice = "CalcMeanSlice";
static const std::string kCalcRstdSlice = "CalcRstdSlice";
static const std::string kVFWelfordPart1Update = "VFWelfordPart1Update";
static const std::string kVFWelfordPart1Finalize = "VFWelfordPart1Finalize";
static const std::string kVFCalcYWelford = "VFCalcYWelford";

static const std::string kUnitMTE1 = "UnitMTE1";
static const std::string kUnitMTE2 = "UnitMTE2";
static const std::string kUnitMTE3 = "UnitMTE3";
static const std::string kUnitVector = "UnitVector";
static const std::string kUnitCube = "UnitCube";
// bandwidth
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

Perf GetPerfFunc(const std::string &op_type) {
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr input_dim_product = accumulate(input_dims.begin(), input_dims.end(), CreateExpr(1),
                                    [](Expr a, Expr b) { return Mul(a, b); });
  if (op_type == kMoveL0cToGm) {
    dim_product = input_dim_product;
  }
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(CreateExpr(256), dens);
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  cycles = Add(cycles, kNd2NzStartCost);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(CreateExpr(256), dens);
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  cycles = Add(cycles, kMte1StartCost);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(CreateExpr(256), dens);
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
  auto cycles = CreateExpr(1);
  if (a_shape.size() >= 2U) {
    for (uint32_t i = 0U; i < a_shape.size(); i++) {
      auto length = input_shapes[0].dims[i];
      cycles = Mul(cycles, Div(Add(length, CreateExpr(15)), CreateExpr(16)));
    }
    for (uint32_t i = 1U; i < b_shape.size(); i++) {
      auto length = input_shapes[1].dims[i];
      cycles = Mul(cycles, Div(Add(length, CreateExpr(15)), CreateExpr(16)));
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
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, CreateExpr(128));
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(CreateExpr(256), dens);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, kHeadCost);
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
  GE_ASSERT_TRUE((input_size >= 2U) && (output_size >= 2U), "MatMul input/output shape is not valid.");
  auto m = c_shape[output_size - 2U];
  auto k = a_shape[input_size - 1U];
  auto n = c_shape[output_size - 1U];
  m = Div(m, CreateExpr(16));
  k = Div(k, CreateExpr(16));
  n = Div(n, CreateExpr(16));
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
  auto factor_a = Add(Mul(k, gamma_a), eps_a);
  auto factor_b = Add(Mul(n, gamma_b), eps_b);
  auto repeat_a = Add(Mul(n, alpha_a), beta_a);
  auto repeat_b = Add(Mul(m, alpha_b), beta_b);
  auto load_a_gm = Div(Mul(m, k), bw_gm);
  auto load_a_l2 = Mul(Div(Mul(m, k), bw_l2), repeat_a);
  auto load_b_gm = Div(Mul(k, n), bw_gm);
  auto load_b_l2 = Mul(Div(Mul(k, n), bw_l2), repeat_b);
  auto mte2_cycle = Add(Mul(Add(load_a_gm, load_a_l2), factor_a), Mul(Add(load_b_gm, load_b_l2), factor_b));
  auto factor1 = CreateExpr(0.005784f);
  auto factor2 = CreateExpr(0.003456f);
  auto factor3 = CreateExpr(0.009211f);
  auto ratio_m = Mul(m, factor1);
  auto ratio_n = Mul(n, factor2);
  auto ratio_k = Mul(k, factor3);
  auto factor4 = CreateExpr(37316800400.0f);
  auto factor5 = CreateExpr(172892216000.0f);
  auto factor6 = CreateExpr(87941155700.0f);
  auto ratio_a = Div(Mul(m, k), factor4);
  auto ratio_b = Div(Mul(n, k), factor6);
  auto ratio_c = Div(Mul(m, n), factor5);
  auto ratio = Add(Add(ratio_a, ratio_b), ratio_c);
  ratio = Add(ratio, Add(Add(ratio_m, ratio_n), ratio_k));
  mte2_cycle = Div(mte2_cycle, ratio);
  perf[PipeType::AIC_MTE2] = mte2_cycle;
#else
  auto func_key = GetPerfFuncKey(op_type, input_shapes, output_shapes);
  auto func_key_expr = CreateExpr(func_key);
  perf[PipeType::AIC_MTE2] = func_key_expr;
#endif
  return perf;
}

std::map<PipeType, Expr> DropoutCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(50.05f);
  Expr a = CreateExpr(0.0f);
  Expr b = CreateExpr(0.0f);
  Expr c = CreateExpr(0.99f);
  Expr h = CreateExpr(74.52f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> SoftmaxFlashV2(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t = CreateExpr(0.89f);
  Expr a = CreateExpr(6.14f);
  Expr b = CreateExpr(-5.60f);
  Expr c = CreateExpr(0.06f);
  Expr h = CreateExpr(44.39f);

  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[GetPipeType(op_type)] = Add(cycles, h);
  return perf;
}

/*
Loadapi(DataCopy from GM to UB)的性能公式：
  1. 单次MTE2 = S(数据量Byte)/T + h(指令头开销)
  2. 总MTE2 = 单次MTE2 * 调用次数 + H(pipe启动头开销)
  3. H = 1305.67
  4. h = 27.01
  5. T = 8.47 + 24.1/blockdim(单核的峰值带宽，核数越多，带宽抢占越严重，直到收敛到稳定值约为8.47)
  6. mte2 = S/T + h
  7. overall_mte2 = mte2 * mte2_count + H
*/
std::map<PipeType, Expr> LoadApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  Expr h = CreateExpr(27.01f);
  Expr a = CreateExpr(8.47f);
  Expr b = CreateExpr(24.1f);
  Expr fp16_size = CreateExpr(2);
  Expr fp32_size = CreateExpr(4);
  Expr uint8_size = CreateExpr(1);
  Expr bf16_size = CreateExpr(2);
  Expr blockdim = CreateExpr("block_dim");
  Expr t = ge::sym::Add(a, ge::sym::Div(b, blockdim));

  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = output_shapes[0].dims;
  if (dims.size() == 0U) {
    return perf;
  }
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  Expr data_size;
  if (output_shapes[0].data_type == "float16") {
    data_size = ge::sym::Mul(dim_product, fp16_size);
  } else if (output_shapes[0].data_type == "float32") {
    data_size = ge::sym::Mul(dim_product, fp32_size);
  } else if (output_shapes[0].data_type == "uint8") {
    data_size = ge::sym::Mul(dim_product, uint8_size);
  } else if (output_shapes[0].data_type == "bfloat16") {
    data_size = ge::sym::Mul(dim_product, bf16_size);
  } else {
    return perf;
  }
  auto cycles = ge::sym::Div(data_size, t);
  cycles = ge::sym::Add(cycles, h);
  perf[GetPipeType(op_type)] = cycles;
  return perf;
}
/*
StoreApi(DataCopy from UB to GM)的性能公式：
  1. 单次MTE3 = S(数据量Byte)/T + h(指令头开销)
  2. 总MTE3 = 单次MTE3 * 调用次数 + H(pipe启动头开销)
  3. H = 497.36
  4. h = 12.09
  5. T = 9.96 + 3.79/blockdim(单核的峰值带宽，核数越多，带宽抢占越严重，直到收敛到稳定值约为9.96)
  6. mte3 = S/T + h
  7. overall_mte3 = mte3 * mte3_count + H
*/
std::map<PipeType, Expr> StoreApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  Expr h = CreateExpr(12.09f);
  Expr a = CreateExpr(9.96f);
  Expr b = CreateExpr(3.79f);
  Expr fp16_size = CreateExpr(2);
  Expr fp32_size = CreateExpr(4);
  Expr uint8_size = CreateExpr(1);
  Expr bf16_size = CreateExpr(2);
  Expr blockdim = CreateExpr("block_dim");
  Expr t = ge::sym::Add(a, ge::sym::Div(b, blockdim));

  std::map<PipeType, Expr> perf;
  (void)input_shapes;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  if (dims.size() == 0U) {
    return perf;
  }
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  Expr data_size;
  if (input_shapes[0].data_type == "float16") {
    data_size = ge::sym::Mul(dim_product, fp16_size);
  } else if (input_shapes[0].data_type == "float32") {
    data_size = ge::sym::Mul(dim_product, fp32_size);
  } else if (input_shapes[0].data_type == "uint8") {
    data_size = ge::sym::Mul(dim_product, uint8_size);
  } else if (input_shapes[0].data_type == "bfloat16") {
    data_size = ge::sym::Mul(dim_product, bf16_size);
  } else {
    return perf;
  }
  auto cycles = ge::sym::Div(data_size, t);
  cycles = ge::sym::Add(cycles, h);
  perf[GetPipeType(op_type)] = cycles;
  return perf;
}

/*
Absapi的性能公式：
  float16: 0.008 * data_size + 69.118
  float32: 0.015 * data_size + 67.571
*/
std::map<PipeType, Expr> AbsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(69.118f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.015f);
    h = CreateExpr(67.571f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Addsapi的性能公式：
  float16: 0.007 * data_size + 86.259
  float32: 0.014 * data_size + 86.479
*/
std::map<PipeType, Expr> AddsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(86.259f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(86.479f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Addapi的性能公式：
  float16: 0.010 * data_size + 107.079
  float32: 0.021 * data_size + 107.966
*/
std::map<PipeType, Expr> AddApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.010f);
    h = CreateExpr(107.079f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.021f);
    h = CreateExpr(107.966f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Andapi的性能公式：
  float16: 0.011 * data_size + 100.863
  float32: 0.011 * data_size + 88.844
*/
std::map<PipeType, Expr> AndApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.011f);
    h = CreateExpr(100.863f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.011f);
    h = CreateExpr(88.844f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}

Expr BroadcastOuter(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims) {
  Expr k;
  Expr h;
  Expr perf;
  if (data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(86.259f);
  } else if (data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(86.479f);
  } else {
    return perf;
  }
  Expr dim_product = accumulate(input_dims.begin() + 1, input_dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  perf = output_dims[0] * (dim_product * k + h);
  return perf;
}

Expr BroadcastInner(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims) {
  Expr k;
  Expr h;
  Expr perf;
  if (data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(56.985f);
  } else if (data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(56.664f);
  } else {
    return perf;
  }
  perf = output_dims[0] * (output_dims[1] * k + h);
  return perf;
}

Expr BroadcastMiddle(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims) {
  Expr k;
  Expr h;
  Expr perf;
  if (data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(86.259f);
  } else if (data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(86.479f);
  } else {
    return perf;
  }
  perf = output_dims[0] * output_dims[1] * (output_dims[2] * k + h);
  return perf;
}

Expr BroadcastBoth(const std::string &data_type, const std::vector<Expr> &input_dims,
                  const std::vector<Expr> &output_dims) {
  Expr k1;
  Expr h1;
  Expr k2;
  Expr h2;
  Expr perf;
  if (data_type == "float16") {
    k1 = CreateExpr(0.007f);
    h1 = CreateExpr(86.259f);
    k2 = CreateExpr(0.008f);
    h2 = CreateExpr(56.985f);
  } else if (data_type == "float32") {
    k1 = CreateExpr(0.014f);
    h1 = CreateExpr(86.479f);
    k2 = CreateExpr(0.016f);
    h2 = CreateExpr(56.664f);
  } else {
    return perf;
  }
  perf = (output_dims[1] * k2 + h2) + output_dims[0] * (output_dims[1] * k1 + h1);
  return perf;
}

/*
Broadcastapi的性能公式：
1) input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = output_shapes[0].dims[1]:
    a. (1, B) -> (A, B) 
      A * AddApi(B)
    b. (1, B, C) -> (A, B, C)
      A * AddApi(B * C)
2) input_shapes[0].dims[0] = output_shapes[0].dims[0] && input_shapes[0].dims[1] = 1:
  2.1) input_shapes[0].dims.size() == 2
    (A, 1) -> (A, B)
      A * DuplicateApi(B)
  2.2) input_shapes[0].dims.size() != 2
    (A, 1, C) -> (A, B, C)
      A * B * AddsApi(C)
3) input_shapes[0].dims.size() == 2 && output_shapes[0].dims.size() == 2 && 
  input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = 1
    (1, 1) -> (A, B)
    DuplicateApi(B) + A * AddsApi(B)
*/
std::map<PipeType, Expr> BroadcastApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  (void)output_shapes;
  (void)left_space;
  uint32_t valid_dims_size = 2U;
  std::map<PipeType, Expr> perf;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  auto input_dims = input_shapes[0].dims;
  auto output_dims = output_shapes[0].dims;
  if (input_dims.size() <= 1U) {
    return perf;
  }
  if (input_dims[0] == 1 && input_dims[1] == output_dims[1]) {
    perf[GetPipeType(op_type)] = BroadcastOuter(input_shapes[0].data_type, input_dims, output_dims);
  } else if (input_dims[0] == output_dims[0] && input_dims[1] == 1) {
    if (input_dims.size() == valid_dims_size) {
      perf[GetPipeType(op_type)] = BroadcastInner(input_shapes[0].data_type, input_dims, output_dims);
    } else {
      perf[GetPipeType(op_type)] = BroadcastMiddle(input_shapes[0].data_type, input_dims, output_dims);
    }
  } else if (input_dims.size() == valid_dims_size && output_dims.size() == valid_dims_size && input_dims[0] == 1 && input_dims[1] == 1) {
    perf[GetPipeType(op_type)] = BroadcastBoth(input_shapes[0].data_type, input_dims, output_dims);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  return perf;
}
 
/*
Castapi的性能公式：
  fp16tofp32: 0.015 * data_size + 114.183
  fp32tofp16: 0.009 * data_size + 88.247
  fp16touint8: 0.008 * data_size + 95.164
*/
std::map<PipeType, Expr> CastApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type == "float16" && output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.015f);
    h = CreateExpr(114.183f);
  } else if (input_shapes[0].data_type == "float32" && output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.009f);
    h = CreateExpr(88.247f);
  } else if (input_shapes[0].data_type == "float16" && output_shapes[0].data_type == "uint8") {
    k = CreateExpr(0.008f);
    h = CreateExpr(95.164f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
CompareScalarEq的性能公式：
  float16: 0.008 * data_size + 46.191
  float32: 0.016 * data_size + 48.287
*/
std::map<PipeType, Expr> CompareScalarEQApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(46.191f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(48.287f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
CompareScalarGE的性能公式：
  float16: 0.009 * data_size + 44.718
  float32: 0.016 * data_size + 47.621
*/
std::map<PipeType, Expr> CompareScalarGEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.009f);
    h = CreateExpr(44.718f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(47.621f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
CompareScalarGT的性能公式：
  float16: 0.008 * data_size + 46.564
  float32: 0.016 * data_size + 48.397
*/
std::map<PipeType, Expr> CompareScalarGTApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(46.564f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(48.397f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
CompareScalarLE的性能公式：
  float16: 0.008 * data_size + 46.635
  float32: 0.016 * data_size + 48.010
*/
std::map<PipeType, Expr> CompareScalarLEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(46.635f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(48.010f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
CompareScalarNE的性能公式：
  float16: 0.008 * data_size + 45.888
  float32: 0.016 * data_size + 47.770
*/
std::map<PipeType, Expr> CompareScalarNEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(45.888f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(47.770f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Divapi的性能公式：
  float16: 0.046 * data_size + 90.516
  float32: 0.045 * data_size + 91.648
*/
std::map<PipeType, Expr> DivApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.046f);
    h = CreateExpr(90.516f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.045f);
    h = CreateExpr(91.648f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Duplicateapi的性能公式：
  float16: 0.008 * data_size + 56.985
  float32: 0.016 * data_size + 56.664
*/
std::map<PipeType, Expr> DuplicateApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(56.985f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.016f);
    h = CreateExpr(56.664f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}

/*
Erfapi的性能公式：
  float16: 0.701 * data_size
  float32: 0.607 * data_size
*/
std::map<PipeType, Expr> ErfApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.701f);
    h = CreateExpr(0.0f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.607f);
    h = CreateExpr(0.0f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Expapi的性能公式：
  float16: 0.031 * data_size + 66.936
  float32: 0.031 * data_size + 70.328
*/
std::map<PipeType, Expr> ExpApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.031f);
    h = CreateExpr(66.936f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.031f);
    h = CreateExpr(70.328f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Maxsapi的性能公式：
  float16: 0.007 * data_size + 82.905
  float32: 0.014 * data_size + 83.688
*/
std::map<PipeType, Expr> MaxsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(82.905f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(83.688f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Maxapi的性能公式：
  float16: 0.011 * data_size + 102.256
  float32: 0.022 * data_size + 105.048
*/
std::map<PipeType, Expr> MaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.011f);
    h = CreateExpr(102.256f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.022f);
    h = CreateExpr(105.048f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Minsapi的性能公式：
  float16: 0.007 * data_size + 84.175
  float32: 0.014 * data_size + 83.740
*/
std::map<PipeType, Expr> MinsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(84.175f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(83.740f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Minapi的性能公式：
  float16: 0.011 * data_size + 102.233
  float32: 0.022 * data_size + 104.881
*/
std::map<PipeType, Expr> MinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.011f);
    h = CreateExpr(102.233f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.022f);
    h = CreateExpr(104.881f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Mulsapi的性能公式：
  float16: 0.007 * data_size + 85.893
  float32: 0.014 * data_size + 86.186
*/
std::map<PipeType, Expr> MulsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(85.893f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(86.186f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Mulapi的性能公式：
  float16: 0.011 * data_size + 108.428
  float32: 0.021 * data_size + 109.539
*/
std::map<PipeType, Expr> MulApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.011f);
    h = CreateExpr(108.428f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.021f);
    h = CreateExpr(109.539f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Reciprocalapi的性能公式：
  float16: 0.008 * data_size + 60.669
  float32: 0.015 * data_size + 73.909
*/
std::map<PipeType, Expr> ReciprocalApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(60.669f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.015f);
    h = CreateExpr(73.909f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Reluapi的性能公式：
  float16: 0.008 * data_size + 69.372
  float32: 0.015 * data_size + 68.871
*/
std::map<PipeType, Expr> ReluApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.008f);
    h = CreateExpr(69.372f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.015f);
    h = CreateExpr(68.871f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Rsqrtapi的性能公式：
  float16: 0.007 * data_size + 83.556
  float32: 0.014 * data_size + 82.356
*/
std::map<PipeType, Expr> RsqrtApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.007f);
    h = CreateExpr(83.556f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.014f);
    h = CreateExpr(82.356f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
SetVectorMaskApi的性能公式：
  float16: 31.420
  float32: 31.545
*/
std::map<PipeType, Expr> SetVectorMaskApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    h = CreateExpr(31.420f);
  } else if (output_shapes[0].data_type == "float32") {
    h = CreateExpr(31.545f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  perf[GetPipeType(op_type)] = h;
  return perf;
}
 
/*
Sigmoidapi的性能公式：
  float16: 0.101 * data_size + 173.242
  float32: 0.126 * data_size + 162.248
*/
std::map<PipeType, Expr> SigmoidApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.101f);
    h = CreateExpr(173.242f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.126f);
    h = CreateExpr(162.248f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Signapi的性能公式：
  float16: 0.085 * data_size + 148.317
  float32: 0.170 * data_size + 138.481
*/
std::map<PipeType, Expr> SignApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.085f);
    h = CreateExpr(148.317f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.170f);
    h = CreateExpr(138.481f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Sqrtapi的性能公式：
  float16: 0.031 * data_size + 72.931
  float32: 0.031 * data_size + 75.542
*/
std::map<PipeType, Expr> SqrtApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.031f);
    h = CreateExpr(72.931f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.031f);
    h = CreateExpr(75.542f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Subapi的性能公式：
  float16: 0.011 * data_size + 109.197
  float32: 0.021 * data_size + 109.468
*/
std::map<PipeType, Expr> SubApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.011f);
    h = CreateExpr(109.197f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.021f);
    h = CreateExpr(109.468f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Tanhapi的性能公式：
  float16: 0.199 * data_size
  float32: 0.157 * data_size + 211.023
*/
std::map<PipeType, Expr> TanhApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.199f);
    h = CreateExpr(0.0f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.157f);
    h = CreateExpr(211.023f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
Selectapi的性能公式：
  float16: 0.012 * data_size + 105.215
  float32: 0.023 * data_size + 113.463
*/
std::map<PipeType, Expr> SelectApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (output_shapes[0].data_type == "float16") {
    k = CreateExpr(0.012f);
    h = CreateExpr(105.215f);
  } else if (output_shapes[0].data_type == "float32") {
    k = CreateExpr(0.023f);
    h = CreateExpr(113.463f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
WholeReduceMaxapi的性能公式：
  float16: 0.055 * data_size + 62.525
  float32: 0.109 * data_size + 66.517
*/
std::map<PipeType, Expr> WholeReduceMaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type == "float16") {
    k = CreateExpr(0.055f);
    h = CreateExpr(62.525f);
  } else if (input_shapes[0].data_type == "float32") {
    k = CreateExpr(0.109f);
    h = CreateExpr(66.517f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
/*
WholeReduceMinapi的性能公式：
  float16: 0.055 * data_size + 62.377
  float32: 0.109 * data_size + 66.516
*/
std::map<PipeType, Expr> WholeReduceMinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  Expr k;
  Expr h;
  std::map<PipeType, Expr> perf;
  (void)output_shapes;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type == "float16") {
    k = CreateExpr(0.055f);
    h = CreateExpr(62.377f);
  } else if (input_shapes[0].data_type == "float32") {
    k = CreateExpr(0.109f);
    h = CreateExpr(66.516f);
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (dims.size() == 0U) {
    return perf;
  }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}
 
 /*
 WholeReduceSumapi的性能公式：
   float16: 0.055 * data_size + 76.318
   float32: 0.109 * data_size + 78.505
 */
 std::map<PipeType, Expr> WholeReduceSumApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
   Expr k;
   Expr h;
   std::map<PipeType, Expr> perf;
   (void)output_shapes;
   (void)left_space;
   if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
     return perf;
   }
   if (input_shapes[0].data_type == "float16") {
     k = CreateExpr(0.055f);
     h = CreateExpr(76.318f);
   } else if (input_shapes[0].data_type == "float32") {
     k = CreateExpr(0.109f);
     h = CreateExpr(78.505f);
   } else {
     // TTODO:缺省值,需要补充
     return perf;
   }
   auto dims = input_shapes[0].dims;
   Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
   if (dims.size() == 0U) {
     return perf;
   }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}

/*
LogicalAndapi的性能公式：
  float16: 1个Cast(halftouint8_t)+1个Mul
  0.019 * data_size + 203.592
  float32: 1个Cast(halftouint8_t)+1个Mul+2个Cast(fp32tofp16)
  0.037 * data_size + 373.914
*/
std::map<PipeType, Expr> LogicalAndApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
   Expr k;
   Expr h;
   std::map<PipeType, Expr> perf;
   (void)output_shapes;
   (void)left_space;
   if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
     return perf;
   }
   if (input_shapes[0].data_type == "float16") {
     k = CreateExpr(0.019f);
     h = CreateExpr(203.592f);
   } else if (input_shapes[0].data_type == "float32") {
     k = CreateExpr(0.037f);
     h = CreateExpr(380.086f);
   } else {
     // TTODO:缺省值,需要补充
     return perf;
   }
   auto dims = input_shapes[0].dims;
   Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
   if (dims.size() == 0U) {
     return perf;
   }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}

/*
LogicalOrapi的性能公式：
  float16: 1个Cast(halftouint8_t)+1个Max
  0.019 * data_size + 197.420
  float32: 1个Cast(halftouint8_t)+1个Max+2个Cast(fp32tofp16)
  0.037 * data_size + 373.914
*/
std::map<PipeType, Expr> LogicalOrApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
   Expr k;
   Expr h;
   std::map<PipeType, Expr> perf;
   (void)output_shapes;
   (void)left_space;
   if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
     return perf;
   }
   if (input_shapes[0].data_type == "float16") {
     k = CreateExpr(0.019f);
     h = CreateExpr(197.420f);
   } else if (input_shapes[0].data_type == "float32") {
     k = CreateExpr(0.037f);
     h = CreateExpr(373.914f);
   } else {
     // TTODO:缺省值,需要补充
     return perf;
   }
   auto dims = input_shapes[0].dims;
   Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
   if (dims.size() == 0U) {
     return perf;
   }
  perf[GetPipeType(op_type)] = dim_product * k + h;
  return perf;
}

std::map<PipeType, Expr> DefaultApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  perf[GetPipeType(op_type)] = CreateExpr(1.0f);
  return perf;
}

EvalCosts &EvalCosts::Instance() {
  static EvalCosts eval_costs;
  return eval_costs;
}

REGISTER_EVAL_FUNC(kMoveGmToL1, CopyGMtoL1, PipeType::AICORE_MTE2);
REGISTER_EVAL_FUNC(kMoveUbToGm, StoreApi, PipeType::AIV_MTE3);
REGISTER_EVAL_FUNC(kMoveGmToUb, LoadApi, PipeType::AIV_MTE2);
REGISTER_EVAL_FUNC(kMoveL2ToL1, Copy, PipeType::AICORE_MTE2);
REGISTER_EVAL_FUNC(kMoveL1ToL0a, CopyFromL1, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kMoveL1ToL0b, CopyFromL1, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kMoveL0cToL2, Copy, PipeType::AIC_FIXPIPE);
REGISTER_EVAL_FUNC(kMoveL0cToGm, Copy, PipeType::AIC_FIXPIPE);
REGISTER_EVAL_FUNC(kComputeVector, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kComputeCube, CubeCompute, PipeType::AICORE_CUBE);
REGISTER_EVAL_FUNC(kAbs, AbsApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kAdds, AddsApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kAdd, AddApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kAnd, AndApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kBroadcast, BroadcastApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCast, CastApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCompareScalarEQ, CompareScalarEQApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCompareScalarGE, CompareScalarGEApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCompareScalarGT, CompareScalarGTApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCompareScalarLE, CompareScalarLEApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCompareScalarNE, CompareScalarNEApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kDiv, DivApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kDuplicate, DuplicateApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kErf, ErfApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kExp, ExpApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kLogicalAnd, LogicalAndApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kLogicalOr, LogicalOrApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMaximum, MaxApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMaxs, MaxsApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMax, WholeReduceMaxApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMinimum, MinApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMins, MinsApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMin, WholeReduceMinApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMuls, MulsApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMul, MulApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kNeg, MulsApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kReciprocal, ReciprocalApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kRelu, ReluApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kRsqrt, RsqrtApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSetVectorMask, SetVectorMaskApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSelect, SelectApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSigmoid, SigmoidApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSign, SignApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSqrt, SqrtApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSub, SubApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kSum, WholeReduceSumApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kTanh, TanhApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kWholeReduceMax, WholeReduceMaxApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kWholeReduceMin, WholeReduceMinApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kWholeReduceSum, WholeReduceSumApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kZerosLike, DuplicateApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kWhere, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kConstant, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kReduction, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kStoreReduce, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kToType, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kFlashSoftmax, SoftmaxFlashV2, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kDropOut, DropoutCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kMatMul, MatmulCompute, PipeType::AIC_MTE2);
REGISTER_EVAL_FUNC(kCalcMean, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcRstd, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcY, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcMeanSlice, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kCalcRstdSlice, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVFWelfordPart1Update, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVFWelfordPart1Finalize, VectorCompute, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kVFCalcYWelford, VectorCompute, PipeType::AICORE_VEC);

REGISTER_EVAL_FUNC(kUnitMTE1, DefaultApi, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kUnitMTE2, DefaultApi, PipeType::AICORE_MTE2);
REGISTER_EVAL_FUNC(kUnitMTE3, DefaultApi, PipeType::AICORE_MTE3);
REGISTER_EVAL_FUNC(kUnitVector, DefaultApi, PipeType::AICORE_VEC);
REGISTER_EVAL_FUNC(kUnitCube, DefaultApi, PipeType::AICORE_CUBE);
} // namespace att


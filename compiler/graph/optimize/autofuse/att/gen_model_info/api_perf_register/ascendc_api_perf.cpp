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
static const std::map<std::string, uint32_t> datasize_map = {
  {"float16", 2},
  {"float32", 4},
};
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
static const std::string kBlockReduceMax = "BlockReduceMax";
static const std::string kBlockReduceMin = "BlockReduceMin";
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
static const std::string kLogicalNot = "LogicalNot";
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
static const std::string kReduceAll = "ReduceAll";
static const std::string kReduceAny = "ReduceAny";
static const std::string kReduceMax = "ReduceMax";
static const std::string kReduceMean = "ReduceMean";
static const std::string kReduceMin = "ReduceMin";
static const std::string kReduceSum = "ReduceSum";
static const std::string kReduceProd = "ReduceProd";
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
  Expr ub_align = CreateExpr(32);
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
  data_size = ge::sym::Max(ub_align, data_size);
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
  Expr ub_align = CreateExpr(32);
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
  data_size = ge::sym::Max(ub_align, data_size);
  auto cycles = ge::sym::Div(data_size, t);
  cycles = ge::sym::Add(cycles, h);
  perf[GetPipeType(op_type)] = cycles;
  return perf;
}

/*
线性表达式:
datatype * k + h
param_mask:
  key : datatype
  value[0] : k
  value[1] : h
*/
bool LinearFunc(const std::map<std::string, std::vector<float>> &param_map,
                const std::string &dtype, const Expr &data_size, Expr &res) {
  auto it = param_map.find(dtype);
  if (it != param_map.end()) {
    res = data_size * CreateExpr(it->second[0]) + CreateExpr(it->second[1]);
    return true;
  }
  return false;
}

bool GetDatasize(const std::vector<TensorShapeInfo> &shapes, Expr &dim_product) {
  if (shapes.size() == 0U) {
    return false;
  }
  auto dims = shapes[0].dims;
  if (dims.size() == 0U) {
    return false;
  }
  dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  return true;
}

/*
Absapi的性能公式：
  float16: (0.008 * data_size + 5.118) + 64(PIPE头开销)
  float32: (0.015 * data_size + 3.571) + 64(PIPE头开销)
*/
bool AbsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 5.118f};
  param_dtype["float32"] = {0.015f, 3.571f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AbsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (AbsPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
Addsapi的性能公式：
  float16: (0.007 * data_size + 22.259) + 64(PIPE头开销)
  float32: (0.014 * data_size + 22.479) + 64(PIPE头开销)
*/
bool AddsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 22.259f};
  param_dtype["float32"] = {0.014f, 22.479f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AddsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (AddsPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
Addapi的性能公式：
  float16: (0.010 * data_size + 43.079) + 64(PIPE头开销)
  float32: (0.021 * data_size + 43.966) + 64(PIPE头开销)
*/
bool AddPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.010f, 43.079f};
  param_dtype["float32"] = {0.021f, 43.966f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AddApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (AddPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
Andapi的性能公式：
  float16: (0.011 * data_size + 36.863) + 64(PIPE头开销)
  float32: (0.011 * data_size + 24.844) + 64(PIPE头开销)
*/
bool AndPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.011f, 36.863f};
  param_dtype["float32"] = {0.011f, 24.844f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}
 
std::map<PipeType, Expr> AndApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (AndPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
BlockReduceMaxapi的性能公式：
  float16: (0.054 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.020 * data_size + 4.406) + 64(PIPE头开销)
*/
bool BlockReduceMaxPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.054f, 0.0f};
  param_dtype["float32"] = {0.020f, 4.406f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}
 
std::map<PipeType, Expr> BlockReduceMaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(input_shapes, data_size)) {
    Expr cur_perf;
    if (BlockReduceMaxPerf(input_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
BlockReduceMinapi的性能公式：
  float16: (0.054 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.020 * data_size + 4.427) + 64(PIPE头开销)
*/
bool BlockReduceMinPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.054f, 0.0f};
  param_dtype["float32"] = {0.020f, 4.427f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}
 
std::map<PipeType, Expr> BlockReduceMinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(input_shapes, data_size)) {
    Expr cur_perf;
    if (BlockReduceMinPerf(input_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}


/*
Castapi的性能公式：
  fp16touint8: (0.008 * data_size + 31.164) + 64(PIPE头开销)
  fp16tofp32: (0.015 * data_size + 50.183) + 64(PIPE头开销)
  fp32tofp16: (0.009 * data_size + 24.247) + 64(PIPE头开销)
*/
bool CastPerf(const std::string &input_dtype, const std::string &output_dtype, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  if (input_dtype == output_dtype) {
    res = ge::sym::kSymbolZero;
    return true;
  }
  std::string cast_type = input_dtype + "to" + output_dtype;
  param_dtype["float16tofloat32"] = {0.015f, 50.183f};
  param_dtype["float32tofloat16"] = {0.009f, 24.247f};
  param_dtype["float16touint8"] = {0.008f, 31.164f};
  return LinearFunc(param_dtype, cast_type, data_size, res);
}

std::map<PipeType, Expr> CastApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CastPerf(input_shapes[0].data_type, output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
CompareScalarEQapi的性能公式：
  float16: (0.008 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.014 * data_size + 0.0) + 64(PIPE头开销)
*/
bool CompareScalarEQPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 0.0f};
  param_dtype["float32"] = {0.014f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarEQApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CompareScalarEQPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
CompareScalarGEapi的性能公式：
  float16: (0.007 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.014 * data_size + 0.0) + 64(PIPE头开销)
*/
bool CompareScalarGEPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 0.0f};
  param_dtype["float32"] = {0.014f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarGEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CompareScalarGEPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
CompareScalarGTapi的性能公式：
  float16: (0.008 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.015 * data_size + 0.0) + 64(PIPE头开销)
*/
bool CompareScalarGTPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 0.0f};
  param_dtype["float32"] = {0.015f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarGTApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CompareScalarGTPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
CompareScalarLEapi的性能公式：
  float16: (0.008 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.015 * data_size + 0.0) + 64(PIPE头开销)
*/
bool CompareScalarLEPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 0.0f};
  param_dtype["float32"] = {0.015f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarLEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CompareScalarLEPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
CompareScalarNEapi的性能公式：
  float16: (0.008 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.015 * data_size + 0.0) + 64(PIPE头开销)
*/
bool CompareScalarNEPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 0.0f};
  param_dtype["float32"] = {0.015f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarNEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CompareScalarNEPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Divapi的性能公式：
  float16: (0.046 * data_size + 26.516) + 64(PIPE头开销)
  float32: (0.045 * data_size + 27.648) + 64(PIPE头开销)
*/
bool DivPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.046f, 26.516f};
  param_dtype["float32"] = {0.045f, 27.648f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> DivApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (DivPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Duplicateapi的性能公式：
  float16: (0.007 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.015 * data_size + 0.0) + 64(PIPE头开销)
*/
bool DuplicatePerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 0.0f};
  param_dtype["float32"] = {0.015f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> DuplicateApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (DuplicatePerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Erfapi的性能公式：
  float16: (0.698 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.601 * data_size + 0.0) + 64(PIPE头开销)
*/
bool ErfPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.698f, 0.0f};
  param_dtype["float32"] = {0.601f, 0.0f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ErfApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (ErfPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Expapi的性能公式：
  float16: (0.031 * data_size + 2.936) + 64(PIPE头开销)
  float32: (0.031 * data_size + 6.328) + 64(PIPE头开销)
*/
bool ExpPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.031f, 2.936f};
  param_dtype["float32"] = {0.031f, 6.328f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ExpApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (ExpPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Maxsapi的性能公式：
  float16: (0.007 * data_size + 18.905) + 64(PIPE头开销)
  float32: (0.014 * data_size + 19.688) + 64(PIPE头开销)
*/
bool MaxsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 18.905f};
  param_dtype["float32"] = {0.014f, 19.688f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MaxsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (MaxsPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Maxapi的性能公式：
  float16: (0.011 * data_size + 38.256) + 64(PIPE头开销)
  float32: (0.022 * data_size + 41.048) + 64(PIPE头开销)
*/
bool MaxPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.011f, 38.256f};
  param_dtype["float32"] = {0.022f, 41.048f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (MaxPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Minsapi的性能公式：
  float16: (0.007 * data_size + 20.175) + 64(PIPE头开销)
  float32: (0.014 * data_size + 19.740) + 64(PIPE头开销)
*/
bool MinsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 20.175f};
  param_dtype["float32"] = {0.014f, 19.740f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MinsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (MinsPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Minapi的性能公式：
  float16: (0.011 * data_size + 38.233) + 64(PIPE头开销)
  float32: (0.022 * data_size + 40.881) + 64(PIPE头开销)
*/
bool MinPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.011f, 38.233f};
  param_dtype["float32"] = {0.022f, 40.881f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (MinPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Mulsapi的性能公式：
  float16: (0.007 * data_size + 21.893) + 64(PIPE头开销)
  float32: (0.014 * data_size + 22.186) + 64(PIPE头开销)
*/
bool MulsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 21.893f};
  param_dtype["float32"] = {0.014f, 22.186f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MulsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (MulsPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Mulapi的性能公式：
  float16: (0.011 * data_size + 44.428) + 64(PIPE头开销)
  float32: (0.022 * data_size + 45.539) + 64(PIPE头开销)
*/
bool MulPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.011f, 44.428f};
  param_dtype["float32"] = {0.022f, 45.539f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MulApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (MulPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Reciprocalapi的性能公式：
  float16: (0.008 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.015 * data_size + 9.909) + 64(PIPE头开销)
*/
bool ReciprocalPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 0.0f};
  param_dtype["float32"] = {0.015f, 9.909f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ReciprocalApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (ReciprocalPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Reluapi的性能公式：
  float16: (0.008 * data_size + 5.372) + 64(PIPE头开销)
  float32: (0.015 * data_size + 4.871) + 64(PIPE头开销)
*/
bool ReluPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.008f, 5.372f};
  param_dtype["float32"] = {0.015f, 4.871f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ReluApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (ReluPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Rsqrtapi的性能公式：
  float16: (0.007 * data_size + 19.556) + 64(PIPE头开销)
  float32: (0.014 * data_size + 18.356) + 64(PIPE头开销)
*/
bool RsqrtPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.007f, 19.556f};
  param_dtype["float32"] = {0.014f, 18.356f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> RsqrtApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (RsqrtPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Selectapi的性能公式：
  float16: (0.012 * data_size + 41.215) + 64(PIPE头开销)
  float32: (0.023 * data_size + 49.463) + 64(PIPE头开销)
*/
bool SelectPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.012f, 41.215f};
  param_dtype["float32"] = {0.023f, 49.463f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SelectApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (SelectPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
SetVectorMaskApi与shape无关，性能为0
*/
std::map<PipeType, Expr> SetVectorMaskApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)op_type;
  (void)input_shapes;
  (void)output_shapes;
  (void)left_space;
  return perf;
}
 
/*
Sigmoidapi的性能公式：
  float16: (0.101 * data_size + 109.242) + 64(PIPE头开销)
  float32: (0.126 * data_size + 98.248) + 64(PIPE头开销)
*/
bool SigmoidPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.101f, 109.242f};
  param_dtype["float32"] = {0.126f, 98.248f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SigmoidApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (SigmoidPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Signapi的性能公式：
  float16: (0.085 * data_size + 84.317) + 64(PIPE头开销)
  float32: (0.170 * data_size + 74.481) + 64(PIPE头开销)
*/
bool SignPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.085f, 84.317f};
  param_dtype["float32"] = {0.170f, 74.481f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SignApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (SignPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Sqrtapi的性能公式：
  float16: (0.031 * data_size + 8.931) + 64(PIPE头开销)
  float32: (0.031 * data_size + 11.542) + 64(PIPE头开销)
*/
bool SqrtPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.031f, 8.931f};
  param_dtype["float32"] = {0.031f, 11.542f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SqrtApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (SqrtPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Subapi的性能公式：
  float16: (0.011 * data_size + 45.197) + 64(PIPE头开销)
  float32: (0.021 * data_size + 45.468) + 64(PIPE头开销)
*/
bool SubPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.011f, 45.197f};
  param_dtype["float32"] = {0.021f, 45.468f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SubApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (SubPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
Tanhapi的性能公式：
  float16: (0.196 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.157 * data_size + 147.023) + 64(PIPE头开销)
*/
bool TanhPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.196f, 0.0f};
  param_dtype["float32"] = {0.157f, 147.023f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> TanhApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (TanhPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
WholeReduceMaxapi的性能公式：
  float16: (0.055 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.109 * data_size + 2.517) + 64(PIPE头开销)
*/
bool WholeReduceMaxPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.055f, 0.0f};
  param_dtype["float32"] = {0.109f, 2.517f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> WholeReduceMaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(input_shapes, data_size)) {
    Expr cur_perf;
    if (WholeReduceMaxPerf(input_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
WholeReduceMinapi的性能公式：
  float16: (0.055 * data_size + 0.0) + 64(PIPE头开销)
  float32: (0.109 * data_size + 2.516) + 64(PIPE头开销)
*/
bool WholeReduceMinPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.055f, 0.0f};
  param_dtype["float32"] = {0.109f, 2.516f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> WholeReduceMinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(input_shapes, data_size)) {
    Expr cur_perf;
    if (WholeReduceMinPerf(input_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}
 
/*
WholeReduceSumapi的性能公式：
  float16: (0.055 * data_size + 12.318) + 64(PIPE头开销)
  float32: (0.109 * data_size + 14.505) + 64(PIPE头开销)
*/
bool WholeReduceSumPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.055f, 12.318f};
  param_dtype["float32"] = {0.109f, 14.505f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> WholeReduceSumApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.size() == 0U) {
    return perf;
  }
  if (GetDatasize(input_shapes, data_size)) {
    Expr cur_perf;
    if (WholeReduceSumPerf(input_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

bool BroadcastOuter(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    Expr &res) {
  (void)input_dims;
  Expr perf;
  Expr dim_product = accumulate(output_dims.begin() + 1, output_dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  if (AddPerf(data_type, dim_product, perf)) {
    res = output_dims[0] * perf;
    return true;
  }
  return false;
}

bool BroadcastInner(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    Expr &res) {
  (void)input_dims;
  Expr perf;
  if (DuplicatePerf(data_type, output_dims[1], perf)) {
    res = output_dims[0] * perf;
    return true;
  }
  return false;
}

bool BroadcastMiddle(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    Expr &res) {
  (void)input_dims;
  Expr perf;
  if (AddsPerf(data_type, output_dims[2], perf)) {
    res = output_dims[0] * output_dims[1] * perf;
    return true;
  }
  return false;
}

bool BroadcastBoth(const std::string &data_type, const std::vector<Expr> &input_dims,
                  const std::vector<Expr> &output_dims,
                  Expr &res) {
  (void)input_dims;
  Expr op_perf1;
  Expr op_perf2;
  if (DuplicatePerf(data_type, output_dims[1], op_perf1) && AddsPerf(data_type, output_dims[1], op_perf2)) {
    res = op_perf1 + output_dims[0] * op_perf2;
    return true;
  }
  return false;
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
  (void)left_space;
  uint32_t valid_dims_size = 2U;
  Expr cur_perf;
  std::map<PipeType, Expr> perf;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  auto input_dims = input_shapes[0].dims;
  auto output_dims = output_shapes[0].dims;
  if (input_dims.size() != 2U && input_dims.size() != 3U) {
    return perf;
  }
  if (input_dims[0] == 1 && input_dims[1] == output_dims[1]) {
    if (BroadcastOuter(input_shapes[0].data_type, input_dims, output_dims, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  } else if (input_dims[0] == output_dims[0] && input_dims[1] == 1) {
    if (input_dims.size() == valid_dims_size) {
      if (BroadcastInner(input_shapes[0].data_type, input_dims, output_dims, cur_perf)) {
        perf[GetPipeType(op_type)] = cur_perf;
      }
    } else {
      if (BroadcastMiddle(input_shapes[0].data_type, input_dims, output_dims, cur_perf)) {
        perf[GetPipeType(op_type)] = cur_perf;
      }
    }
  } else if (input_dims.size() == valid_dims_size && output_dims.size() == valid_dims_size && input_dims[0] == 1 && input_dims[1] == 1) {
    if (BroadcastBoth(input_shapes[0].data_type, input_dims, output_dims, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  } else {
    // TTODO:缺省值,需要补充
    return perf;
  }
  return perf;
}

/*
LogicalAndapi的性能公式：
  float16：1个Cast(halftouint8_t)搭配1个Mul
  float32: 1个Cast(halftouint8_t)搭配1个Mul搭配2个Cast(fp32tofp16)
*/
std::map<PipeType, Expr> LogicalAndApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  Expr data_size;
  Expr buf_size = CreateExpr(8192);
  Expr max_repeat_size = ge::sym::Min(buf_size / CreateExpr(256), CreateExpr(255)) * CreateExpr(128);
  if (GetDatasize(output_shapes, data_size)) {
    Expr cast_perf1;
    Expr cast_perf2;
    Expr cast_perf3;
    Expr cast_perf4;
    Expr mul_perf1;
    Expr mul_perf2;
    Expr cycle_num = data_size / max_repeat_size;
    if (CastPerf(output_shapes[0].data_type, "float16", max_repeat_size, cast_perf1) &&
        CastPerf("float16", "uint8", max_repeat_size, cast_perf2) &&
        CastPerf(output_shapes[0].data_type, "float16", data_size - cycle_num * max_repeat_size, cast_perf3) &&
        CastPerf("float16", "uint8", data_size - cycle_num * max_repeat_size, cast_perf4) &&
        MulPerf("float16", max_repeat_size, mul_perf1) &&
        MulPerf("float16", data_size - cycle_num * max_repeat_size, mul_perf2)) {
      perf[GetPipeType(op_type)] = CreateExpr(2) * cycle_num * cast_perf1 +
        cycle_num * mul_perf1 + cycle_num * cast_perf2 +
        CreateExpr(2) * cast_perf3 + mul_perf2 + cast_perf4;
    }
  }
  return perf;
}

/*
LogicalOrapi的性能公式：
  float16：1个Cast(halftouint8_t)搭配1个Max
  float32: 1个Cast(halftouint8_t)搭配1个Max搭配2个Cast(fp32tofp16)
*/
std::map<PipeType, Expr> LogicalOrApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  Expr data_size;
  Expr buf_size = CreateExpr(8192);
  Expr max_repeat_size = ge::sym::Min(buf_size / CreateExpr(256), CreateExpr(255)) * CreateExpr(128);
  if (GetDatasize(output_shapes, data_size)) {
    Expr cast_perf1;
    Expr cast_perf2;
    Expr cast_perf3;
    Expr cast_perf4;
    Expr max_perf1;
    Expr max_perf2;
    Expr cycle_num = data_size / max_repeat_size;
    if (CastPerf(output_shapes[0].data_type, "float16", max_repeat_size, cast_perf1) &&
        CastPerf("float16", "uint8", max_repeat_size, cast_perf2) &&
        CastPerf(output_shapes[0].data_type, "float16", data_size - cycle_num * max_repeat_size, cast_perf3) &&
        CastPerf("float16", "uint8", data_size - cycle_num * max_repeat_size, cast_perf4) &&
        MaxPerf("float16", max_repeat_size, max_perf1) &&
        MaxPerf("float16", data_size - cycle_num * max_repeat_size, max_perf2)) {
      perf[GetPipeType(op_type)] = CreateExpr(2) * cycle_num * cast_perf1 +
        cycle_num * max_perf1 + cycle_num * cast_perf2 +
        CreateExpr(2) * cast_perf3 + max_perf2 + cast_perf4;
    }
  }
  return perf;
}

/*
LogicalNotapi的性能公式：
  比较复杂，按顺序执行Abs、Min、Sub、Abs算子
*/
std::map<PipeType, Expr> LogicalNotApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (input_shapes.size() == 0U) {
    return perf;
  }
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min((CreateExpr(8160)) / CreateExpr(256), CreateExpr(255)) * CreateExpr(128);
  if (GetDatasize(output_shapes, data_size)) {
    if (output_shapes[0].data_type == "float32") {
      return perf;
    }
    Expr duplicate_perf;
    Expr abs_perf1;
    Expr min_perf1;
    Expr sub_perf1;
    Expr abs_perf2;
    Expr min_perf2;
    Expr sub_perf2;
    Expr cycle_num = data_size / max_repeat_size;
    if (DuplicatePerf("float16", CreateExpr(16), duplicate_perf) &&
        AbsPerf("float16", max_repeat_size, abs_perf1) &&
        MinPerf("float16", max_repeat_size, min_perf1) &&
        SubPerf("float16", max_repeat_size, sub_perf1) &&
        AbsPerf("float16", data_size - cycle_num * max_repeat_size, abs_perf2) &&
        MinPerf("float16", data_size - cycle_num * max_repeat_size, min_perf2) &&
        SubPerf("float16", data_size - cycle_num * max_repeat_size, sub_perf2)) {
      perf[GetPipeType(op_type)] = duplicate_perf + CreateExpr(2) * cycle_num * abs_perf1 +
        cycle_num * min_perf1 + cycle_num * sub_perf1 +
        CreateExpr(2) * abs_perf2 + min_perf2 + sub_perf2;
    }
  }
  return perf;
}

/*
ReduceMaxapi的性能公式：
  比较复杂，目前先实现AR形式且isReuseSource=false的场景
  建模时根据尾轴>32B且<256B的分支建模
*/
bool ReduceMaxPerf(const std::vector<TensorShapeInfo> &input_shapes, Expr &res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  if (dims.size() != 2U) {
    return false;
  }
  auto it = datasize_map.find(input_shapes[0].data_type);
  if (it == datasize_map.end()) {
    return false;
  }
  Expr adds_perf;
  Expr max_perf1;
  Expr max_perf2;
  Expr max_perf3;
  Expr blockreducemax_perf;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr first_repeat = first / CreateExpr(255);
  Expr repeat_tail = first - first_repeat * CreateExpr(255);
  Expr ele_per_blk = CreateExpr(32 / it->second);
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  if (AddsPerf(data_type, first * ele_per_blk, adds_perf) && 
      MaxPerf(data_type, first * ele_per_blk, max_perf1) &&
      MaxPerf(data_type, CreateExpr(255), max_perf2) &&
      MaxPerf(data_type, repeat_tail, max_perf3) && 
      BlockReduceMaxPerf(data_type, first * ele_per_blk, blockreducemax_perf)) {
    res = adds_perf + blk_count * max_perf1 +
        blk_pad * first_repeat * max_perf2 + blk_pad * max_perf3 +
        blockreducemax_perf;
    return true;
  }
  return false;
}

std::map<PipeType, Expr> ReduceMaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  Expr res_perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (ReduceMaxPerf(input_shapes, res_perf)) {
    perf[GetPipeType(op_type)] = res_perf;
  }
  return perf;
}

/*
ReduceMinapi的性能公式：
  比较复杂，目前先实现AR形式且isReuseSource=false的场景
  建模时根据尾轴>32B且<256B的分支建模
*/
bool ReduceMinPerf(const std::vector<TensorShapeInfo> &input_shapes, Expr &res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  if (dims.size() != 2U) {
    return false;
  }
  auto it = datasize_map.find(input_shapes[0].data_type);
  if (it == datasize_map.end()) {
    return false;
  }
  Expr adds_perf;
  Expr min_perf1;
  Expr min_perf2;
  Expr min_perf3;
  Expr blockreducemin_perf;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr first_repeat = first / CreateExpr(255);
  Expr repeat_tail = first - first_repeat * CreateExpr(255);
  Expr ele_per_blk = CreateExpr(32 / it->second);
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  if (AddsPerf(data_type, first * ele_per_blk, adds_perf) && 
      MinPerf(data_type, first * ele_per_blk, min_perf1) &&
      MinPerf(data_type, CreateExpr(255), min_perf2) &&
      MinPerf(data_type, repeat_tail, min_perf3) && 
      BlockReduceMinPerf(data_type, first * ele_per_blk, blockreducemin_perf)) {
    res = adds_perf + blk_count * min_perf1 + blk_pad * first_repeat * min_perf2 + 
        blk_pad * min_perf3 + blockreducemin_perf;
    return true;
  }
  return false;
}

std::map<PipeType, Expr> ReduceMinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  Expr res_perf;
  if (ReduceMinPerf(input_shapes, res_perf)) {
    perf[GetPipeType(op_type)] = res_perf;
  }
  return perf;
}

/*
  ReduceAllapi的性能公式：
*/
std::map<PipeType, Expr> ReduceAllApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type != "uint8") {
    Expr res_perf;
    if (ReduceMinPerf(input_shapes, res_perf)) {
      perf[GetPipeType(op_type)] = res_perf;
    }
  }
  return perf;
}

/*
  ReduceAnyapi的性能公式：
*/
std::map<PipeType, Expr> ReduceAnyApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  if (input_shapes[0].data_type != "uint8") {
    Expr res_perf;
    if (ReduceMaxPerf(input_shapes, res_perf)) {
      perf[GetPipeType(op_type)] = res_perf;
    }
  }
  return perf;
}

/*
ReduceSumapi的性能公式：
  比较复杂，目前先实现RA形式且isReuseSource=false的场景
  ReduceSum在计算时会触发log2(first)次Add操作，由于目前symengine不支持，因此不建模
  这会导致计算出的cycle数偏小(差不多少log2(first/2)*40cycle)
*/
bool ReduceSumPerf(const std::vector<TensorShapeInfo> &input_shapes, Expr &res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  if (dims.size() != 2U) {
    return false;
  }
  auto it = datasize_map.find(input_shapes[0].data_type);
  if (it == datasize_map.end()) {
    return false;
  }
  Expr adds_perf1;
  Expr adds_perf2;
  Expr add_perf1;
  Expr add_perf2;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr split_k = (first / CreateExpr(2)) * CreateExpr(2);
  Expr tail = first - split_k;
  Expr ele_per_blk = CreateExpr(32 / it->second);
  Expr tail_pad = ge::sym::Ceiling(tail / (tail + CreateExpr(1)));
  Expr pad_last = ge::sym::Ceiling(last / ele_per_blk) * ele_per_blk;
  if (AddsPerf(data_type, split_k * pad_last, adds_perf1) && 
      AddPerf(data_type, tail * pad_last, add_perf1) &&
      AddPerf(data_type, (CreateExpr(2) * split_k - CreateExpr(2)) * pad_last, add_perf2) && 
      AddsPerf(data_type, last, adds_perf2)) {
    res = tail_pad * adds_perf1 + tail_pad * add_perf1 +
          add_perf2 + adds_perf2;
    return true;
  }
  return false;
}

std::map<PipeType, Expr> ReduceSumApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  Expr res_perf;
  if (ReduceSumPerf(input_shapes, res_perf)) {
    perf[GetPipeType(op_type)] = res_perf;
  }
  return perf;
}

/*
ReduceProdapi的性能公式：
  比较复杂，目前先实现RA形式且isReuseSource=false的场景
  ReduceProd在计算时会触发log2(first)次Mul操作，由于目前symengine不支持，因此不建模
  这会导致计算出的cycle数偏小(差不多少log2(first/2)*40cycle)
*/
bool ReduceProdPerf(const std::vector<TensorShapeInfo> &input_shapes, Expr &res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  if (dims.size() != 2U) {
    return false;
  }
  auto it = datasize_map.find(input_shapes[0].data_type);
  if (it == datasize_map.end()) {
    return false;
  }
  Expr adds_perf1;
  Expr adds_perf2;
  Expr mul_perf1;
  Expr mul_perf2;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr tmpBuf = CreateExpr(8192);
  Expr split_k = (first / CreateExpr(2)) * CreateExpr(2);
  Expr remain = first - split_k;
  Expr remain_pad = ge::sym::Ceiling(remain / (remain + CreateExpr(1)));
  Expr ele_per_blk = CreateExpr(32 / it->second);
  Expr pad_last = ge::sym::Ceiling(last / ele_per_blk) * ele_per_blk;
  if (AddsPerf(data_type, pad_last * split_k, adds_perf1) && 
      MulPerf(data_type, pad_last * remain, mul_perf1) &&
      MulPerf(data_type, (CreateExpr(2) * split_k - CreateExpr(2)) * pad_last, mul_perf2) && 
      AddsPerf(data_type, last, adds_perf2)) {
    res = remain_pad * adds_perf1 + remain_pad * mul_perf1 +
          mul_perf2 + adds_perf2;
    return true;
  }
  return false;
}

std::map<PipeType, Expr> ReduceProdApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  Expr res_perf;
  if (ReduceProdPerf(input_shapes, res_perf)) {
    perf[GetPipeType(op_type)] = res_perf;
  }
  return perf;
}

std::map<PipeType, Expr> ReduceMeanApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  if (output_shapes.size() == 0U || input_shapes.size() == 0U) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  if (dims.size() != 2U) {
    return perf;
  }
  Expr reduce_perf;
  Expr muls_perf;
  if (ReduceSumPerf(input_shapes, reduce_perf) && MulsPerf(input_shapes[0].data_type, dims[1], muls_perf)) {
    perf[GetPipeType(op_type)] = reduce_perf + muls_perf;
  }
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
REGISTER_EVAL_FUNC(kComputeVector, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kComputeCube, CubeCompute, PipeType::AICORE_CUBE);
REGISTER_EVAL_FUNC(kAbs, AbsApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kAdds, AddsApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kAdd, AddApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kAnd, AndApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kBlockReduceMax, BlockReduceMaxApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kBlockReduceMin, BlockReduceMinApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kBroadcast, BroadcastApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCast, CastApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCompareScalarEQ, CompareScalarEQApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCompareScalarGE, CompareScalarGEApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCompareScalarGT, CompareScalarGTApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCompareScalarLE, CompareScalarLEApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCompareScalarNE, CompareScalarNEApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kDiv, DivApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kDuplicate, DuplicateApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kErf, ErfApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kExp, ExpApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kLogicalAnd, LogicalAndApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kLogicalOr, LogicalOrApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kLogicalNot, LogicalNotApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMaximum, MaxApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMaxs, MaxsApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMax, WholeReduceMaxApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMinimum, MinApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMins, MinsApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMin, WholeReduceMinApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMuls, MulsApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMul, MulApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kNeg, MulsApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReciprocal, ReciprocalApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kRelu, ReluApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceAll, ReduceAllApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceAny, ReduceAnyApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceMax, ReduceMaxApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceMean, ReduceMeanApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceMin, ReduceMinApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceSum, ReduceSumApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduceProd, ReduceProdApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kRsqrt, RsqrtApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSetVectorMask, SetVectorMaskApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSelect, SelectApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSigmoid, SigmoidApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSign, SignApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSqrt, SqrtApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSub, SubApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kSum, WholeReduceSumApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kTanh, TanhApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kWholeReduceMax, WholeReduceMaxApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kWholeReduceMin, WholeReduceMinApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kWholeReduceSum, WholeReduceSumApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kZerosLike, DuplicateApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kWhere, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kConstant, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kReduction, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kStoreReduce, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kToType, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kFlashSoftmax, SoftmaxFlashV2, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kDropOut, DropoutCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kMatMul, MatmulCompute, PipeType::AIC_MTE2);
REGISTER_EVAL_FUNC(kCalcMean, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCalcRstd, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCalcY, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCalcMeanSlice, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCalcRstdSlice, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kVFWelfordPart1Update, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kVFWelfordPart1Finalize, VectorCompute, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kVFCalcYWelford, VectorCompute, PipeType::AIV_VEC);

REGISTER_EVAL_FUNC(kUnitMTE1, DefaultApi, PipeType::AICORE_MTE1);
REGISTER_EVAL_FUNC(kUnitMTE2, DefaultApi, PipeType::AICORE_MTE2);
REGISTER_EVAL_FUNC(kUnitMTE3, DefaultApi, PipeType::AICORE_MTE3);
REGISTER_EVAL_FUNC(kUnitVector, DefaultApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kUnitCube, DefaultApi, PipeType::AICORE_CUBE);
} // namespace att


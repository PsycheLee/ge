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
static const std::string kBrcb = "Brcb";
static const std::string kBlockReduceMax = "BlockReduceMax";
static const std::string kBlockReduceMin = "BlockReduceMin";
static const std::string kCast = "Cast";
static const std::string kCopyUbtoUb = "CopyUbtoUb";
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
static const std::string kOr = "Or";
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

static const std::map<std::string, Expr> kBlkEleMap = {
  {"float16", CreateExpr(16)},
  {"float32", CreateExpr(8)},
  {"uint16", CreateExpr(16)},
};

const std::map<std::string, Expr> kBrcbRepeatMap = {
  {"float16", CreateExpr(254U)},
  {"float32", CreateExpr(255U)},
};

const auto kNd2NzStartCost = CreateExpr(210U);
const auto kMte1StartCost = CreateExpr(26U);
const auto kHeadCost = CreateExpr(4U);
const auto kInitA = CreateExpr(1U);
const auto kInitB = CreateExpr(1U);
const auto kTempBufSize = CreateExpr(8192U);
const auto kBrcbSize = CreateExpr(8U);
const auto kMaxRepeatTime = CreateExpr(255U);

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
  if (input_shapes.empty() || output_shapes.empty()) {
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
  if (dims.empty()) {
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
  if (input_shapes.empty() || output_shapes.empty()) {
    return perf;
  }
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.empty()) {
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
  if (input_shapes.empty() || output_shapes.empty()) {
    return perf;
  }
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.empty()) {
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
  if (input_shapes.size() < 2U || output_shapes.empty()) {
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
  if (input_shapes.empty() || output_shapes.empty()) {
    return perf;
  }
  auto dims = input_shapes[0].dims.size() >= output_shapes[0].dims.size() ?
              input_shapes[0].dims : output_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size > output_shapes[0].data_type_size ?
                        input_shapes[0].data_type_size : output_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.empty()) {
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
  if (input_shapes.size() < 2U || output_shapes.empty()) {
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
  if (input_shapes.empty()) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.empty()) {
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
  if (input_shapes.empty()) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  if (dims.empty()) {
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
  if (output_shapes.empty() || input_shapes.empty()) {
    return perf;
  }
  auto dims = output_shapes[0].dims;
  if (dims.empty()) {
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
  if (input_shapes.empty()) {
    return perf;
  }
  auto dims = input_shapes[0].dims;
  if (dims.empty()) {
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
  if (shapes.empty()) {
    return false;
  }
  auto dims = shapes[0].dims;
  if (dims.empty()) {
    return false;
  }
  dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  return true;
}

/*
Absapi的性能公式：
  float16: (0.0077 * data_size + 20.0153) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0147 * data_size + 20.0592) * 调用次数 + 37.37(PIPE头开销)
*/
bool AbsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0077f, 20.0153f};
  param_dtype["float32"] = {0.0147f, 20.0592f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AbsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0071 * data_size + 22.0938) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0141 * data_size + 22.0936) * 调用次数 + 37.37(PIPE头开销)
*/
bool AddsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0071f, 22.0938f};
  param_dtype["float32"] = {0.0141f, 22.0936f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AddsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0103 * data_size + 22.2173) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0206 * data_size + 23.2225) * 调用次数 + 37.37(PIPE头开销)
*/
bool AddPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0103f, 22.2173f};
  param_dtype["float32"] = {0.0206f, 23.2225f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AddApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0107 * data_size + 17.1393) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0112 * data_size + 17.5611) * 调用次数 + 37.37(PIPE头开销)
*/
bool AndPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0107f, 17.1393f};
  param_dtype["float32"] = {0.0112f, 17.5611f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> AndApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0547 * data_size + 18.0042) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0198 * data_size + 16.7401) * 调用次数 + 37.37(PIPE头开销)
*/
bool BlockReduceMaxPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0547f, 18.0042f};
  param_dtype["float32"] = {0.0198f, 16.7401f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> BlockReduceMaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.empty()) {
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
  float16: (0.0547 * data_size + 18.0092) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0198 * data_size + 16.7413) * 调用次数 + 37.37(PIPE头开销)
*/
bool BlockReduceMinPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0547f, 18.0092f};
  param_dtype["float32"] = {0.0198f, 16.7413f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> BlockReduceMinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.empty()) {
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
Brcbapi的性能公式：
  float16: (0.0074 * data_size + 13.0572) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0146 * data_size + 13.0732) * 调用次数 + 37.37(PIPE头开销)
*/
bool BrcbPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0074f, 13.0572f};
  param_dtype["float32"] = {0.0146f, 13.0732f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> BrcbApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.empty()) {
    return perf;
  }
  if (GetDatasize(input_shapes, data_size)) {
    Expr cur_perf;
    if (BrcbPerf(input_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
Castapi的性能公式：
  fp16touint8: (0.0083 * data_size + 19.9408) * 调用次数 + 37.37(PIPE头开销)
  fp16tofp32: (0.0147 * data_size + 20.1204) * 调用次数 + 37.37(PIPE头开销)
  fp32tofp16: (0.0087 * data_size + 20.4393) * 调用次数 + 37.37(PIPE头开销)
*/
bool CastPerf(const std::string &input_dtype, const std::string &output_dtype, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  if (input_dtype == output_dtype) {
    res = ge::sym::kSymbolZero;
    return true;
  }
  std::string cast_type = input_dtype + "to" + output_dtype;
  param_dtype["float16tofloat32"] = {0.0147f, 20.1204f};
  param_dtype["float32tofloat16"] = {0.0087f, 20.4393f};
  param_dtype["float16touint8"] = {0.0083f, 19.9408f};
  return LinearFunc(param_dtype, cast_type, data_size, res);
}

std::map<PipeType, Expr> CastApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
CopyUbtoUbapi的性能公式：
  fp16: (0.0076 * data_size + 11.6372) * 调用次数 + 37.37(PIPE头开销)
  fp32: (0.0152 * data_size + 11.6372) * 调用次数 + 37.37(PIPE头开销)
*/
bool CopyUbtoUbPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0076f, 11.6372f};
  param_dtype["float32"] = {0.0152f, 11.6372f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CopyUbtoUbApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (CopyUbtoUbPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
CompareScalarEQapi的性能公式：
  float16: (0.0084 * data_size + 21.9204) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0160 * data_size + 21.9749) * 调用次数 + 37.37(PIPE头开销)
*/
bool CompareScalarEQPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0084f, 21.9204f};
  param_dtype["float32"] = {0.0160f, 21.9749f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarEQApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0086 * data_size + 21.9025) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0161 * data_size + 21.9643) * 调用次数 + 37.37(PIPE头开销)
*/
bool CompareScalarGEPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0086f, 21.9025f};
  param_dtype["float32"] = {0.0161f, 21.9643f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarGEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0084 * data_size + 21.9200) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0160 * data_size + 21.9712) * 调用次数 + 37.37(PIPE头开销)
*/
bool CompareScalarGTPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0084f, 21.9200f};
  param_dtype["float32"] = {0.0160f, 21.9712f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarGTApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0084 * data_size + 21.9210) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0161 * data_size + 21.9722) * 调用次数 + 37.37(PIPE头开销)
*/
bool CompareScalarLEPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0084f, 21.9210f};
  param_dtype["float32"] = {0.0161f, 21.9722f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarLEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0084 * data_size + 21.9114) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0161 * data_size + 22.9690) * 调用次数 + 37.37(PIPE头开销)
*/
bool CompareScalarNEPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0084f, 21.9114f};
  param_dtype["float32"] = {0.0161f, 22.9690f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> CompareScalarNEApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0460 * data_size + 29.1233) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0454 * data_size + 29.0892) * 调用次数 + 37.37(PIPE头开销)
*/
bool DivPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0460f, 29.1233f};
  param_dtype["float32"] = {0.0454f, 29.0892f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> DivApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0078 * data_size + 16.9993) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0156 * data_size + 16.9965) * 调用次数 + 37.37(PIPE头开销)
*/
bool DuplicatePerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0078f, 16.9993f};
  param_dtype["float32"] = {0.0156f, 16.9965f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> DuplicateApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  注意：Erf为高阶api，可以被视作为多个mins,maxs,mul,adds,muls算子的组合
  float16: (0.6996 * data_size + 478.4175) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.6038 * data_size + 458.2933) * 调用次数 + 37.37(PIPE头开销)
*/
bool ErfPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.6996f, 478.4175f};
  param_dtype["float32"] = {0.6038f, 458.2933f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ErfApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0311 * data_size + 28.0144) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0307 * data_size + 28.0376) * 调用次数 + 37.37(PIPE头开销)
*/
bool ExpPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0311f, 28.0144f};
  param_dtype["float32"] = {0.0307f, 28.0376f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ExpApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0071 * data_size + 20.0912) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0141 * data_size + 20.0887) * 调用次数 + 37.37(PIPE头开销)
*/
bool MaxsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0071f, 20.0912f};
  param_dtype["float32"] = {0.0141f, 20.0887f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MaxsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0111 * data_size + 20.1200) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0215 * data_size + 20.1333) * 调用次数 + 37.37(PIPE头开销)
*/
bool MaxPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0111f, 20.1200f};
  param_dtype["float32"] = {0.0215f, 20.1333f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0071 * data_size + 20.0896) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0142 * data_size + 20.0876) * 调用次数 + 37.37(PIPE头开销)
*/
bool MinsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0071f, 20.0896f};
  param_dtype["float32"] = {0.0142f, 20.0876f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MinsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0111 * data_size + 20.1104) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0215 * data_size + 20.1271) * 调用次数 + 37.37(PIPE头开销)
*/
bool MinPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0111f, 20.1104f};
  param_dtype["float32"] = {0.0215f, 20.1271f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0071 * data_size + 23.1006) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0142 * data_size + 23.0966) * 调用次数 + 37.37(PIPE头开销)
*/
bool MulsPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0071f, 23.1006f};
  param_dtype["float32"] = {0.0142f, 23.0966f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MulsApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0110 * data_size + 23.1243) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0206 * data_size + 23.2291) * 调用次数 + 37.37(PIPE头开销)
*/
bool MulPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0110f, 23.1243f};
  param_dtype["float32"] = {0.0206f, 23.2291f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> MulApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
Orapi的性能公式：
  uint16: (0.0132 * data_size + 12.4018) * 调用次数 + 37.37(PIPE头开销)
*/
bool OrPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["uint16"] = {0.0132f, 12.4018f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> OrApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
    return perf;
  }
  if (GetDatasize(output_shapes, data_size)) {
    Expr cur_perf;
    if (OrPerf(output_shapes[0].data_type, data_size, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  }
  return perf;
}

/*
Reciprocalapi的性能公式：
  float16: (0.0078 * data_size + 21.0076) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0146 * data_size + 21.0639) * 调用次数 + 37.37(PIPE头开销)
*/
bool ReciprocalPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0078f, 21.0076f};
  param_dtype["float32"] = {0.0146f, 21.0639f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ReciprocalApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0077 * data_size + 20.0173) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0154 * data_size + 20.0189) * 调用次数 + 37.37(PIPE头开销)
*/
bool ReluPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0077f, 20.0173f};
  param_dtype["float32"] = {0.0154f, 20.0189f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> ReluApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0071 * data_size + 21.0970) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0143 * data_size + 21.0979) * 调用次数 + 37.37(PIPE头开销)
*/
bool RsqrtPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0071f, 21.0970f};
  param_dtype["float32"] = {0.0143f, 21.0979f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> RsqrtApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0118 * data_size + 45.9656) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0229 * data_size + 43.9906) * 调用次数 + 37.37(PIPE头开销)
*/
bool SelectPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0118f, 45.9656f};
  param_dtype["float32"] = {0.0229f, 43.9906f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SelectApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  Sigmoid是一个高阶公式，本质上调用了多次Muls,Exp,Adds,Duplicate,Div
  float16: (0.1011 * data_size + 116.0436) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1256 * data_size + 115.9747) * 调用次数 + 37.37(PIPE头开销)
*/
bool SigmoidPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.1011f, 116.0436f};
  param_dtype["float32"] = {0.1256f, 115.9747f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SigmoidApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  调用了muls, abs, adds, div四个基础算子
  float16: (0.0855 * data_size + 119.0821) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1701 * data_size + 119.0656) * 调用次数 + 37.37(PIPE头开销)
*/
bool SignPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0855f, 119.0821f};
  param_dtype["float32"] = {0.1701f, 119.0656f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SignApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0312 * data_size + 29.0056) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0313 * data_size + 28.9961) * 调用次数 + 37.37(PIPE头开销)
*/
bool SqrtPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0312f, 29.0056f};
  param_dtype["float32"] = {0.0313f, 28.9961f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SqrtApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0107 * data_size + 22.1226) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0213 * data_size + 22.1254) * 调用次数 + 37.37(PIPE头开销)
*/
bool SubPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0107f, 22.1226f};
  param_dtype["float32"] = {0.0213f, 22.1254f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> SubApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  高阶api，half额外包含两个Cast算子，包含mins,maxs,muls,exp,两次adds, 一次div
  float16: (0.1976 * data_size + 181.6919) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1570 * data_size + 153.9298) * 调用次数 + 37.37(PIPE头开销)
*/
bool TanhPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.1976f, 181.6919f};
  param_dtype["float32"] = {0.1570f, 153.9298f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> TanhApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (input_shapes.empty()) {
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
  float16: (0.0547 * data_size + 21.0027) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1094 * data_size + 20.0051) * 调用次数 + 37.37(PIPE头开销)
*/
bool WholeReduceMaxPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0547f, 21.0027f};
  param_dtype["float32"] = {0.1094f, 20.0051f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> WholeReduceMaxApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.empty()) {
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
  float16: (0.0547 * data_size + 21.0056) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1094 * data_size + 20.0068) * 调用次数 + 37.37(PIPE头开销)
*/
bool WholeReduceMinPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0547f, 21.0056f};
  param_dtype["float32"] = {0.1094f, 20.0068f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> WholeReduceMinApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.empty()) {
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
  float16: (0.0547 * data_size + 35.0021) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1094 * data_size + 32.0029) * 调用次数 + 37.37(PIPE头开销)
*/
bool WholeReduceSumPerf(const std::string &data_type, const Expr &data_size, Expr &res) {
  std::map<std::string, std::vector<float>> param_dtype;
  param_dtype["float16"] = {0.0547f, 35.0021f};
  param_dtype["float32"] = {0.1094f, 32.0029f};
  return LinearFunc(param_dtype, data_type, data_size, res);
}

std::map<PipeType, Expr> WholeReduceSumApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  (void)left_space;
  Expr data_size;
  if (output_shapes.empty()) {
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
  if (CopyUbtoUbPerf(data_type, dim_product, perf)) {
    res = output_dims[0] * perf;
    return true;
  }
  return false;
}

bool BrcbToOneBlockPerf(const std::string &data_type, Expr first_dim,
                        Expr last_dim, Expr &res) {
  auto iter1 = kBlkEleMap.find(data_type);
  auto iter2 = kBrcbRepeatMap.find(data_type);
  if (iter1 == kBlkEleMap.end() || iter2 == kBrcbRepeatMap.end()) {
    return false;
  }
  Expr brcb_repeat_perf;
  Expr brcb_tail_perf;
  Expr ele_per_blk = iter1->second;
  Expr ele_per_order = ele_per_blk * kBrcbSize;
  Expr brcb_max_repeat_times = iter2->second;
  Expr brcb_repeat_time = ge::sym::Ceiling(first_dim / kBrcbSize) * kBrcbSize;
  Expr brcb_cnt = brcb_repeat_time / brcb_max_repeat_times;
  Expr brcb_tail = first_dim - brcb_cnt * brcb_max_repeat_times;
  Expr brcb_pad = ge::sym::Ceiling(brcb_tail / (brcb_tail + CreateExpr(1)));
  if (BrcbPerf(data_type, brcb_max_repeat_times * ele_per_order, brcb_repeat_perf) &&
      BrcbPerf(data_type, brcb_tail, brcb_tail_perf)) {
    res = brcb_cnt * brcb_repeat_perf + brcb_pad * brcb_tail_perf;
    return true;
  }
  return false;
}

bool TwoDimBroadCastLastDimAlign220Perf(const std::string &data_type, Expr first_dim,
                                      Expr last_dim, Expr &res) {
  Expr brcb_perf;
  Expr copy_repeat_perf;
  Expr copy_tail_perf;
  Expr copy_cnt = first_dim / kMaxRepeatTime;
  Expr copy_tail = first_dim - copy_cnt * kMaxRepeatTime;
  Expr copy_pad = ge::sym::Ceiling(copy_tail / (copy_tail + CreateExpr(1)));
  if (BrcbToOneBlockPerf(data_type, first_dim, last_dim, brcb_perf) &&
      CopyUbtoUbPerf(data_type, last_dim * kMaxRepeatTime, copy_repeat_perf) &&
      CopyUbtoUbPerf(data_type, copy_tail, copy_tail_perf)) {
    res = brcb_perf + copy_cnt * copy_repeat_perf + copy_tail_perf * copy_pad;
    return true;
  }
  return false;
}

bool BroadcastInner(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    Expr &res) {
  (void)input_dims;
  auto it = kBlkEleMap.find(data_type);
  if (it == kBlkEleMap.end()) {
    return false;
  }
  Expr repeat_perf;
  Expr tail_perf;
  Expr first_dim = output_dims[0];
  Expr last_dim = output_dims[1];
  Expr one_block_ele_num = it->second;
  Expr min_tmp_buffer_size = one_block_ele_num * one_block_ele_num;
  Expr one_repeat_size = kTempBufSize / min_tmp_buffer_size * one_block_ele_num;
  Expr range_m = first_dim / one_repeat_size;
  Expr tail_m = first_dim - one_repeat_size * range_m;
  if (TwoDimBroadCastLastDimAlign220Perf(data_type, one_repeat_size, last_dim, repeat_perf) &&
      TwoDimBroadCastLastDimAlign220Perf(data_type, tail_m, last_dim, tail_perf)) {
    res = range_m * repeat_perf + tail_perf;
    return true;
  }
  return false;
}

bool BroadcastMiddle(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    Expr &res) {
  (void)input_dims;
  Expr perf;
  if (CopyUbtoUbPerf(data_type, output_dims[2], perf)) {
    res = output_dims[0] * output_dims[1] * perf;
    return true;
  }
  return false;
}

bool BroadcastBoth(const std::string &data_type, const std::vector<Expr> &input_dims,
                  const std::vector<Expr> &output_dims,
                  Expr &res) {
  (void)input_dims;
  Expr duplicate_perf;
  if (DuplicatePerf(data_type, output_dims[0] * output_dims[1], duplicate_perf)) {
    res = duplicate_perf;
    return true;
  }
  return false;
}

bool TwoDimBroadCastDimAlignPerf(const std::string &data_type, Expr first_dim,
                                Expr last_dim, Expr &res) {
  auto it = kBlkEleMap.find(data_type);
  if (it == kBlkEleMap.end()) {
    return false;
  }
  Expr or_repeat_perf;
  Expr or_tail_perf;
  Expr blk_ele_num = it->second;
  Expr blk_ele_num_uint16 = kBlkEleMap.at("uint16");
  Expr repeat_ele_num_uint16 = CreateExpr(128U);
  Expr or_cnt = first_dim / kBrcbSize;
  Expr or_tail = first_dim - or_cnt * kBrcbSize;
  Expr repeat_times = last_dim / blk_ele_num;
  Expr or_pad = ge::sym::Ceiling(or_tail / (or_tail + CreateExpr(1)));
  if (OrPerf("uint16", repeat_times * repeat_ele_num_uint16, or_repeat_perf) && 
      OrPerf("uint16", repeat_times * repeat_ele_num_uint16, or_tail_perf)) {
    res = or_cnt * or_repeat_perf + or_pad * or_tail_perf;
    return true;
  }
  return false;                                
}

bool BroadcastOuterTwoDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                          const std::vector<Expr> &output_dims,
                          Expr &res) {
  (void)input_dims;
  auto it = kBlkEleMap.find(data_type);
  if (it == kBlkEleMap.end()) {
    return false;
  }
  Expr duplicate_perf;
  Expr two_dim_broadcast_dim_perf;
  Expr first_dim = output_dims[0] * output_dims[1];
  Expr last_dim = output_dims[2];
  Expr block_ele_num = it->second;
  if (DuplicatePerf(data_type, block_ele_num, duplicate_perf) &&
      TwoDimBroadCastDimAlignPerf(data_type, first_dim, last_dim, two_dim_broadcast_dim_perf)) {
    res = duplicate_perf + two_dim_broadcast_dim_perf;
    return true;
  }
  return false;
}

bool BroadcastInnerTwoDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                          const std::vector<Expr> &output_dims,
                          Expr &res) {
  (void)input_dims;
  Expr duplicate_perf;
  if (DuplicatePerf(data_type, output_dims[1] * output_dims[2], duplicate_perf)) {
    res = output_dims[0] * duplicate_perf;
    return true;
  }
  return false;
}

bool BroadcastTwoDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    Expr &res) {
  bool ret = false;
  if (input_dims[0] == 1U && input_dims[1] == output_dims[1]) {
    ret = BroadcastOuter(data_type, input_dims, output_dims, res);
  } else if (input_dims[0] == output_dims[0] && input_dims[1] == 1U) {
    ret = BroadcastInner(data_type, input_dims, output_dims, res);
  } else if (input_dims[0] == 1U && input_dims[1] == 1U) {
    ret = BroadcastBoth(data_type, input_dims, output_dims, res);
  }
  return ret;
}

bool BroadcastThreeDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                      const std::vector<Expr> &output_dims,
                      Expr &res) {
  bool ret = false;
  if (input_dims[0] == 1U && input_dims[1] == output_dims[1]) {
    ret = BroadcastOuter(data_type, input_dims, output_dims, res);
  } else if (input_dims[0] == output_dims[0] && input_dims[1] == 1U && input_dims[2] == output_dims[2]) {
    ret = BroadcastMiddle(data_type, input_dims, output_dims, res);
  } else if (input_dims[0] == 1U && input_dims[1] == 1U) {
    ret = BroadcastOuterTwoDim(data_type, input_dims, output_dims, res);
  } else if (input_dims[1] == 1U && input_dims[2] == 1U) {
    ret = BroadcastInnerTwoDim(data_type, input_dims, output_dims, res);
  }
  return ret;
}

/*
Broadcastapi的性能公式：
1) input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = output_shapes[0].dims[1]:
  (1, B) -> (A, B)
  (1, B, C) -> (A, B, C)
  调用BroadcastFirstDim函数
  A * DataCopyApi(B * C)
2) input_shapes[0].dims[0] = output_shapes[0].dims[0] && input_shapes[0].dims[1] = 1:
  2.1) input_shapes[0].dims.size() == 2
    (A, 1) -> (A, B)
    调用TwoDimBroadCastLastDim<2,1>的函数
    首先执行tempbuf / (A / (32B * 32B) * 32B)次Align220函数：
      执行Align((A / (32B * 32B) * 32B), 8) / 255次Brcb，处理数据量为254或25
      尾块执行一次Brcb
      执行(A / (32B * 32B) * 32B)/255次Copy，处理数据为255 * B
      首轴的尾块再执行一次Copy
    再根据tempbuf / (A / (32B * 32B) * 32B)的尾块执行一次Align220
  2.2) input_shapes[0].dims.size() != 2
    (A, 1, C) -> (A, B, C)
      调用A次BroadcastFirstDim函数
      A * (B * DataCopyApi(C))
3) input_shapes[0].dims.size() == 2 && output_shapes[0].dims.size() == 2 && 
  input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = 1
    (1, 1) -> (A, B)
    DuplicateApi(A * B)
4) input_shapes[0].dims.size() == 3 && output_shapes[0].dims.size() == 3 && 
  input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = 1
    (1, 1, C) -> (A, B, C)
    调用TwoDimBroadCastFirstDim<2,0>的函数(1, C) -> (A*B,C)
      执行1次32B的duplicate
      执行A*B/8次Or指令，处理数据量为C(专用Or指令)
      执行一次余量的Or指令
5) input_shapes[0].dims.size() == 3 && input_shapes[0].dims[0] == output_shapes[0].dims[0] && 
  input_shapes[0].dims[2] = 1 && output_shapes[0].dims[2] = 1
    (A, 1, 1) -> (A, B, C)
    A * DuplicateApi(B * C)
*/
std::map<PipeType, Expr> BroadcastApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                const std::vector<TensorShapeInfo> &output_shapes,
                                const std::map<HardwareDef, Expr> &left_space) {
  (void)left_space;
  Expr cur_perf;
  std::map<PipeType, Expr> perf;
  if (output_shapes.empty() || input_shapes.empty()) {
    return perf;
  }
  auto input_dims = input_shapes[0].dims;
  auto output_dims = output_shapes[0].dims;
  if (input_dims.size() == 2U) {
    if (BroadcastTwoDim(input_shapes[0].data_type, input_dims, output_dims, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
  } else if (input_dims.size() == 3U) {
    if (BroadcastThreeDim(input_shapes[0].data_type, input_dims, output_dims, cur_perf)) {
      perf[GetPipeType(op_type)] = cur_perf;
    }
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
  if (input_shapes.empty()) {
    return perf;
  }
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min(kTempBufSize / CreateExpr(256), kMaxRepeatTime) * CreateExpr(128);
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
  if (input_shapes.empty()) {
    return perf;
  }
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min(kTempBufSize / CreateExpr(256), kMaxRepeatTime) * CreateExpr(128);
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
  if (input_shapes.empty()) {
    return perf;
  }
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min((CreateExpr(8160)) / CreateExpr(256), kMaxRepeatTime) * CreateExpr(128);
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
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  if (it == kBlkEleMap.end()) {
    return false;
  }
  Expr adds_perf;
  Expr max_perf1;
  Expr max_perf2;
  Expr max_perf3;
  Expr blockreducemax_perf;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr first_repeat = first / kMaxRepeatTime;
  Expr repeat_tail = first - first_repeat * kMaxRepeatTime;
  Expr ele_per_blk = it->second;
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  if (AddsPerf(data_type, first * ele_per_blk, adds_perf) && 
      MaxPerf(data_type, first * ele_per_blk, max_perf1) &&
      MaxPerf(data_type, kMaxRepeatTime, max_perf2) &&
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  if (it == kBlkEleMap.end()) {
    return false;
  }
  Expr adds_perf;
  Expr min_perf1;
  Expr min_perf2;
  Expr min_perf3;
  Expr blockreducemin_perf;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr first_repeat = first / kMaxRepeatTime;
  Expr repeat_tail = first - first_repeat * kMaxRepeatTime;
  Expr ele_per_blk = it->second;
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  if (AddsPerf(data_type, first * ele_per_blk, adds_perf) && 
      MinPerf(data_type, first * ele_per_blk, min_perf1) &&
      MinPerf(data_type, kMaxRepeatTime, min_perf2) &&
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  if (it == kBlkEleMap.end()) {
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
  Expr ele_per_blk = it->second;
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  if (it == kBlkEleMap.end()) {
    return false;
  }
  Expr adds_perf1;
  Expr adds_perf2;
  Expr mul_perf1;
  Expr mul_perf2;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr split_k = (first / CreateExpr(2)) * CreateExpr(2);
  Expr remain = first - split_k;
  Expr remain_pad = ge::sym::Ceiling(remain / (remain + CreateExpr(1)));
  Expr ele_per_blk = it->second;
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
  if (output_shapes.empty() || input_shapes.empty()) {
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
REGISTER_EVAL_FUNC(kBrcb, BrcbApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kBroadcast, BroadcastApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCast, CastApi, PipeType::AIV_VEC);
REGISTER_EVAL_FUNC(kCopyUbtoUb, CopyUbtoUbApi, PipeType::AIV_VEC);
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
REGISTER_EVAL_FUNC(kOr, OrApi, PipeType::AIV_VEC);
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



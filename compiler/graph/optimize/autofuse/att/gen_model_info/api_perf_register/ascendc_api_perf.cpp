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
#include "log.h"

namespace att {
static std::string g_move_gm_to_l1 = "T_LoadTscm";
static std::string g_move_l2_to_l1 = "CopyL2ToL1";
static std::string g_move_l1_to_l0a = "T_LoadA";
static std::string g_move_l1_to_l0b = "T_LoadB";
static std::string g_move_l0c_to_l2 = "CopyL0CToL2";
static std::string g_move_l0c_to_gm = "T_FixPipeTrans";
static std::string g_compute_vector = "VectorCompute";
static std::string g_compute_cube = "T_Mmad";

// auto fuse case: abs
static std::string g_move_gm_to_ub = "Load";
static std::string g_move_ub_to_gm = "Store";
static std::string g_abs = "Abs";

// auto fuse case:softmax
static std::string g_sub = "Sub";
static std::string g_div = "Div";
static std::string g_exp = "Exp";
static std::string g_max = "Max";
static std::string g_sum = "Sum";
static std::string g_cast = "Cast";
static std::string g_broadcast = "Broadcast";

// auto fuse case:
static std::string g_mul = "Mul";
static std::string g_add = "Add";
static std::string g_where = "Where";
static std::string g_neg = "Neg";
static std::string g_rsqrt = "Rsqrt";
static std::string g_constant = "Constant";
static std::string g_reduction = "Reduction";
static std::string g_store_reduce = "Store_Reduction";
static std::string g_to_type = "To_Type";
static std::string g_sigmoid = "Sigmoid";
static std::string g_muls = "Muls";
static std::string g_flash_softmax = "FlashSoftmax";
static std::string g_drop_out = "Dropout";
static std::string g_matmul = "MatMul";
static std::string g_select = "Select";

const std::map<std::string, Expr> BANDWIDTH_MAP = {
  {g_move_gm_to_l1, IntExpr(32U)},
  {g_move_l2_to_l1, IntExpr(110U)},
  {g_move_l1_to_l0a, IntExpr(512U)},
  {g_move_l1_to_l0b, IntExpr(256U)},
  {g_move_l0c_to_l2, IntExpr(86U)},
  {g_move_l0c_to_gm, IntExpr(32U)},
  {g_move_gm_to_ub, IntExpr(32U)},
  {g_move_ub_to_gm, IntExpr(32U)}
};

const std::map<std::string, PipeType> PIPELINE_MAP = {
  {g_move_gm_to_l1, PipeType::AICORE_MTE2},
  {g_move_l2_to_l1, PipeType::AICORE_MTE2},
  {g_move_l1_to_l0a, PipeType::AICORE_MTE1},
  {g_move_l1_to_l0b, PipeType::AICORE_MTE1},
  {g_move_l0c_to_l2, PipeType::AIC_FIXPIPE },
  {g_move_l0c_to_gm, PipeType::AIC_FIXPIPE },
  {g_compute_vector, PipeType::AICORE_VEC },
  {g_compute_cube, PipeType::AICORE_CUBE },

  // auto fuse case: abs
  {g_move_gm_to_ub, PipeType::AIV_MTE2},
  {g_move_ub_to_gm, PipeType::AIV_MTE3},
  {g_abs, PipeType::AICORE_VEC},

  // auto fuse case: softmax
  {g_sub, PipeType::AICORE_VEC},
  {g_div, PipeType::AICORE_VEC},
  {g_exp, PipeType::AICORE_VEC},
  {g_max, PipeType::AICORE_VEC},
  {g_sum, PipeType::AICORE_VEC},
  {g_cast, PipeType::AICORE_VEC},
  {g_broadcast, PipeType::AICORE_VEC},
  {g_muls, PipeType::AICORE_VEC},
  {g_flash_softmax, PipeType::AICORE_VEC},
  {g_drop_out, PipeType::AICORE_VEC},
  {g_select, PipeType::AICORE_VEC},
  {g_matmul, PipeType::AIC_MTE2},

  // auto fuse case:
  {g_mul, PipeType::AICORE_VEC},
  {g_add, PipeType::AICORE_VEC},
  {g_where, PipeType::AICORE_VEC},
  {g_neg, PipeType::AICORE_VEC},
  {g_rsqrt, PipeType::AICORE_VEC},
  {g_constant, PipeType::AICORE_VEC},
  {g_reduction, PipeType::AICORE_VEC},
  {g_store_reduce, PipeType::AICORE_VEC},
  {g_to_type, PipeType::AICORE_VEC},
  {g_sigmoid, PipeType::AICORE_VEC},
};

const auto nd_2_nz_start_cost = IntExpr(210U);
const auto mte1_start_cost = IntExpr(26U); // 1971
const auto head_cost = IntExpr(4U);
const auto a = IntExpr(1U);
const auto b = IntExpr(1U);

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
    if (i == (input_shapes.size() - 1)) {
      ss << input_shapes[i].GetDimExpr();
    } else {
      ss << input_shapes[i].GetDimExpr() << ",";
    }
  }
  ss << ",";
  for (size_t i = 0U; i < output_shapes.size(); ++i) {
    if (i == (output_shapes.size() - 1)) {
      ss << output_shapes[i].GetDimExpr();
    } else {
      ss << output_shapes[i].GetDimExpr() << ",";
    }
  }
  ss << ")";
  return ss.str();
}

std::map<PipeType, Expr> Copy(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                              const std::vector<TensorShapeInfo> &output_shapes,
                              const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  auto input_dims = input_shapes[0].dims;
  auto cur_left_space = left_space;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr inputDimProduct = accumulate(input_dims.begin(), input_dims.end(), IntExpr(1),
                                    [](Expr a, Expr b) { return Mul(a, b); });
  if (op_type == g_move_l0c_to_gm) {
    dim_product = inputDimProduct;
  }
  Expr data_size = Mul(dim_product, IntExpr(data_type_size));
  auto cycles = Div(data_size, BANDWIDTH_MAP.at(op_type));
  auto weight = Div(IntExpr(256), Sub(Mul(dims.back(), a), b));
  perf[PIPELINE_MAP.at(op_type)] = Mul(cycles, weight);
  return perf;
}

std::map<PipeType, Expr> CopyGMtoL1(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  auto cur_left_space = left_space;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr data_size = Mul(dim_product, IntExpr(data_type_size));
  auto cycles = Div(data_size, BANDWIDTH_MAP.at(op_type));
  cycles = Add(cycles, nd_2_nz_start_cost);
  auto weight = Div(IntExpr(256), Sub(Mul(dims.back(), a), b));
  perf[PIPELINE_MAP.at(op_type)] = Mul(cycles, weight);
  return perf;
}

std::map<PipeType, Expr> CopyfromL1(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  auto cur_left_space = left_space;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr data_size = Mul(dim_product, IntExpr(data_type_size));
  auto cycles = Div(data_size, BANDWIDTH_MAP.at(op_type));
  cycles = Add(cycles, mte1_start_cost);
  auto weight = Div(IntExpr(256), Sub(Mul(dims.back(), a), b));
  perf[PIPELINE_MAP.at(op_type)] = Mul(cycles, weight);
  return perf;
}

std::map<PipeType, Expr> CubeCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto aShape = input_shapes[0].dims;
  auto bShape = input_shapes[1].dims;
  auto output_dims = output_shapes[0].dims;
  auto cur_left_space = left_space;
  auto cycles = IntExpr(1);
  // 假设BsMK，weight为KN，Bs*M*K*N
  if (aShape.size() >= 2U) {
    for (uint32_t i = 0U; i < aShape.size(); i++) {
      auto length = input_shapes[0].dims[i];
      cycles = Mul(cycles, Div(Add(length, IntExpr(15)), IntExpr(16)));
    }
    for (uint32_t i = 1U; i < bShape.size(); i++) {
      auto length = input_shapes[1].dims[i];
      cycles = Mul(cycles, Div(Add(length, IntExpr(15)), IntExpr(16)));
    }
  }
  perf[PIPELINE_MAP.at(op_type)] = cycles;
  return perf;
}

std::map<PipeType, Expr> MatmulCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto funcKey = GetPerfFuncKey(op_type, input_shapes, output_shapes);
  auto funcKeyExpr = StringImm(funcKey);
  perf[PipeType::AIC_MTE2] = funcKeyExpr;
  return perf;
}

std::map<PipeType, Expr> VectorCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims.size() > output_shapes[0].dims.size() ?
              input_shapes[0].dims : output_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size > output_shapes[0].data_type_size ?
                        input_shapes[0].data_type_size : output_shapes[0].data_type_size;
  auto cur_left_space = left_space;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr data_size = Mul(dim_product, IntExpr(data_type_size));
  auto cycles = Div(data_size, IntExpr(128));
  auto weight = Div(IntExpr(256), Sub(Mul(dims.back(), a), b));
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, head_cost);
  return perf;
}

std::map<PipeType, Expr> AddCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(62.17f);
    a = FloatExpr(0.0f);
    b = FloatExpr(0.0f);
    c = FloatExpr(0.81f);
    h = FloatExpr(34.94f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> MulsCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                     const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(2425.89f);
    a = FloatExpr(0.02f);
    b = FloatExpr(-64.0f);
    c = FloatExpr(13.13f);
    h = FloatExpr(54.00f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> MulCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(483.11f);
    a = FloatExpr(0.0f);
    b = FloatExpr(0.0f);
    c = FloatExpr(6.29f);
    h = FloatExpr(37.93f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> DropoutCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(50.05f);
    a = FloatExpr(0.0f);
    b = FloatExpr(0.0f);
    c = FloatExpr(0.99f);
    h = FloatExpr(74.52f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> SelectCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                       const std::vector<TensorShapeInfo> &output_shapes,
                                       const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(4.75f);
    a = FloatExpr(1.05f);
    b = FloatExpr(-47.27f);
    c = FloatExpr(0.06f);
    h = FloatExpr(101.88f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> DivCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                    const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(0.80f);
    a = FloatExpr(4.10f);
    b = FloatExpr(174.38f);
    c = FloatExpr(0.02f);
    h = FloatExpr(55.06f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> CastCompute(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                     const std::vector<TensorShapeInfo> &output_shapes,
                                    const std::map<HardwareDef, Expr> &left_space) {
  Expr constant = IntExpr(18);
  std::map<PipeType, Expr> perf;
  perf[PIPELINE_MAP.at(op_type)] = constant;
  return perf;
}

std::map<PipeType, Expr> SoftmaxFlashV2(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                        const std::vector<TensorShapeInfo> &output_shapes,
                                        const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(0.89f);
    a = FloatExpr(6.14f);
    b = FloatExpr(-5.60f);
    c = FloatExpr(0.06f);
    h = FloatExpr(44.39f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> Sigmoid(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  perf = VectorCompute(op_type, input_shapes, output_shapes, left_space);
  perf[PIPELINE_MAP.at(op_type)] = Mul(perf[PIPELINE_MAP.at(op_type)], IntExpr(3));
  return perf;
}

std::map<PipeType, Expr> CopyBase(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  std::map<PipeType, Expr> perf;
  auto shapes = output_shapes;
  if (PIPELINE_MAP.at(op_type) == PipeType::AIV_MTE3) {
    shapes = input_shapes;
  }
  auto data_type_size = shapes[0].data_type_size;
  auto dims = shapes[0].dims;
  auto output_dims = output_shapes[0].dims;
  auto cur_left_space = left_space;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr data_size = Mul(dim_product, IntExpr(data_type_size));
  auto cycles = Div(data_size, BANDWIDTH_MAP.at(op_type));
  if (output_dims.size() > 0U) {
    auto weight = Div(IntExpr(256), Sub(Mul(dims.back(), a), b));
    cycles = Mul(cycles, weight);
    perf[PIPELINE_MAP.at(op_type)] = Add(cycles, IntExpr(32));
  } else {
    perf[PIPELINE_MAP.at(op_type)] = cycles;
  }
  return perf;
}

std::map<PipeType, Expr> LoadApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                 const std::vector<TensorShapeInfo> &output_shapes,
                                 const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].loc == HardwareDef::GM) {
    if (output_shapes[0].data_type == "float16") {
      t = FloatExpr(51.17f);
      a = FloatExpr(1.12f);
      b = FloatExpr(41.40f);
      c = FloatExpr(0.89f);
      h = FloatExpr(11.50f);
    } else if (output_shapes[0].data_type == "float32") {
      t = FloatExpr(30421.24f);
      a = FloatExpr(5.01f);
      b = FloatExpr(27240.69f);
      c = FloatExpr(1051.66f);
      h = FloatExpr(13.12f);
    } else if (output_shapes[0].data_type == "uint8") {
      t = FloatExpr(43072.54f);
      a = FloatExpr(0.01f);
      b = FloatExpr(-64.00f);
      c = FloatExpr(377.21f);
      h = FloatExpr(7.79f);
    }
  } else if (input_shapes[0].loc == HardwareDef::L2) {
    if (output_shapes[0].data_type == "float16") {
      t = FloatExpr(862.13f);
      a = FloatExpr(0.00f);
      b = FloatExpr(0.00f);
      c = FloatExpr(6.30f);
      h = FloatExpr(7.97f);
    } else if (output_shapes[0].data_type == "float32") {
      t = FloatExpr(19.91f);
      a = FloatExpr(1.35f);
      b = FloatExpr(1377.44f);
      c = FloatExpr(0.29f);
      h = FloatExpr(4.85f);
    } else if (output_shapes[0].data_type == "uint8") {
      t = FloatExpr(290.75f);
      a = FloatExpr(2.16f);
      b = FloatExpr(478.44f);
      c = FloatExpr(1.04f);
      h = FloatExpr(9.90f);
    }
  }
  std::map<PipeType, Expr> perf;
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

std::map<PipeType, Expr> StoreApi(const std::string &op_type, const std::vector<TensorShapeInfo> &input_shapes,
                                  const std::vector<TensorShapeInfo> &output_shapes,
                                  const std::map<HardwareDef, Expr> &left_space) {
  Expr t, a, b, c, h;
  if (input_shapes[0].data_type == "float16") {
    t = FloatExpr(9453.09f);
    a = FloatExpr(0.00f);
    b = FloatExpr(0.00f);
    c = FloatExpr(164.63f);
    h = FloatExpr(0.22f);
  } else if (input_shapes[0].data_type == "float32") {
    t = FloatExpr(4232.45f);
    a = FloatExpr(0.0f);
    b = FloatExpr(0.0f);
    c = FloatExpr(146.72f);
    h = FloatExpr(1.04f);
  }
  std::map<PipeType, Expr> perf;
  auto dims = input_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size;
  Expr dim_product = accumulate(dims.begin(), dims.end(), IntExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf[PIPELINE_MAP.at(op_type)] = Add(cycles, h);
  return perf;
}

REGISTER_EVAL_FUNC(g_move_gm_to_l1, CopyGMtoL1);
REGISTER_EVAL_FUNC(g_move_l2_to_l1, Copy);
REGISTER_EVAL_FUNC(g_move_l1_to_l0a, CopyfromL1);
REGISTER_EVAL_FUNC(g_move_l1_to_l0b, CopyfromL1);
REGISTER_EVAL_FUNC(g_move_l0c_to_l2, Copy);
REGISTER_EVAL_FUNC(g_move_l0c_to_gm, Copy);
REGISTER_EVAL_FUNC(g_compute_vector, VectorCompute);
REGISTER_EVAL_FUNC(g_compute_cube, CubeCompute);
REGISTER_EVAL_FUNC(g_abs, VectorCompute);
REGISTER_EVAL_FUNC(g_move_ub_to_gm, StoreApi);
REGISTER_EVAL_FUNC(g_move_gm_to_ub, LoadApi);
REGISTER_EVAL_FUNC(g_exp, VectorCompute);
REGISTER_EVAL_FUNC(g_sub, VectorCompute);
REGISTER_EVAL_FUNC(g_div, DivCompute);
REGISTER_EVAL_FUNC(g_max, VectorCompute);
REGISTER_EVAL_FUNC(g_sum, VectorCompute);
REGISTER_EVAL_FUNC(g_cast, CastCompute);
REGISTER_EVAL_FUNC(g_broadcast, VectorCompute);
REGISTER_EVAL_FUNC(g_mul, MulCompute);
REGISTER_EVAL_FUNC(g_neg, VectorCompute);
REGISTER_EVAL_FUNC(g_add, AddCompute);
REGISTER_EVAL_FUNC(g_where, VectorCompute);
REGISTER_EVAL_FUNC(g_rsqrt, VectorCompute);
REGISTER_EVAL_FUNC(g_constant, VectorCompute);
REGISTER_EVAL_FUNC(g_reduction, VectorCompute);
REGISTER_EVAL_FUNC(g_store_reduce, VectorCompute);
REGISTER_EVAL_FUNC(g_to_type, VectorCompute);
REGISTER_EVAL_FUNC(g_sigmoid, Sigmoid);
REGISTER_EVAL_FUNC(g_muls, MulsCompute);
REGISTER_EVAL_FUNC(g_flash_softmax, SoftmaxFlashV2);
REGISTER_EVAL_FUNC(g_drop_out, DropoutCompute);
REGISTER_EVAL_FUNC(g_select, SelectCompute);
REGISTER_EVAL_FUNC(g_matmul, MatmulCompute);
} // namespace att


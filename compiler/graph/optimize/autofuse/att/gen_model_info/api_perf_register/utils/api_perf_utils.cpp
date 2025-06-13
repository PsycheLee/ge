/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "api_perf_utils.h"

namespace att {
namespace {
std::string GetDefaultDataType(const std::string dtype) {
    static const std::map<std::string, std::string> kTypeToDType = {
        {"int8", "float16"},
        {"uint8", "float16"},
        {"uint16", "float16"},
        {"int16", "float16"},
        {"uint32", "float32"},
        {"int32", "float32"},
        {"uint64", "float32"},
        {"int64", "float32"},
        {"float32", "float32"},
    };
    auto it = kTypeToDType.find(dtype);
    if (it != kTypeToDType.end()) {
        return it->second;
    }
    return "float16";
}

ge::Status LinearFunc(const std::map<std::string, float> &param_map, 
                      const std::vector<Expr> &dims, Expr &res) {
    GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
    GE_ASSERT_TRUE(param_map.find("k") != param_map.end(), "Param k not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("b") != param_map.end(), "Param b not found in param_map.");
    Expr k = CreateExpr(param_map.at("k"));
    Expr b = CreateExpr(param_map.at("b"));
    Expr dim_product =  accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
    res = k * dim_product + b;
    return ge::SUCCESS;
}
ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map,
                         const std::vector<Expr> &dims, Expr &res) {
    GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
    GE_ASSERT_TRUE(param_map.find("h") != param_map.end(), "Param h not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("a") != param_map.end(), "Param a not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("b") != param_map.end(), "Param b not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("data_type_size") != param_map.end(), "Param data_type_size not found in param_map.");
    Expr h = CreateExpr(param_map.at("h"));
    Expr a = CreateExpr(param_map.at("a"));
    Expr b = CreateExpr(param_map.at("b"));
    Expr data_type_size = CreateExpr(static_cast<int32_t>(param_map.at("data_type_size")));
    Expr dim_product =  accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
    Expr ub_align = CreateExpr(32);
    Expr blockdim = CreateExpr("block_dim");
    Expr t = ge::sym::Add(a, ge::sym::Div(b, blockdim));
    Expr data_size = ge::sym::Mul(dim_product, data_type_size);
    auto cycles = ge::sym::Div(data_size, t);
    res = ge::sym::Add(cycles, h);
    return ge::SUCCESS;
}
ge::Status StoreFunc(const std::map<std::string, float> &param_map,
                    const std::vector<Expr> &dims, Expr &res) {
    GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
    GE_ASSERT_TRUE(param_map.find("h") != param_map.end(), "Param h not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("ak") != param_map.end(), "Param ak not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("ab") != param_map.end(), "Param ab not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("bk") != param_map.end(), "Param bk not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("bb") != param_map.end(), "Param bb not found in param_map.");
    GE_ASSERT_TRUE(param_map.find("data_type_size") != param_map.end(), "Param data_type_size not found in param_map.");
    Expr h = CreateExpr(param_map.at("h"));
    Expr ak = CreateExpr(param_map.at("ak"));
    Expr ab = CreateExpr(param_map.at("ab"));
    Expr bk = CreateExpr(param_map.at("bk"));
    Expr bb = CreateExpr(param_map.at("bb"));
    Expr data_type_size = CreateExpr(static_cast<int32_t>(param_map.at("data_type_size")));
    Expr blocklen = ge::sym::Ceiling(ge::sym::Div(dims[dims.size() - 1UL], data_type_size));
    Expr blockcount = ge::sym::Ceiling(ge::sym::Div(accumulate(dims.begin(), dims.end() - 1, CreateExpr(1), [](Expr a, Expr b) { return a * b; }), data_type_size));
    GELOGD("Special case for store. Blocklen = [%s], Blockcount = [%s].", Str(blocklen).c_str(), Str(blockcount).c_str());
    Expr blockdim = CreateExpr("block_dim");
    Expr a = ak * blockdim + ab;
    Expr b = bk * blockdim + bb;
    res = (a * blocklen + b) * blockcount + h;
    return ge::SUCCESS;
}
const std::map<std::string, Func> kModelMap = {
    {"SimpleLinear", LinearFunc},
    {"LoadStoreFunc", LoadStoreFunc},
    {"StoreFunc", StoreFunc},
};
void InitTensorDefaultStride(const std::vector<Expr> &data_size, std::vector<Expr> &strides) {
  // 比如repeats = {1, 2, 3, 4}，strides = {2*3*4, 3*4, 4, 1}
  for (size_t i = data_size.size(); i > 0UL; --i) {
    if (i == data_size.size()) {
      strides[i - 1] = ge::sym::kSymbolOne;
      continue;
    }
    strides[i - 1] = data_size[i] * strides[i];
  }
}
}  // namespace

ge::Status GetPerf(const std::string &optype, const std::string &input_dtype, const std::string &output_dtype,
                   const std::vector<Expr> &dims, Expr &res) {
  /*
  TTODO: 解耦为json文件形式
  */
  Json params_data = Json::parse(kparams_info);
  const auto &opt_type_param = params_data.find(optype);
  GE_ASSERT_TRUE(opt_type_param != params_data.end(), "Optype[%s] not found!", optype.c_str());
  auto op_model = opt_type_param.value();
  const auto &model_type_param = op_model.find("model_type");
  std::string model_type = model_type_param.value();
  auto model_params = op_model.at("model_params");
  std::string dtype = input_dtype + "to" + output_dtype;
  if (model_params.find(dtype) == model_params.end()) {
    GELOGW("Dtype[%s] is not registered for optype[%s]!", dtype.c_str(), optype.c_str());
    dtype = GetDefaultDataType(input_dtype) + "to" + GetDefaultDataType(output_dtype);
    GELOGD("Use default dtype[%s] for optype[%s].", dtype.c_str(), optype.c_str());
  }
  const auto used_params = model_params.find(dtype);
  GE_ASSERT_TRUE(used_params != model_params.end(), "Dtype[%s] for optype[%s] not found!", dtype.c_str(),
                 optype.c_str());
  const auto &perf_func = kModelMap.find(model_type);
  GE_ASSERT_TRUE(perf_func != kModelMap.end(), "Model type[%s] for optype[%s] not found!", model_type.c_str(),
                 optype.c_str());
  GE_ASSERT_SUCCESS(perf_func->second(used_params.value(), dims, res), "Get Perf Func failed!");
  return ge::SUCCESS;
}

ge::Status UtilSinPerf(const NodePerfInfo &node_info, const Perf &op, 
                       std::map<PipeType, Expr> &res,
                       std::map<Expr, TenaryOp, ExprCmp> &tenary_ops) {
    ge::AscNodePtr node;
    TensorShapeInfo input;
    input.data_type = node_info.input_dtype;
    input.dims = node_info.dims;
    input.repeats = node_info.dims; // 默认初始化
    input.strides.resize(node_info.dims.size());
    InitTensorDefaultStride(node_info.dims, input.strides);
    if (!input.strides.empty()) {
      input.strides.erase(input.strides.begin());
      input.strides.emplace_back(ge::sym::kSymbolOne);
    }
    TensorShapeInfo output;
    output.data_type = node_info.output_dtype;
    output.dims = node_info.dims;
    output.repeats = node_info.dims; // 默认初始化
    output.strides.resize(node_info.dims.size());
    output.strides = node_info.dims;
    InitTensorDefaultStride(node_info.dims, output.strides);
    std::vector<TensorShapeInfo> input_shapes = {input};
    std::vector<TensorShapeInfo> output_shapes = {output};
    return op(input_shapes, output_shapes, node, res, tenary_ops);
}

ge::Status UtilBiPerf(const NodePerfInfo &node_info, const Perf &op, std::map<PipeType, Expr> &res,
                      std::map<Expr, TenaryOp, ExprCmp> &tenary_ops) {
    ge::AscNodePtr node;
    TensorShapeInfo input;
    input.data_type = node_info.input_dtype;
    input.dims = node_info.dims;
    TensorShapeInfo output;
    output.data_type = node_info.output_dtype;
    output.dims = node_info.dims;
    std::vector<TensorShapeInfo> input_shapes = {input, input};
    std::vector<TensorShapeInfo> output_shapes = {output};
    return op(input_shapes, output_shapes, node, res, tenary_ops);
}

Expr GetPipeCost(const std::map<PipeType, Expr> &pipe_cost, const PipeType &pipe_type) {
    auto iter = pipe_cost.find(pipe_type);
    if (iter != pipe_cost.end()) {
        return iter->second;
    } else {
        return ge::sym::kSymbolZero;
    }
}
}
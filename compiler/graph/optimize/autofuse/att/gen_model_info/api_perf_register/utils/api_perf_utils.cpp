/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "api_perf_utils.h"
#include "base/att_const_values.h"
#include "common_utils.h"
#include "api_perf_register/perf_param.h"
#include "api_perf_register/api_perf_factory.h"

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

ge::Status StringToJson(const std::string &json_str, Json &json) {
  std::stringstream ss;
  ss << json_str;
  try {
    ss >> json;
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::PARAM_INVALID, "Failed to init json object, err = %s, json_str = %s", e.what(), json_str.c_str());
    return ge::PARAM_INVALID;
  }
  return ge::SUCCESS;
}

ge::Status LinearFunc(const std::map<std::string, float> &param_map,
                      const std::vector<Expr> &dims, const Expr &stride, Expr &res) {
  (void)stride;
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  GE_ASSERT_TRUE(param_map.find("k") != param_map.end(), "Param k not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("b") != param_map.end(), "Param b not found in param_map.");
  Expr k = CreateExpr(param_map.at("k"));
  Expr b = CreateExpr(param_map.at("b"));
  Expr dim_product =  accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
  res = k * dim_product + b;
  return ge::SUCCESS;
}

ge::Status LoadStoreStrideFunc(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                               const Expr &stride, Expr &res) {
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  GE_ASSERT_TRUE(param_map.find("k") != param_map.end(), "Param k not found in param_map.");
  Expr k = CreateExpr(param_map.at("k"));
  Expr block_count = accumulate(dims.begin(), dims.end() - 1, CreateExpr(1), [](Expr a, Expr b) { return a * b; });
  Expr op1 = ge::sym::Mul(k, block_count);
  Expr op2 = ge::sym::Mod(stride, CreateExpr(256));
  res = ge::sym::Mul(op1, op2);
  GELOGD("stride[%s], k[%s], block_count[%s], perf_res[%s]", Str(stride).c_str(), Str(k).c_str(),
         Str(block_count).c_str(), Str(res).c_str());
  return ge::SUCCESS;
}

ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                         const Expr &stride, Expr &res, bool expand_data) {
  (void)stride;
  GE_ASSERT_TRUE(!dims.empty(), "Dims is empty.");
  GE_ASSERT_TRUE(param_map.find("h") != param_map.end(), "Param h not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("a") != param_map.end(), "Param a not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("b") != param_map.end(), "Param b not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("hl") != param_map.end(), "Param hl not found in param_map.");
  GE_ASSERT_TRUE(param_map.find("data_type_size") != param_map.end(), "Param data_type_size not found in param_map.");
  Expr h = CreateExpr(param_map.at("h"));
  Expr a = CreateExpr(param_map.at("a"));
  Expr b = CreateExpr(param_map.at("b"));
  Expr hl = CreateExpr(param_map.at("hl"));
  Expr data_type_size = CreateExpr(static_cast<int32_t>(param_map.at("data_type_size")));
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
  Expr ub_align = CreateExpr(32);
  Expr blockdim = CreateExpr("block_dim");
  Expr t = ge::sym::Add(a, ge::sym::Div(b, blockdim));
  Expr data_size = ge::sym::Mul(dim_product, data_type_size);
  if (expand_data) {
    Expr blocklen = ge::sym::Mul(dims[dims.size() - 1UL], data_type_size);
    data_size = ge::sym::Mul(ge::sym::Div(data_size, blocklen), kMte2UbStrideAlignSize);
  }
  auto cycles = ge::sym::Div(data_size, t);
  // 32B非对齐的惩罚项，hl=1时需要加该惩罚项
  // penalty = (512 / 2 - (h + 512 / t)) * hl
  Expr penalty = hl * (CreateExpr(256) - (h + ge::sym::Div(CreateExpr(512), t)));
  res = ge::sym::Add(ge::sym::Add(cycles, h), penalty);
  return ge::SUCCESS;
}

ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                         const Expr &stride, Expr &res) {
  return LoadStoreFunc(param_map, dims, stride, res, false);
}

ge::Status LoadUbStride(const std::map<std::string, float> &param_map, const std::vector<Expr> &dims,
                        const Expr &stride, Expr &res) {
  return LoadStoreFunc(param_map, dims, stride, res, true);
}

ge::Status StoreFunc(const std::map<std::string, float> &param_map,
                     const std::vector<Expr> &dims, const Expr &stride, Expr &res) {
  (void)stride;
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
  Expr blocklen = ge::sym::Mul(dims[dims.size() - 1UL], data_type_size);
  Expr blockcount = accumulate(dims.begin(), dims.end() - 1, CreateExpr(1), [](Expr a, Expr b) { return a * b; });
  GELOGD("Special case for store. Blocklen = [%s]Byte, Blockcount = [%s].", Str(blocklen).c_str(), Str(blockcount).c_str());
  Expr blockdim = CreateExpr("block_dim");
  Expr a = ak * blockdim + ab;
  Expr b = bk * blockdim + bb;
  res = (a * blocklen + b) * blockcount + h;
  return ge::SUCCESS;
}
const std::map<std::string, AscendCApiPerfFunc> kModelMap = {
    {"SimpleLinear", LinearFunc},
    {"LoadUbStride", LoadUbStride},
    {"LoadStoreFunc", LoadStoreFunc},
    {"LoadStoreStrideFunc", LoadStoreStrideFunc},
    {"StoreFunc", StoreFunc},
};

const PerfParamTable *GetParamPerfTable() {
  const auto asc_ir_att_impl = ascgen_utils::GetAscIrAttImpl(kDefaultApi);
  GE_ASSERT_NOTNULL(asc_ir_att_impl);
  const auto api_perf_name = ge::PtrToPtr<void, ge::char_t>(asc_ir_att_impl->GetApiPerf());
  GE_ASSERT_NOTNULL(api_perf_name);
  auto api_perf = ApiPerfFactory::Instance().Create(api_perf_name);
  GE_ASSERT_NOTNULL(api_perf);
  return api_perf->GetPerfParam();
}
}  // namespace

PipeHeadPerfFunc GetPipeHeadPerfFunc(PipeType pipe_type) {
  const auto param_table = GetParamPerfTable();
  GE_ASSERT_NOTNULL(param_table);
  return param_table->GetPipeHeadPerfFunc(pipe_type);
}

ge::Status GetPerf(const NodePerfInfo &node_perf_info, Expr &res) {
  std::string optype = node_perf_info.optype;
  std::string input_dtype = node_perf_info.input_dtype;
  std::string output_dtype = node_perf_info.output_dtype;
  GELOGD("GetPerf: optype=[%s], input_dtype=[%s], output_dtype=[%s]", optype.c_str(), input_dtype.c_str(),
         output_dtype.c_str());
  const auto perf_table = GetParamPerfTable();
  GE_ASSERT_NOTNULL(perf_table);
  const auto ascend_api_perf_table = perf_table->GetAscendCApiPerfTable();
  GE_ASSERT_NOTNULL(ascend_api_perf_table);
  Json params_data;
  GE_ASSERT_SUCCESS(StringToJson(*ascend_api_perf_table, params_data));
  const auto &opt_type_param = params_data.find(optype);
  GE_ASSERT_TRUE(opt_type_param != params_data.end(), "Optype[%s] not found! json: %s", optype.c_str(),
                 params_data.dump().c_str());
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
  GE_ASSERT_TRUE(used_params != model_params.end(), "Dtype[%s] for optype[%s] not found! json: %s", dtype.c_str(),
                 optype.c_str(), params_data.dump().c_str());
  const auto &perf_func = kModelMap.find(model_type);
  GE_ASSERT_TRUE(perf_func != kModelMap.end(), "Model type[%s] for optype[%s] not found! json: %s", model_type.c_str(),
                 optype.c_str(), params_data.dump().c_str());
  GE_ASSERT_SUCCESS(perf_func->second(used_params.value(), node_perf_info.dims, node_perf_info.gm_stride, res),
                    "Get Perf Func failed! json: %s", params_data.dump().c_str());
  return ge::SUCCESS;
}

Expr CalculateStride(const std::vector<Expr> &strides, const std::vector<Expr> &repeats, const NodeDetail &node_info,
                     bool need_swap) {
  GELOGD("%s(%s): strides=[%s], repeats=[%s], need_swap=%d", node_info.name.c_str(), node_info.optype.c_str(),
         GetVecString(strides).c_str(), GetVecString(repeats).c_str(), need_swap);
  size_t total_len = repeats.size();
  if (total_len <= kNumTwo && need_swap) {
    GELOGW("%s, can't swap stride. total_len=%zu", node_info.ToString().c_str(), total_len);
    return CreateExpr(0);
  }
  if (total_len == 1 || strides.empty()) {
    GELOGW("%s, total len is %zu.", node_info.ToString().c_str(), total_len);
    return CreateExpr(0);
  }
  size_t block_count_idx = need_swap ? (total_len - kNumThree) : (total_len - kNumTwo);
  if (block_count_idx >= strides.size()) {
    GELOGW("%s, block_count_idx is %zu over size(%zu).", node_info.ToString().c_str(), block_count_idx, strides.size());
    return CreateExpr(0);
  }
  if (ge::SymbolicUtils::StaticCheckEq(strides[block_count_idx], ge::sym::kSymbolZero) == ge::TriBool::kTrue ||
      ge::SymbolicUtils::StaticCheckEq(strides[block_count_idx], ge::sym::kSymbolOne) == ge::TriBool::kTrue) {
    GELOGW("%s, strides[%zu] is 0 or 1", node_info.ToString().c_str(), block_count_idx, total_len);
    return CreateExpr(0);
  }

  auto expr = ge::sym::Sub(strides[block_count_idx], repeats[total_len - 1]);
  GELOGD("%s, block_count_idx=%zu, stride=[%s]", node_info.ToString().c_str(), block_count_idx,
         Str(expr).c_str());
  return expr;
}

ge::Status SetStride(const TensorShapeInfo &shape_info, NodeDetail &node_info, bool need_swap) {
  node_info.gm_stride = CalculateStride(shape_info.gm_strides, shape_info.repeats, node_info, need_swap);
  node_info.ub_stride = CalculateStride(shape_info.strides, shape_info.origin_repeats, node_info, need_swap);
  GELOGD("%s: repeats=%s, origin_repeats=%s, need_swap=%d", node_info.ToString().c_str(),
         GetVecString(shape_info.repeats).c_str(), GetVecString(shape_info.origin_repeats).c_str(), need_swap);
  return ge::SUCCESS;
}

ge::Status SetNodeDetail(const std::vector<TensorShapeInfo> &input_shapes,
                         const std::vector<TensorShapeInfo> &output_shapes, NodeDetail &node_info) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  for (const auto &input_shape : input_shapes) {
    node_info.input_dtype.emplace_back(input_shape.data_type);
  }
  for (const auto &output_shape : output_shapes) {
    node_info.output_dtype.emplace_back(output_shape.data_type);
  }
  GE_ASSERT_SUCCESS(SetDims(input_shapes[0].dims, output_shapes[0].dims, node_info));
  return ge::SUCCESS;
}

ge::Status SetDims(const std::vector<Expr> &dims, NodeDetail &node_info) {
  node_info.input_dims.clear();
  node_info.output_dims.clear();
  for (const auto &dim : dims) {
    node_info.input_dims.emplace_back(dim);
    node_info.output_dims.emplace_back(dim);
  }
  return ge::SUCCESS;
}

ge::Status SetDims(const std::vector<Expr> &input_dims, const std::vector<Expr> &output_dims, NodeDetail &node_info) {
  node_info.input_dims.clear();
  node_info.output_dims.clear();
  for (const auto &dim : input_dims) {
    node_info.input_dims.emplace_back(dim);
  }
  for (const auto &dim : output_dims) {
    node_info.output_dims.emplace_back(dim);
  }
  return ge::SUCCESS;
}

NodeDetail GenNodeDetail(const std::string &input_dtype, const std::string &output_dtype, const std::vector<Expr> &dims) {
  NodeDetail ret;
  ret.input_dtype.emplace_back(input_dtype);
  ret.output_dtype.emplace_back(output_dtype);
  if (dims.empty()) {
    ret.input_dims.emplace_back(ge::sym::kSymbolOne);
    ret.output_dims.emplace_back(ge::sym::kSymbolOne);
  } else {
    for (const auto &dim : dims) {
      ret.input_dims.emplace_back(dim);
      ret.output_dims.emplace_back(dim);
    }
  }
  return ret;
}

Expr GetPipeCost(const PerfOutputInfo &perf_res, const PipeType &pipe_type) {
  auto iter = perf_res.pipe_res.find(pipe_type);
  if (iter != perf_res.pipe_res.end()) {
    return iter->second;
  } else {
    return ge::sym::kSymbolZero;
  }
}
}
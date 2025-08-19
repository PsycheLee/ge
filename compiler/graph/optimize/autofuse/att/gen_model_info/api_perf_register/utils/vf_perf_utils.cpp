/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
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
#include "vf_perf_utils.h"
#include <numeric>
#include "common_utils.h"
#include "api_perf_register/v2/ascir_api_perf_v2.h"
namespace att {
namespace {
Expr GetDataTypeSize(const std::string &data_type) {
  constexpr int32_t kDefaultDataTypeSize = 4;
  static const std::map<std::string, Expr> data_type_size_map = {
      {kInt8, CreateExpr(1)},
      {kUInt8, CreateExpr(1)},
      {kFloat16, CreateExpr(2)},
      {kBfloat16, CreateExpr(2)},
      {kUInt16, CreateExpr(2)},
      {kInt16, CreateExpr(2)},
      {kFloat32, CreateExpr(4)},
      {kUInt32, CreateExpr(4)},
      {kInt32, CreateExpr(4)},
      {kUInt64, CreateExpr(8)},
      {kInt64, CreateExpr(8)},
  };
  const auto &iter = data_type_size_map.find(data_type);
  if (iter == data_type_size_map.end()) {
    GELOGW("data type %s not support, use default %d byte", data_type.c_str(), kDefaultDataTypeSize);
    return CreateExpr(kDefaultDataTypeSize);
  }
  return iter->second;
}
bool IsLoadStoreVfApi(const std::string &micro_api_type) {
  const std::set<std::string> kLoadStoreVfType{kMoveGmToUb, kMoveUbToGm};
  return kLoadStoreVfType.find(micro_api_type) != kLoadStoreVfType.end();
}

// 获取vf api的基础latency和throughput
ge::Status GetRegBasePerf(const NodePerfInfo &node_info, const uint32_t micro_api_len, Expr &latency, Expr &throughput) {
  GE_ASSERT_SUCCESS(VfPerfUtils::GetMicroAPIPerf(node_info.optype, node_info.input_dtype, latency, throughput));
  Expr dim_product = std::accumulate(node_info.dims.begin(), node_info.dims.end(), CreateExpr(1),
                                     [](const Expr &a, const Expr &b) { return a * b; });
  // 简化计算，后续进一步考虑每个op的latency和throughput的掩盖
  Expr shape_size = dim_product * GetDataTypeSize(node_info.input_dtype);
  uint64_t shape_size_value = 0U;
  Expr api_count = (dim_product * shape_size + CreateExpr(micro_api_len)) / CreateExpr(micro_api_len);
  api_count = api_count.Simplify();
  throughput = throughput * api_count;
  throughput = throughput.Simplify();
  GELOGD("Got node %s input %s reg base latency %s, throughput %s, api_count %s, shape_size_value %lu",
         node_info.optype.c_str(), node_info.input_dtype.c_str(), latency.Serialize().get(),
         throughput.Serialize().get(), api_count.Serialize().get(), shape_size_value);
  return ge::SUCCESS;
}

// 获取默认的ascir att impl，后续切换为codegen的ASCIR后需要修改
const ge::ascir::AscIrAtt *GetDefaultAttImpl() {
  static auto asc_ir_code_impl = ascgen_utils::GetAscIrAttImpl(kDefaultApi);
  if (asc_ir_code_impl == nullptr || asc_ir_code_impl->GetAscendCApiPerfTable() == nullptr) {
    static att::AscIrAttDefaultImplV2 default_att_impl;
    return &default_att_impl;
  }
  return asc_ir_code_impl.get();
}

class AscIrCodeGenStubV2 : public ge::ascir::AscIrCodegen {
 public:
  [[nodiscard]] bool IsSupportVectorFunction() const override {
    return true;
  }
};

const ge::ascir::AscIrCodegen *GetDefaultCodegenImpl() {
  static att::AscIrCodeGenStubV2 default_codegen_impl;
  return &default_codegen_impl;
}
}  // namespace

ge::Status VfPerfUtils::GetMicroAPIPerf(const std::string &micro_api_type, const std::string &data_type, Expr &latency,
                                        Expr &throughput) {
  auto asc_ir_att_impl = GetDefaultAttImpl();
  GE_ASSERT_NOTNULL(asc_ir_att_impl);
  const auto param_table = static_cast<PerfParamTable *>(asc_ir_att_impl->GetAscendCApiPerfTable());
  GE_ASSERT_NOTNULL(param_table);
  const auto &api_perf_table = param_table->GetMicroApiPerfTable(micro_api_type);
  for (const auto &api_perf : api_perf_table) {
    if (std::count(api_perf.support_data_types.begin(), api_perf.support_data_types.end(), data_type) > 0) {
      latency = CreateExpr(api_perf.latency);
      throughput = CreateExpr(api_perf.throughput);
      break;
    }
  }
  return ge::SUCCESS;
}

// Vector Function建模影响因素：
// 1.Micro Api的latency, throughput;
// 2.调用Micro Api的次数
// 3.Vector Function的启动开销
// 4.调用Micro Api的循环轴每次的循环数对应的头开销
// 5.Micro Api的并发度
// 第一版建模简化模型，仅考虑1,2,3，每个op的latency求最大值，throughput求和
// 后续建模考虑4,5
ge::Status VfPerfUtils::GetVectorFunctionPerf(const std::vector<NodePerfInfo> &node_perf_infos, Expr &res) {
  Expr max_latency = CreateExpr(0);
  auto asc_ir_att_impl = GetDefaultAttImpl();
  GE_ASSERT_NOTNULL(asc_ir_att_impl);
  const auto asc_ir_code_impl = GetDefaultCodegenImpl();
  GE_ASSERT_NOTNULL(asc_ir_code_impl);
  const auto param_table = static_cast<PerfParamTable *>(asc_ir_att_impl->GetAscendCApiPerfTable());
  GE_ASSERT_NOTNULL(param_table);
  const uint32_t micro_api_len = param_table->GetMicroApiLen();
  Expr all_micro_api_cost = CreateExpr(0);
  for (const auto &node_info : node_perf_infos) {
    Expr latency = CreateExpr(0);
    Expr throughput = CreateExpr(0);
    if (IsLoadStoreVfApi(node_info.optype)) {
      // Load Store VF API暂认为非主导因素，待后续支持搬运类算子或Brc算子时再进行建模
      continue;
    }
    // 在vf function内的必须支持vector
    GE_ASSERT_TRUE(asc_ir_code_impl->IsSupportVectorFunction() == true,
                   "op type %s not support vector function but in vf function", node_info.optype.c_str());
    GE_ASSERT_SUCCESS(GetRegBasePerf(node_info, micro_api_len, latency, throughput));
    // 每个op的latency相加, throughput求最大值
    all_micro_api_cost = ge::sym::Add(all_micro_api_cost, throughput);
    max_latency = ge::sym::Max(max_latency, latency);
  }
  max_latency = max_latency.Simplify();
  all_micro_api_cost = all_micro_api_cost.Simplify();
  // 加上最大的latency
  res = ge::sym::Add(all_micro_api_cost, max_latency);
  const auto vector_function_head_cost = param_table->GetVectorFunctionHeadCost();
  res = ge::sym::Add(res, vector_function_head_cost);
  res = res.Simplify();
  GELOGD("Got vector function perf %s, vector_function_head_cost %s, max_latency %s, all_micro_api_cost %s",
         res.Serialize().get(), vector_function_head_cost.Serialize().get(), max_latency.Serialize().get(),
         all_micro_api_cost.Serialize().get());
  return ge::SUCCESS;
}
}  // namespace att

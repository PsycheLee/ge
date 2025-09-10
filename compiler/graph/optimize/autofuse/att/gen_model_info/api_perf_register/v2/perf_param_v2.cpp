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

#include "perf_param_v2.h"
#include "base/att_const_values.h"

namespace att {
// 当前仅根据输出类型来判断
const std::map<std::string, std::vector<MicroApiPerf>> kMicroApiPerfTable = {
    {kAdd,
     {{MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32}, 4, 2}},
      {MicroApiPerf{{kFloat32, kFloat16, kBfloat16}, 4, 1}}}},
    {kSub,
     {{MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32}, 4, 2}},
      {MicroApiPerf{{kFloat32, kFloat16, kBfloat16}, 4, 1}}}},
    {kMax,
     {
         {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
     }},
    {
        kMin,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kAbs,
        {
            {MicroApiPerf{{kFloat16, kFloat32}, 2, 1}},
            {MicroApiPerf{{kInt8, kInt16, kInt32}, 4, 2}},
        },
    },
    {
        kEq,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kNe,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kLt,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kGt,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kGe,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kLe,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kAdds,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 4, 2}},
        },
    },
    {
        kMaxs,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kMins,
        {
            {MicroApiPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
        },
    },
    {
        kExp,
        {
            {MicroApiPerf{{kFloat16}, 18, 8}},
            {MicroApiPerf{{kFloat32}, 13, 4}},
        },
    },
    {
        kLn,
        {
            {MicroApiPerf{{kFloat16}, 20, 8}},
            {MicroApiPerf{{kFloat32}, 15, 4}},
        },
    },
    {
        kSqrt,
        {
            {MicroApiPerf{{kFloat16}, 19, 8}},
            {MicroApiPerf{{kFloat32}, 14, 4}},
        },
    },
    {
        kMul,
        {
            {MicroApiPerf{{kUInt16, kInt16, kUInt32, kInt32}, 5, 2}},
            {MicroApiPerf{{kFloat16, kFloat32, kBfloat16}, 5, 1}},
        },
    },
    {
        kRelu,
        {
            {MicroApiPerf{{kInt32, kFloat16, kFloat32}, 2, 1}},
        },
    },
    {
        kOr,
        {
            {MicroApiPerf{{kUInt8, kInt16, kInt32, kFloat16, kFloat32}, 3, 1}},
        },
    },
    {
        kNeg,
        {
            {MicroApiPerf{{kFloat16, kFloat32}, 5, 1}},
        },
    },
    {
        kTrueDiv,
        {
            {MicroApiPerf{{kFloat16}, 19, 8}},
            {MicroApiPerf{{kFloat16}, 14, 4}},
        },
    },
    {
        kLeakyRelu,
        {
            {MicroApiPerf{{kInt32, kFloat16, kFloat32}, 2, 1}},
        },
    },
    {
        kAdd,
        {
            {MicroApiPerf{{
                              kUInt8,
                              kInt8,
                              kUInt16,
                              kInt16,
                              kUInt32,
                              kInt32,
                          },
                          4,
                          2}},
            {MicroApiPerf{{kFloat16, kFloat32, kBfloat16}, 4, 1}},
        },
    },
    // Cast的数据需要根据输入输出类型分别判断，先粗略计算
    {
        kCast,
        {
            {MicroApiPerf{{
                              kUInt8,
                              kInt8,
                              kUInt16,
                              kInt16,
                              kUInt32,
                              kInt32,},
                          4, 2}},
            {MicroApiPerf{{kFloat16, kFloat32, kBfloat16}, 5, 2}},
        },
    },
};
PerfParamTableV2::PerfParamTableV2() : PerfParamTableV1() {
  micro_type_2_api_perf_ = kMicroApiPerfTable;
}

const std::vector<MicroApiPerf> &PerfParamTableV2::GetMicroApiPerfTable(const std::string &micro_api_type) const {
  const auto &iter = micro_type_2_api_perf_.find(micro_api_type);
  if (iter == micro_type_2_api_perf_.end()) {
    return PerfParamTable::GetMicroApiPerfTable(micro_api_type);
  }
  return iter->second;
}

Expr PerfParamTableV2::GetVectorFunctionHeadCost() const {
  constexpr int32_t kVectorFunctionHeadCost = 20;
  return CreateExpr(kVectorFunctionHeadCost);
}

std::string PerfParamTableV2::GetApiRegisterVerName() const {
  return "V2";
}
}  // namespace att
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
const std::map<std::string, std::vector<VfInstructPerf>> &PerfParamTableV2::GetVfInstructPerfTable() {
  static const std::map<std::string, std::vector<VfInstructPerf>> kVfInstructPerfTable = {
      {
          kAdd,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32}, 4, 2}},
              {VfInstructPerf{{kFloat32, kFloat16, kBfloat16}, 4, 1}}
          }
      },
      {
          kSub,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32}, 4, 2}},
              {VfInstructPerf{{kFloat32, kFloat16, kBfloat16}, 4, 1}}}},
      {
          kMax,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          }
      },
      {
          kMin,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kAbs,
          {
              {VfInstructPerf{{kFloat16, kFloat32}, 2, 1}},
              {VfInstructPerf{{kInt8, kInt16, kInt32}, 4, 2}},
          },
      },
      {
          kEq,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16, kUInt64, kInt64}, 3, 1}},
          },
      },
      {
          kNe,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16, kUInt64, kInt64}, 3, 1}},
          },
      },
      {
          kLt,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16, kUInt64, kInt64}, 3, 1}},
          },
      },
      {
          kGt,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16, kUInt64, kInt64}, 3, 1}},
          },
      },
      {
          kGe,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16, kUInt64, kInt64}, 3, 1}},
          },
      },
      {
          kLe,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16, kUInt64, kInt64}, 3, 1}},
          },
      },
      {
          kAdds,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 4, 2}},
          },
      },
      {
          kMaxs,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kMins,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kExp,
          {
              {VfInstructPerf{{kFloat16}, 18, 8}},
              {VfInstructPerf{{kFloat32}, 13, 4}},
          },
      },
      {
          kLn,
          {
              {VfInstructPerf{{kFloat16}, 20, 8}},
              {VfInstructPerf{{kFloat32}, 15, 4}},
          },
      },
      {
          kSqrt,
          {
              {VfInstructPerf{{kFloat16}, 19, 8}},
              {VfInstructPerf{{kFloat32}, 14, 4}},
          },
      },
      {
          kMul,
          {
              {VfInstructPerf{{kUInt16, kInt16, kUInt32, kInt32}, 5, 2}},
              {VfInstructPerf{{kFloat16, kFloat32, kBfloat16}, 5, 1}},
          },
      },
      {
          kMuls,
          {
              {VfInstructPerf{{kUInt16, kInt16, kUInt32, kInt32}, 5, 2}},
              {VfInstructPerf{{kFloat16, kFloat32}, 5, 1}},
          },
      },
      {
          kRelu,
          {
              {VfInstructPerf{{kInt32, kFloat16, kFloat32}, 2, 1}},
          },
      },
      {
          kOr,
          {
              {VfInstructPerf{{kUInt8, kInt16, kInt32, kFloat16, kFloat32}, 3, 1}},
          },
      },
      {
          kNeg,
          {
              {VfInstructPerf{{kInt8, kInt16, kInt32}, 4, 2}},
              {VfInstructPerf{{kFloat16, kFloat32}, 2, 1}},
          },
      },
      {
          kTrueDiv,
          {
              {VfInstructPerf{{kFloat16}, 19, 8}},
              {VfInstructPerf{{kFloat32}, 14, 4}},
          },
      },
      {
          kLeakyRelu,
          {
              {VfInstructPerf{{kInt32, kFloat16, kFloat32}, 2, 1}},
          },
      },
      // Cast的数据需要根据输入输出类型分别判断，先粗略计算
      {
          kCast,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32}, 4, 2}},
              {VfInstructPerf{{kFloat16, kFloat32, kBfloat16}, 5, 2}},
          },
      },
      {
          kPor,
          {
              {VfInstructPerf{{kUInt8}, 4, 2}},
          },
      },
      {
          kPsel,
          {
              {VfInstructPerf{{kUInt8}, 4, 2}},
          },
      },
      {
          kPand,
          {
              {VfInstructPerf{{kUInt8}, 4, 2}},
          },
      },
      {
          kVcadd,
          {
              {VfInstructPerf{{kUInt16, kInt16, kUInt32, kInt32}, 13, 1}},
              {VfInstructPerf{{kFloat16}, 21, 1}},
              {VfInstructPerf{{kFloat32}, 19, 1}},
          },
      },
      {
          kVsqz,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 15, 5}},
          },
      },
      {
          kDuplicate,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 8, 1}},
          },
      },
      {
          kCompareScalarNE,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kCompareScalarEQ,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kCompareScalarLT,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kAnd,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kSelect,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kXor,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
      {
          kVshrs,
          {
              {VfInstructPerf{{kUInt8, kInt8, kUInt16, kInt16, kUInt32, kInt32, kFloat16, kFloat32, kBfloat16}, 3, 1}},
          },
      },
  };
  return kVfInstructPerfTable;
}
PerfParamTableV2::PerfParamTableV2() : PerfParamTableV1() {
  vf_instruct_type_2_api_perf_ = GetVfInstructPerfTable();
}

const std::vector<VfInstructPerf> &PerfParamTableV2::GetVfInstructPerfTable(const std::string &vf_instruct_type) const {
  const auto &iter = vf_instruct_type_2_api_perf_.find(vf_instruct_type);
  if (iter == vf_instruct_type_2_api_perf_.end()) {
    return PerfParamTable::GetVfInstructPerfTable(vf_instruct_type);
  }
  return iter->second;
}

Expr PerfParamTableV2::GetVectorFunctionHeadCost() const {
  constexpr int32_t kVectorFunctionHeadCost = 20;
  return CreateExpr(kVectorFunctionHeadCost);
}

Expr PerfParamTableV2::GetOpHeadCost() const {
  constexpr auto kOpHeadCost = 300.0;
  return CreateExpr(kOpHeadCost);
}

std::string PerfParamTableV2::GetApiRegisterVerName() const {
  return "V2";
}
}  // namespace att
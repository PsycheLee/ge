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

#include "ascendc_regbase_perf.h"
namespace att {
namespace ascendcperf_v2 {
/*
// Compare Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T, U, mode>
  Compare(LocalTensor dst, LocalTensor src0, LocalTensor src1, mode, count) {
    VECTOR_REG_WIDTH = 256
    if (sizeof(T) == 8) {
      repeatElm = VECTOR_REG_WIDTH / sizeof(T) * 2
      repeatTime = Ceil(count / repeatElm)
      T = 32
      for (repeatTime) {
        switch(mode):
          case Eq: {
            vf_ins_cmp(eq) * 2
            vf_ins_and
          }
          case Ne: {
            vf_ins_cmp(ne) * 2
            vf_ins_or
          }
          case Gt: {
            vf_ins_cmp(eq)
            vf_ins_cmp(gt) * 2
            vf_ins_sel
          }
          case Ge: {
            vf_ins_cmp(eq)
            vf_ins_cmp(ge) * 2
            vf_ins_sel
          }
          case Lt: {
            vf_ins_cmp(eq)
            vf_ins_cmp(lt) * 2
            vf_ins_sel
          }
          case Le: {
            vf_ins_cmp(eq)
            vf_ins_cmp(le) * 2
            vf_ins_sel
          }
      }
    } else {
      repeatElm = VECTOR_REG_WIDTH / sizeof(T)
      repeatTime = Ceil(count / repeatElm)
      for (repeatTime) {
        vf_ins_cmp(mode)
      }
    }
  }
 */
ge::Status CompareSpecificPerf(const std::string compare_mode, const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Compare mode[%s]: node info is %s.", compare_mode.c_str(), node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  Expr repeat_elm = kRptSizeFloat;
  auto it = kRptEleMap.find(node_info.input_dtype[0]);
  if (it != kRptEleMap.end()) {
    repeat_elm = it->second;
  }
  GE_ASSERT_TRUE(repeat_elm != ge::sym::kSymbolZero);
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  if (node_info.input_dtype[0] == kUInt64 || node_info.input_dtype[0] == kInt64) {
    repeat_elm = repeat_elm * kSymTwo;
    Expr repeat_time = ge::sym::Ceiling(cal_count / repeat_elm);
    GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
           ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
    if (compare_mode == kEq) {
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kEq, kFloat32, max_latency, all_vf_instruct_cost, repeat_time * kSymTwo));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPand, kUInt8, max_latency, all_vf_instruct_cost, repeat_time));
    } else if (compare_mode == kNe) {
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kNe, kFloat32, max_latency, all_vf_instruct_cost, repeat_time * kSymTwo));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPor, kUInt8, max_latency, all_vf_instruct_cost, repeat_time));
    } else if (compare_mode == kGt) {
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kEq, kFloat32, max_latency, all_vf_instruct_cost, repeat_time));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kGt, kFloat32, max_latency, all_vf_instruct_cost, repeat_time * kSymTwo));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPsel, kUInt8, max_latency, all_vf_instruct_cost, repeat_time));
    } else if (compare_mode == kGe) {
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kEq, kFloat32, max_latency, all_vf_instruct_cost, repeat_time));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kGe, kFloat32, max_latency, all_vf_instruct_cost, repeat_time * kSymTwo));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPsel, kUInt8, max_latency, all_vf_instruct_cost, repeat_time));
    } else if (compare_mode == kLt) {
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kEq, kFloat32, max_latency, all_vf_instruct_cost, repeat_time));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kLt, kFloat32, max_latency, all_vf_instruct_cost, repeat_time * kSymTwo));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPsel, kUInt8, max_latency, all_vf_instruct_cost, repeat_time));
    } else {
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kEq, kFloat32, max_latency, all_vf_instruct_cost, repeat_time));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kLe, kFloat32, max_latency, all_vf_instruct_cost, repeat_time * kSymTwo));
      GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kPsel, kUInt8, max_latency, all_vf_instruct_cost, repeat_time));
    }
  } else {
    Expr repeat_time = ge::sym::Ceiling(cal_count / repeat_elm);
    GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
           ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(compare_mode, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  }
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}
ge::Status CompareGEPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  return CompareSpecificPerf(kGe, node_info, perf);
}
ge::Status CompareEQPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  return CompareSpecificPerf(kEq, node_info, perf);
}
ge::Status CompareNEPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  return CompareSpecificPerf(kNe, node_info, perf);
}
ge::Status CompareGTPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  return CompareSpecificPerf(kGt, node_info, perf);
}
ge::Status CompareLEPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  return CompareSpecificPerf(kLe, node_info, perf);
}
ge::Status CompareLTPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  return CompareSpecificPerf(kLt, node_info, perf);
}
}
}  // namespace att

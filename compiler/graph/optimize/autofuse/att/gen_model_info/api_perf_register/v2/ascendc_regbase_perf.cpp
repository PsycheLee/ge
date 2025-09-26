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
RepeatParams CalculateRepeatParams(const std::string &input_dtype, const Expr& cal_count) {
  Expr repeat_elm = kRptSizeFloat;
  auto it = kRptEleMap.find(input_dtype);
  if (it != kRptEleMap.end()) {
    repeat_elm = it->second;
  }
  GE_ASSERT_TRUE(repeat_elm != ge::sym::kSymbolZero, "repeat_elm is [%s].", ge::SymbolicUtils::ToString(repeat_elm).c_str());
  Expr repeat_time = ge::sym::Ceiling(cal_count / repeat_elm);
  return {repeat_elm, repeat_time};
}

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
  GE_ASSERT_TRUE(repeat_elm != ge::sym::kSymbolZero, "repeat_elm is [%s].", ge::SymbolicUtils::ToString(repeat_elm).c_str());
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

/*
// Abs Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Abs(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vabs
    }
  }
 */
ge::Status AbsPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Abs node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAbs, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Exp Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Exp(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vexp
    }
  }
 */
ge::Status ExpPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Exp node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kExp, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Ln Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Ln(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vln
    }
  }
 */
ge::Status LnPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Ln node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kLn, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Sqrt Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Sqrt(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vsqrt
    }
  }
 */
ge::Status SqrtPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Sqrt node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSqrt, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Rsqrt Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Rsqrt(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vsqrt
      vf_ins_vdiv
      vf_ins_vsel
    }
  }
 */
ge::Status RsqrtPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Rsqrt node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSqrt, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kTrueDiv, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSelect, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Div Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Div(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vdiv
    }
  }
 */
ge::Status DivPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Div node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kTrueDiv, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Reciprocal Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Reciprocal(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vdup
      vf_ins_vdiv
    }
  }
 */
ge::Status ReciprocalPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Reciprocal node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kTrueDiv, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Relu Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Relu(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vrelu
    }
  }
 */
ge::Status ReluPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Relu node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kRelu, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Max Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Max(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vmax
    }
  }
 */
ge::Status MaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Max node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMax, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Min Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Min(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vmin
    }
  }
 */
ge::Status MinPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Min node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMin, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Neg Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Neg(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vmuls
    }
  }
 */
ge::Status NegPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Neg node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMuls, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Mean Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Mean(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vmuls
    }
  }
 */
ge::Status MeanPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Mean node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr all_vf_instruct_cost = CreateExpr(0);
  Expr max_latency = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMuls, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Add Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Add(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vadd
    }
  }
 */
ge::Status AddPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Add node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAdd, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Sub Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Sub(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vsub
    }
  }
 */
ge::Status SubPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Sub node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSub, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Mul Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Mul(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vmul
    }
  }
 */
ge::Status MulPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Mul node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMul, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// LeakyRelu Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  LeakyRelu(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vlrelu
    }
  }
 */
ge::Status LeakyReluPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("LeakyRelu node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kLeakyRelu, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Cast Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Cast(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    oneRepSize = VECTOR_REG_WIDTH / (sizeof(src_T) < sizeof(dst_T) ? sizeof(dst_T) : sizeof(src_T))
    repeatTime = Ceil(count / oneRepSize)
    for (repeatTime) {
      if (src_type == int32 && dst_type == half) {
        vf_ins_vcvt(float, src_type)
        vf_ins_vcvt(dst_type, float)
      } else {
        vf_ins_vcvt(dst_type, src_type)
      }
    }
  }
 */
ge::Status CastPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Cast node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  Expr oneRepSize = kRptSizeFloat;
  auto it = kRptEleMap.find(node_info.input_dtype[0]);
  if (it != kRptEleMap.end()) {
    oneRepSize = it->second;
  }
  it = kRptEleMap.find(node_info.output_dtype[0]);
  if (it != kRptEleMap.end()) {
    oneRepSize = ge::sym::Min(oneRepSize, it->second);
  }
  GE_ASSERT_TRUE(oneRepSize != ge::sym::kSymbolZero, "oneRepSize is [%s].", ge::SymbolicUtils::ToString(oneRepSize).c_str());
  Expr repeat_time = ge::sym::Ceiling(cal_count / oneRepSize);
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], oneRepSize is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(oneRepSize).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  if (node_info.input_dtype[0] == kInt32 && node_info.output_dtype[0] == kFloat16) {
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCast, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCast, kFloat32, max_latency, all_vf_instruct_cost, repeat_time));
  } else {
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCast, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  }
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Sum Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Sum(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    oneRepSize = VECTOR_REG_WIDTH / sizeof(T)
    if (count <= oneRepSize) {
      ReduceSumCount(1)
    } else if (count <= oneRepSize) {
      count2 = CeilDiv(count,oneRepSize)
      ReduceSumCount(count2)
      ReduceSumCount(1)
    } else {
      count2 = CeilDiv(count,oneRepSize)
      count3 = CeilDiv(count2,oneRepSize)
      ReduceSumCount(count2)
      ReduceSumCount(count3)
      ReduceSumCount(1)
    }
  }

  ReduceSumCount(repeat) {
    for (repeat) {
      vf_ins_vcadd
    }
  }
 */
ge::Status SumPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Sum node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  Expr oneRepSize = kRptSizeFloat;
  auto it = kRptEleMap.find(node_info.input_dtype[0]);
  if (it != kRptEleMap.end()) {
    oneRepSize = it->second;
  }
  GE_ASSERT_TRUE(oneRepSize != ge::sym::kSymbolZero, "oneRepSize is [%s].", ge::SymbolicUtils::ToString(oneRepSize).c_str());
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  Expr repeat = CreateExpr("reduce_sum_node");
  Expr small_repeat = CreateExpr(1U);
  GELOGD("small_repeat is [%s].", ge::SymbolicUtils::ToString(small_repeat).c_str());
  Expr mid_repeat = ge::sym::Ceiling(cal_count / oneRepSize) + CreateExpr(1U);
  GELOGD("mid_repeat is [%s].", ge::SymbolicUtils::ToString(mid_repeat).c_str());
  Expr large_repeat = ge::sym::Ceiling(ge::sym::Ceiling(cal_count / oneRepSize) / oneRepSize)
                      + ge::sym::Ceiling(cal_count / oneRepSize) + CreateExpr(1U);
  GELOGD("large_repeat is [%s].", ge::SymbolicUtils::ToString(large_repeat).c_str());
  std::shared_ptr<IfCase> branch_small = std::make_shared<IfCase>(small_repeat);
  GE_ASSERT_NOTNULL(branch_small);
  std::shared_ptr<IfCase> branch_mid = std::make_shared<IfCase>(mid_repeat);
  std::shared_ptr<IfCase> branch_large = std::make_shared<IfCase>(large_repeat);
  GE_ASSERT_NOTNULL(branch_mid);
  GE_ASSERT_NOTNULL(branch_large);
  std::shared_ptr<IfCase> branch_not_small = std::make_shared<IfCase>
      (CondType::K_LE, cal_count, oneRepSize * oneRepSize, std::move(branch_mid), std::move(branch_large));
  GE_ASSERT_NOTNULL(branch_not_small);
  TenaryOp tenary_op = TenaryOp(CondType::K_LE, cal_count, oneRepSize, std::move(branch_small), std::move(branch_not_small));
  tenary_op.SetVariable(repeat);
  perf.tenary_ops[repeat] = tenary_op;
  GELOGD("cal_count is [%s], oneRepSize is [%s], repeat is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(oneRepSize).c_str(), ge::SymbolicUtils::ToString(repeat).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kVcadd, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// RemovePad Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  RemovePad(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    for (repeatTime) {
      vf_ins_vsqz
    }
  }
 */
ge::Status RemovePadPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("RemovePad node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kVsqz, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
// Where Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Where(LocalTensor dst, LocalTensor src, count) {
    VECTOR_REG_WIDTH = 256
    repeatElm = VECTOR_REG_WIDTH / sizeof(T)
    repeatTime = Ceil(count / repeatElm)
    vf_ins_vdup * node_info.input_dtype.size()
    for (repeatTime) {
      vf_ins_vcmps_ne
      vf_ins_vsel
    }
  }
 */
ge::Status WherePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Where node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr repeat_time = params.repeat_time;
  Expr repeat_elm = params.repeat_elm;
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(repeat_elm).c_str(), ge::SymbolicUtils::ToString(repeat_time).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost,
                                                   CreateExpr(node_info.input_dtype.size())));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarNE, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSelect, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_time));
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

inline ge::Status ProcessFloatPow(const NodeDetail &node_info, Expr &cal_count, Expr &max_latency, Expr &all_vf_instruct_cost) {
  Expr eleCountPerVL = kRptSizeFloat;
  Expr repeatTimes = ge::sym::Ceiling(cal_count / eleCountPerVL);
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(eleCountPerVL).c_str(), ge::SymbolicUtils::ToString(repeatTimes).c_str());
  if (node_info.input_dtype[0] != kFloat32) {
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCast, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, CreateExpr(kNumTwo)));
  }
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarEQ, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes * CreateExpr(kNumSix)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarLT, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes * CreateExpr(kNumTwo)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes * CreateExpr(kNumSix)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kXor, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSelect, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes * CreateExpr(kNumFive)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAnd, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kNeg, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kNe, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeatTimes));
  return ge::SUCCESS;
}

inline ge::Status ProcessIntegerPow(const NodeDetail &node_info, Expr &cal_count, Expr &max_latency, Expr &all_vf_instruct_cost) {
  Expr dataSize = ge::sym::kSymbolZero;
  auto it = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  if (it != kDataTypeSizeMap.end()) {
    dataSize = it->second;
  }
  GE_ASSERT_TRUE(dataSize != ge::sym::kSymbolZero, "dataSize is [%s].", ge::SymbolicUtils::ToString(dataSize).c_str());
  Expr maxLoop = dataSize * CreateExpr(8);
  RepeatParams params = CalculateRepeatParams(node_info.input_dtype[0], cal_count);
  Expr eleCountPerVL = params.repeat_elm;
  Expr repeat_times = params.repeat_time;
  GELOGD("cal_count is [%s], repeat_elm is [%s], repeat_time is [%s].", ge::SymbolicUtils::ToString(cal_count).c_str(),
         ge::SymbolicUtils::ToString(eleCountPerVL).c_str(), ge::SymbolicUtils::ToString(repeat_times).c_str());
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, CreateExpr(1)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kMul, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * maxLoop * CreateExpr(kNumTwo)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * maxLoop));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kAnd, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * maxLoop));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarEQ, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * maxLoop));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSelect, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * maxLoop));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kVshrs, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * maxLoop));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarEQ, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times * CreateExpr(kNumTwo)));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times));
  GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSelect, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times));
  if (node_info.input_dtype[0] == kInt8 || node_info.input_dtype[0] == kInt16 || node_info.input_dtype[0] == kInt32) {
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarNE, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times));
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kCompareScalarLT, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times));
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kDuplicate, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times));
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(kSelect, node_info.input_dtype[0], max_latency, all_vf_instruct_cost, repeat_times));
  }
  return ge::SUCCESS;
}

/*
// Pow Regbase版本伪代码(忽略Reg与UB间的搬运开销)
  template <T>
  Pow(LocalTensor dst, LocalTensor src, count) {
    if (Float: float, half, bfloat16) {
      eleCountPerVL = 256 / sizeof(float)
      repeatTimes = Ceil(count / eleCountPerVL)
      for (repeatTimes) {
        if (node_info.input_dtype[0] != float32) {
          vf_ins_vcvt * 2
        }
        vf_ins_vcmps_eq * 6
        vf_ins_vcmps_lt * 2
        vf_ins_vdup * 6
        vf_ins_vxor
        vf_ins_vsel * 5
        vf_ins_vand
        vf_ins_vneg
        vf_ins_vcmp_ne
      }
    }
    if (Integer: uint8, int8, uint16, int16, uint32, int32) {
      maxLoop = sizeof(T) * 8
      VECTOR_REG_WIDTH = 256
      eleCountPerVL = VECTOR_REG_WIDTH / sizeof(T)
      repeatTime = Ceil(count / eleCountPerVL)
      vf_ins_vdup
      for (repeatTime) {
        for (maxLoop) {
          vf_ins_vmul * 2
          vf_ins_vdup
          vf_ins_vand
          vf_ins_vcmps_eq
          vf_ins_vsel
          vf_ins_vshrs
        }
        vf_ins_vcmps_eq * 2
        vf_ins_vdup
        vf_ins_vsel
        if (supportType: int8, int16, int32) {
          vf_ins_vcmps_ne
          vf_ins_vcmps_lt
          vf_ins_vdup
          vf_ins_vsel
        }
      }
    }
  }
 */
ge::Status PowPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  GELOGD("Pow node info is %s.", node_info.ToString().c_str());
  Expr cal_count = node_info.input_dims[kNumZero];
  Expr max_latency = CreateExpr(0);
  Expr all_vf_instruct_cost = CreateExpr(0);
  if (node_info.input_dtype[0] == kFloat16 || node_info.input_dtype[0] == kFloat32 || node_info.input_dtype[0] == kBfloat16) {
    GE_ASSERT_SUCCESS(ProcessFloatPow(node_info, cal_count, max_latency, all_vf_instruct_cost));
  } else {
    GE_ASSERT_SUCCESS(ProcessIntegerPow(node_info, cal_count, max_latency, all_vf_instruct_cost));
  }
  Expr res = VfPerfUtils::GetVFHeadCost() + max_latency + all_vf_instruct_cost;
  res.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}
}
}  // namespace att

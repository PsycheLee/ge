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
#include "graph/symbolizer/symbolic_utils.h"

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
static const std::string kCopy = "Copy";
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
static const std::string kGather = "Gather";
static const std::string kGatherMask = "GatherMask";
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
static const std::string kRemovePad = "RemovePad";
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
static const std::string kGe = "Ge";
static const std::string kEq = "Eq";
static const std::string kNe = "Ne";
static const std::string kGt = "Gt";
static const std::string kLe = "Le";
static const std::string kLt = "Lt";
// 工具场景使用API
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
  {"int8", CreateExpr(32)},
  {"uint8", CreateExpr(32)},
  {"float16", CreateExpr(16)},
  {"bfloat16", CreateExpr(16)},
  {"uint16", CreateExpr(16)},
  {"int16", CreateExpr(16)},
  {"float32", CreateExpr(8)},
  {"uint32", CreateExpr(8)},
  {"int32", CreateExpr(8)},
  {"uint64", CreateExpr(4)},
  {"int64", CreateExpr(4)},
};

static const std::map<std::string, Expr> kRptEleMap = {
  {"int8", CreateExpr(256)},
  {"uint8", CreateExpr(256)},
  {"float16", CreateExpr(128)},
  {"uint16", CreateExpr(128)},
  {"int16", CreateExpr(128)},
  {"float32", CreateExpr(64)},
  {"uint32", CreateExpr(64)},
  {"int32", CreateExpr(64)},
  {"uint64", CreateExpr(32)},
  {"int64", CreateExpr(32)},
};

const std::map<std::string, Expr> kBrcbRepeatMap = {
  {"int8", CreateExpr(254U)},
  {"uint8", CreateExpr(254U)},
  {"float16", CreateExpr(254U)},
  {"float32", CreateExpr(255U)},
  {"uint16", CreateExpr(254U)},
  {"int16", CreateExpr(254U)},
  {"uint32", CreateExpr(255U)},
  {"int32", CreateExpr(255U)},
  {"uint64", CreateExpr(255U)},
  {"int64", CreateExpr(255U)},
};

const int32_t kCaseDefault = 0;
const int32_t kCaseOne = 1;
const int32_t kCaseTwo = 2;
const int32_t kCaseThree = 3;
const uint64_t kDimZero = 0U;
const uint64_t kDimOne = 1U;
const uint64_t kDimTwo = 2U;
const uint64_t kDimThree = 3U;
const uint64_t kDmaMaxLen = 2U;
const uint64_t kAxisIndex3 = 3U;
const uint64_t kLoadSizeThres = 25000U;
const auto kLoadExprThres = CreateExpr(25000U);
const auto kNd2NzStartCost = CreateExpr(210U);
const auto kMte1StartCost = CreateExpr(26U);
const auto kHeadCost = CreateExpr(4U);
const auto kInitA = CreateExpr(1U);
const auto kInitB = CreateExpr(1U);
const auto kBlkSize = CreateExpr(32U);
const auto kTempBufSize = CreateExpr(8192U);
const auto kBrcbSize = CreateExpr(8U);
const auto kMaxRepeatTime = CreateExpr(255U);
const auto kSymTwo = CreateExpr(2U);
const auto kSymEight = CreateExpr(8U);
const auto kSymFifteen = CreateExpr(15U);
const auto kSymSixteen = CreateExpr(16U);
const auto kSymPowerofSeven = CreateExpr(128U);
const auto kSymPowerofEight = CreateExpr(256U);

namespace {
inline std::string GetNodeOutTensorName(const ge::AscNodePtr &node, const uint32_t tensor_index) {
  return (node != nullptr) ? (node->GetName() + "_output_" + std::to_string(tensor_index)) : "nil_out";
}

void UpdateContinousIdx(size_t idx, const std::vector<Expr> &strides, const std::vector<Expr> &repeats,
                        std::vector<bool> &is_continuous) {
  size_t cur = idx - 1UL;
  Expr cur_axis_stride = repeats[idx] * strides[idx];
  while (cur >= 1UL && strides[cur] == 0) {
    --cur;
  }
  if (strides[cur] != 0 && cur_axis_stride != strides[cur]) {
    is_continuous[idx] = false;
  }
}

bool IsLoadStore(const std::string &op_type) {
  static const std::set<std::string> kOpType = {
    kMoveGmToUb,
    kMoveUbToGm
  };
  return kOpType.find(op_type) != kOpType.end();
}

void UpdateIsContinous(const std::vector<Expr> &repeats, const std::vector<Expr> &strides,
                       std::vector<bool> &is_continuous) {
  GELOGD("tensor repeats is {%s}.", GetVecString(repeats).c_str());
  GELOGD("tensor strides is {%s}.", GetVecString(strides).c_str());
  for (size_t i = (repeats.size() - 1UL); i >= 1UL; --i) {
    // 判断哪些轴是非连续轴
    if (strides[i] == 0) {
      continue;
    }
    UpdateContinousIdx(i, strides, repeats, is_continuous);
  }
}

void UpdateTensorDim(const std::string &op_type, const std::vector<bool> is_continuous,
                     const std::vector<Expr> &org_dims, TensorShapeInfo &tensor) {
  for (size_t i = 1UL; i <= (tensor.repeats.size() - 1UL); ++i) {
    Expr product = tensor.dims.back();
    if (is_continuous[i]) {
      // 连续轴的dim使用合并原始轴后的两个dim乘积
      product = org_dims[i] * product;
      GELOGD("Got continuous axis[%zu], dim[%s] * [%s] = [%s]", i, ge::SymbolicUtils::ToString(org_dims[i]).c_str(),
              ge::SymbolicUtils::ToString(tensor.dims.back()).c_str(),
              ge::SymbolicUtils::ToString(product).c_str());
      tensor.dims.pop_back();
    } else {
      // 非连续轴的dim使用stride
      size_t cur = i - 1UL;
      while (cur >= 1UL && tensor.strides[cur] == 0) {
        --cur;
      }
      if (IsLoadStore(op_type)) {
        product = org_dims[i];
      } else {
        product = tensor.strides[cur];
      }
      GELOGD("Got non-continuous axis[%zu], dim[%s]", i, ge::SymbolicUtils::ToString(product).c_str());
    }
    tensor.dims.emplace_back(product);
  }
}

/** 举例:
  repeats为{z0Tb_size, z0t_size, 2, 10,};
  strides为{(20 * z0t_size, 20, 10, 1,};
  vectorized_axis为{z0t, z2, z3};
  考虑非连续场景:
  vectorized_stride为{32, 16, 1}  非连续场景
  连续标记为{true, true, false} {跳过,    32等于16*2,        16不等于10*2}
                                        z0t_size与z1合轴  z1与z2不合轴
  考虑连续场景:
  vectorized_stride为{20, 10, 1}  连续场景
  连续标记为{true, true, true}  {跳过     20等于10*2,        10不等于1*2}
                                        z0t_size与z1合轴  z1与z2合轴
  reduce场景:reduce轴会断掉连续轴的合并
 **/
ge::Status MergeTensorContinuousDims(const std::string &op_type, const std::string &tensor_name,
                                     TensorShapeInfo &tensor) {
  Expr axis_size;
  std::vector<Expr> org_dims; // 原始的dim
  GE_ASSERT_TRUE(!tensor.repeats.empty());
  GE_ASSERT_TRUE(tensor.repeats.size() == tensor.strides.size());
  // 使用repeat和stride重新初始化dims
  tensor.dims.clear();
  size_t vectorized_size = tensor.repeats.size();
  std::vector<bool> is_continuous(vectorized_size, true);
  for (size_t i = 0UL; i < vectorized_size; ++i) {
    org_dims.emplace_back(tensor.repeats[i]);
  }
  if (org_dims.empty()) {
    org_dims.emplace_back(ge::sym::kSymbolOne);
  } else {
    UpdateIsContinous(tensor.repeats, tensor.strides, is_continuous);
    if (IsLoadStore(op_type)) {
      UpdateIsContinous(tensor.repeats, tensor.input_strides, is_continuous);
    }
    tensor.dims.emplace_back(org_dims[0]);
    UpdateTensorDim(op_type, is_continuous, org_dims, tensor);
  }
  GELOGD("Tensor[%s] shape info: merge dims:%s, org dims:%s, continuous:%s", tensor_name.c_str(),
         tensor.GetDimExpr().c_str(), GetVecString(org_dims).c_str(), ge::ToString(is_continuous).c_str());
  return ge::SUCCESS;
}

ge::Status UpdateTenary(PerfOutputInfo &perf_res, PerfOutputInfo &output_res) {
  Expr cur_var;
  std::vector<std::pair<Expr, Expr>> replace_vars;
  for (const auto &pair : perf_res.tenary_ops) {
    std::string cur_name = Str(pair.first);
    GetPerfVar(cur_name, cur_var, output_res.tenary_ops);
    replace_vars.emplace_back(std::make_pair(pair.first, cur_var));
    output_res.tenary_ops[cur_var] = pair.second;
    output_res.tenary_ops[cur_var].SetVariable(cur_var);
  }
  for (const auto &pair : perf_res.pipe_res) {
    output_res.pipe_res[pair.first] = pair.second.Replace(replace_vars);
  }
  perf_res.pipe_res = output_res.pipe_res;
  return ge::SUCCESS;
}
}

namespace ascendcperf {
ge::Status GetStoreCase(const NodeDetail &node_info, Expr &case1, Expr &case2, int32_t &use_case) {
  size_t dim_size = node_info.input_dims.size();
  auto iter1 = kBlkEleMap.find(node_info.input_dtype);
  GE_ASSERT_TRUE(iter1 != kBlkEleMap.end());
  Expr blocklen = node_info.input_dims[dim_size - 1UL];
  Expr blkelem = iter1->second;
  if (blocklen.IsConstExpr()) {
    int32_t blklen;
    int32_t elelen;
    blocklen.GetConstValue(blklen);
    blkelem.GetConstValue(elelen);
    if (blklen % elelen == 0) {
      use_case = kCaseOne;
    } else if (blklen > elelen) {
      use_case = kCaseTwo;
    } else {
      use_case = kCaseThree;
    }
  } else {
    use_case = kCaseDefault;
    case1 = ge::sym::Mod(blocklen, blkelem);
    case2 = blocklen - blkelem;
  }
  return ge::SUCCESS;
}

ge::Status GetLoadCase(const NodeDetail &node_info, Expr &data_size, int32_t &use_case) {
  auto dims = node_info.input_dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
  GELOGD("Data type is [%s].", node_info.input_dtype.c_str());
  auto iter1 = kBlkEleMap.find(node_info.input_dtype);
  GE_ASSERT_TRUE(iter1 != kBlkEleMap.end());
  data_size = dim_product * (kBlkSize / iter1->second);
  if (data_size.IsConstExpr()) {
    uint64_t datasize;
    data_size.GetConstValue(datasize);
    if (datasize >= kLoadSizeThres) {
      use_case = kCaseOne;
    } else {
      use_case = kCaseTwo;
    }
  } else {
    use_case = kCaseDefault;
  }
  return ge::SUCCESS;
}

ge::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_small_blk;
  Expr data_size;
  int32_t use_case;
  GELOGD("Dma with Load, input_dtype:[%s], output_dtype:[%s], dim_info:{%s}.", node_info.input_dtype.c_str(),
        node_info.output_dtype.c_str(), GetVecString(node_info.input_dims).c_str());
  GE_ASSERT_SUCCESS(GetPerf(kMoveGmToUb, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res_normal));
  GE_ASSERT_SUCCESS(GetPerf(kMoveGmToUb + "SmallBlk", node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res_small_blk));
  GE_ASSERT_SUCCESS(GetLoadCase(node_info, data_size, use_case));
  if (use_case == kCaseOne) {
    perf.pipe_res[PipeType::AIV_MTE2] = res_normal;
  } else if (use_case == kCaseTwo) {
    perf.pipe_res[PipeType::AIV_MTE2] = res_small_blk;
  } else {
    Expr res = CreateExpr("load_node");
    TenaryOp tenary_op = TenaryOp(CondType::K_LT, data_size, kLoadExprThres, res_small_blk, res_normal);
    tenary_op.SetVariable(res);
    perf.tenary_ops[res] = tenary_op;
    perf.pipe_res[PipeType::AIV_MTE2] = res;
  }
  return ge::SUCCESS;
}

ge::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_large_blk;
  Expr res_small_blk;
  Expr case1;
  Expr case2;
  int32_t use_case;
  GELOGD("Dma with store, input_dtype:[%s], output_dtype:[%s], dim_info:{%s}.", node_info.input_dtype.c_str(),
          node_info.output_dtype.c_str(), GetVecString(node_info.input_dims).c_str());
  GE_ASSERT_SUCCESS(GetPerf(kMoveUbToGm, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res_normal));
  GE_ASSERT_SUCCESS(GetStoreCase(node_info, case1, case2, use_case));
  GE_ASSERT_SUCCESS(GetPerf(kMoveUbToGm + "LargeBlk", node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res_large_blk));
  GE_ASSERT_SUCCESS(GetPerf(kMoveUbToGm + "SmallBlk", node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res_small_blk));
  if (use_case == kCaseOne) {
    perf.pipe_res[PipeType::AIV_MTE3] = res_normal;
  } else if (use_case == kCaseTwo) {
    perf.pipe_res[PipeType::AIV_MTE3] = res_large_blk;
  } else if (use_case == kCaseThree) {
    perf.pipe_res[PipeType::AIV_MTE3] = res_small_blk;
  } else {
    Expr res = CreateExpr("store_node");
    std::shared_ptr<IfCase> branch_a = std::make_shared<IfCase>(res_normal);
    GE_ASSERT_NOTNULL(branch_a);
    std::shared_ptr<IfCase> branch_b_1 = std::make_shared<IfCase>(res_small_blk);
    std::shared_ptr<IfCase> branch_b_2 = std::make_shared<IfCase>(res_large_blk); // Store大于32B非对齐场景需要重新拟合
    GE_ASSERT_NOTNULL(branch_b_1);
    GE_ASSERT_NOTNULL(branch_b_2);
    std::shared_ptr<IfCase> branch_b = std::make_shared<IfCase>(CondType::K_LT, case2, CreateExpr(0), std::move(branch_b_1), std::move(branch_b_2));
    GE_ASSERT_NOTNULL(branch_b);
    TenaryOp tenary_op = TenaryOp(CondType::K_EQ, case1, CreateExpr(0), std::move(branch_a), std::move(branch_b));
    tenary_op.SetVariable(res);
    perf.tenary_ops[res] = tenary_op;
    perf.pipe_res[PipeType::AIV_MTE3] = res;
  }
  return ge::SUCCESS;
}

/*
Absapi的性能公式：
  float16: (0.0077 * data_size + 20.0153) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0147 * data_size + 20.0592) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status AbsPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kAbs, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Addsapi的性能公式：
  float16: (0.0071 * data_size + 22.0938) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0141 * data_size + 22.0936) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status AddsPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kAdds, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Addapi的性能公式：
  float16: (0.0103 * data_size + 22.2173) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0206 * data_size + 23.2225) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status AddPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kAdd, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Andapi的性能公式：
  float16: (0.0107 * data_size + 17.1393) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0112 * data_size + 17.5611) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status AndPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kAnd, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
BlockReduceMaxapi的性能公式：
  float16: (0.0547 * data_size + 18.0042) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0198 * data_size + 16.7401) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status BlockReduceMaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kBlockReduceMax, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
BlockReduceMinapi的性能公式：
  float16: (0.0547 * data_size + 18.0092) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0198 * data_size + 16.7413) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status BlockReduceMinPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kBlockReduceMin, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Brcbapi的性能公式：
  float16: (0.0074 * data_size + 13.0572) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0146 * data_size + 13.0732) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status BrcbPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kBrcb, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Castapi的性能公式：
  fp16touint8: (0.0083 * data_size + 19.9408) * 调用次数 + 37.37(PIPE头开销)
  fp16tofp32: (0.0147 * data_size + 20.1204) * 调用次数 + 37.37(PIPE头开销)
  fp32tofp16: (0.0087 * data_size + 20.4393) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CastPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCast, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CopyUbtoUbapi的性能公式：
  fp16: (0.0076 * data_size + 11.6372) * 调用次数 + 37.37(PIPE头开销)
  fp32: (0.0152 * data_size + 11.6372) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CopyUbtoUbPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCopyUbtoUb, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CopyUbapi的性能公式：
  fp16: (0.0078 * data_size + 13.0049) * 调用次数 + 37.37(PIPE头开销)
  fp32: (0.0157 * data_size + 12.9966) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CopyPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCopy, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CompareScalarEQapi的性能公式：
  float16: (0.0084 * data_size + 21.9204) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0160 * data_size + 21.9749) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CompareScalarEQPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCompareScalarEQ, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CompareScalarGEapi的性能公式：
  float16: (0.0086 * data_size + 21.9025) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0161 * data_size + 21.9643) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CompareScalarGEPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCompareScalarGE, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CompareScalarGTapi的性能公式：
  float16: (0.0084 * data_size + 21.9200) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0160 * data_size + 21.9712) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CompareScalarGTPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCompareScalarGT, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CompareScalarLEapi的性能公式：
  float16: (0.0084 * data_size + 21.9210) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0161 * data_size + 21.9722) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CompareScalarLEPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCompareScalarLE, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
CompareScalarNEapi的性能公式：
  float16: (0.0084 * data_size + 21.9114) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0161 * data_size + 22.9690) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status CompareScalarNEPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kCompareScalarNE, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Divapi的性能公式：
  float16: (0.0460 * data_size + 29.1233) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0454 * data_size + 29.0892) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status DivPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kDiv, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Duplicateapi的性能公式：
  float16: (0.0078 * data_size + 16.9993) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0156 * data_size + 16.9965) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status DuplicatePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kDuplicate, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Erfapi的性能公式：
  注意：Erf为高阶api，可以被视作为多个mins,maxs,mul,adds,muls算子的组合
  float16: (0.6996 * data_size + 478.4175) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.6038 * data_size + 458.2933) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status ErfPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kErf, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Expapi的性能公式：
  float16: (0.0311 * data_size + 28.0144) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0307 * data_size + 28.0376) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status ExpPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kExp, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Gatherapi的性能公式：
  float16: (0.1873 * data_size + 17.0248) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1875 * data_size + 15.0000) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status GatherPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kGather, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Gathermaskapi的性能公式：
  float16: (0.0156 * data_size + 14.0242) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0313 * data_size + 14.0207) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status GatherMaskPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kGatherMask, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Maxsapi的性能公式：
  float16: (0.0071 * data_size + 20.0912) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0141 * data_size + 20.0887) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status MaxsPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kMaxs, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Maxapi的性能公式：
  float16: (0.0111 * data_size + 20.1200) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0215 * data_size + 20.1333) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status MaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kMax, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Minsapi的性能公式：
  float16: (0.0071 * data_size + 20.0896) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0142 * data_size + 20.0876) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status MinsPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kMins, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Minapi的性能公式：
  float16: (0.0111 * data_size + 20.1104) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0215 * data_size + 20.1271) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status MinPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kMin, node_info.input_dtype, node_info.output_dtype, node_info.output_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Mulsapi的性能公式：
  float16: (0.0071 * data_size + 23.1006) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0142 * data_size + 23.0966) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status MulsPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kMuls, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Mulapi的性能公式：
  float16: (0.0110 * data_size + 23.1243) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0206 * data_size + 23.2291) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status MulPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kMul, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Orapi的性能公式：
  uint16: (0.0132 * data_size + 12.4018) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status OrPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kOr, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Reciprocalapi的性能公式：
  float16: (0.0078 * data_size + 21.0076) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0146 * data_size + 21.0639) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status ReciprocalPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kReciprocal, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Reluapi的性能公式：
  float16: (0.0077 * data_size + 20.0173) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0154 * data_size + 20.0189) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status ReluPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kRelu, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Rsqrtapi的性能公式：
  float16: (0.0071 * data_size + 21.0970) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0143 * data_size + 21.0979) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status RsqrtPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kRsqrt, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Selectapi的性能公式：
  float16: (0.0118 * data_size + 45.9656) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0229 * data_size + 43.9906) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status SelectPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kSelect, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Sigmoidapi的性能公式：
  Sigmoid是一个高阶公式，本质上调用了多次Muls,Exp,Adds,Duplicate,Div
  float16: (0.1011 * data_size + 116.0436) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1256 * data_size + 115.9747) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status SigmoidPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kSigmoid, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Signapi的性能公式：
  调用了muls, abs, adds, div四个基础算子
  float16: (0.0855 * data_size + 119.0821) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1701 * data_size + 119.0656) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status SignPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kSign, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Sqrtapi的性能公式：
  float16: (0.0312 * data_size + 29.0056) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0313 * data_size + 28.9961) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status SqrtPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kSqrt, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Subapi的性能公式：
  float16: (0.0107 * data_size + 22.1226) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.0213 * data_size + 22.1254) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status SubPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kSub, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
Tanhapi的性能公式：
  高阶api，half额外包含两个Cast算子，包含mins,maxs,muls,exp,两次adds, 一次div
  float16: (0.1976 * data_size + 181.6919) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1570 * data_size + 153.9298) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status TanhPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kTanh, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
WholeReduceSumapi的性能公式：
  float16: (0.0547 * data_size + 35.0021) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1094 * data_size + 32.0029) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status WholeReduceSumPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kWholeReduceSum, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
WholeReduceMaxapi的性能公式：
  float16: (0.0547 * data_size + 21.0027) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1094 * data_size + 20.0051) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status WholeReduceMaxPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kWholeReduceMax, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}

/*
WholeReduceMinapi的性能公式：
  float16: (0.0547 * data_size + 21.0056) * 调用次数 + 37.37(PIPE头开销)
  float32: (0.1094 * data_size + 20.0068) * 调用次数 + 37.37(PIPE头开销)
*/
ge::Status WholeReduceMinPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res;
  GE_ASSERT_SUCCESS(GetPerf(kWholeReduceMin, node_info.input_dtype, node_info.output_dtype, node_info.input_dims, res));
  perf.pipe_res[PipeType::AIV_VEC] = res;
  return ge::SUCCESS;
}
}

Perf GetPerfFunc(const std::string &op_type) {
  return EvalCosts::Instance().GetFunc(op_type);
}

ge::Status CopyPerf(const std::string &op_type, uint32_t data_type_size, const std::vector<Expr> &dims, const Expr &dim_product, Expr &res) {
  GE_ASSERT_TRUE(!dims.empty());
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(kSymPowerofEight, dens);
  res = Mul(cycles, weight);
  return ge::SUCCESS;
}

ge::Status MoveL2ToL1Api([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr res;
  GE_ASSERT_SUCCESS(CopyPerf(kMoveL2ToL1, input_shapes[0].data_type_size, output_shapes[0].dims, dim_product, res));
  perf_res.pipe_res[PipeType::AICORE_MTE2] = res;
  return ge::SUCCESS;
}

ge::Status MoveL0cToL2Api([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr res;
  GE_ASSERT_SUCCESS(CopyPerf(kMoveL0cToL2, input_shapes[0].data_type_size, dims, dim_product, res));
  perf_res.pipe_res[PipeType::AIC_FIXPIPE] = res;
  return ge::SUCCESS;
}

ge::Status MoveL0cToGmApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  auto dims = output_shapes[0].dims;
  auto input_dims = input_shapes[0].dims;
  Expr dim_product = accumulate(input_dims.begin(), input_dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr res;
  GE_ASSERT_SUCCESS(CopyPerf(kMoveL0cToGm, input_shapes[0].data_type_size, dims, dim_product, res));
  perf_res.pipe_res[PipeType::AIC_FIXPIPE] = res;
  return ge::SUCCESS;
}

ge::Status MoveGmtoL1Api([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  auto data_type_size = input_shapes[0].data_type_size;
  auto dims = output_shapes[0].dims;
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  GE_ASSERT_TRUE(!dims.empty());
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(kMoveGmToL1));
  cycles = Add(cycles, kNd2NzStartCost);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(kSymPowerofEight, dens);
  perf_res.pipe_res[PipeType::AICORE_MTE2] = Mul(cycles, weight);
  return ge::SUCCESS;
}

ge::Status MovefromL1Perf(const std::string &op_type, uint32_t data_type_size, const std::vector<Expr> &dims, Expr &res) {
  GE_ASSERT_TRUE(!dims.empty());
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kBandwidthMap.at(op_type));
  cycles = Add(cycles, kMte1StartCost);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(kSymPowerofEight, dens);
  res = Mul(cycles, weight);
  return ge::SUCCESS;
}

ge::Status MoveL1toL0aApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  Expr res;
  GE_ASSERT_SUCCESS(MovefromL1Perf(kMoveL1ToL0a, input_shapes[0].data_type_size, output_shapes[0].dims, res));
  perf_res.pipe_res[PipeType::AICORE_MTE1] = res;
  return ge::SUCCESS;
}

ge::Status MoveL1toL0bApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  Expr res;
  GE_ASSERT_SUCCESS(MovefromL1Perf(kMoveL1ToL0b, input_shapes[0].data_type_size, output_shapes[0].dims, res));
  perf_res.pipe_res[PipeType::AICORE_MTE1] = res;
  return ge::SUCCESS;
}

ge::Status CubeCompute([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                  [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                  [[maybe_unused]]const ge::AscNodePtr &node,
                  PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(input_shapes.size() >= 2U && !output_shapes.empty());
  auto a_shape = input_shapes[0].dims;
  auto b_shape = input_shapes[1].dims;
  auto output_dims = output_shapes[0].dims;
  Expr res = CreateExpr(1);
  if (a_shape.size() >= 2U) {
    for (uint32_t i = 0U; i < a_shape.size(); i++) {
      auto length = input_shapes[0].dims[i];
      res = Mul(res, Div(Add(length, kSymFifteen), kSymSixteen));
    }
    for (uint32_t i = 1U; i < b_shape.size(); i++) {
      auto length = input_shapes[1].dims[i];
      res = Mul(res, Div(Add(length, kSymFifteen), kSymSixteen));
    }
  }
  perf_res.pipe_res[PipeType::AICORE_CUBE] = res;
  return ge::SUCCESS;
}

ge::Status VectorCompute([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  auto dims = input_shapes[0].dims.size() >= output_shapes[0].dims.size() ?
              input_shapes[0].dims : output_shapes[0].dims;
  auto data_type_size = input_shapes[0].data_type_size > output_shapes[0].data_type_size ?
                        input_shapes[0].data_type_size : output_shapes[0].data_type_size;
  GE_ASSERT_TRUE(!dims.empty());
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  Expr data_size = Mul(dim_product, CreateExpr(data_type_size));
  auto cycles = Div(data_size, kSymPowerofSeven);
  Expr dens = Sub(Mul(dims.back(), kInitA), kInitB);
  if (dens == 0) {
    dens = CreateExpr(1);
  }
  auto weight = Div(kSymPowerofEight, dens);
  cycles = Mul(cycles, weight);
  perf_res.pipe_res[PipeType::AIV_VEC] = Add(cycles, kHeadCost);
  return ge::SUCCESS;
}

ge::Status MatmulCompute([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
#ifdef FORMULAS_PERF
  GE_ASSERT_TRUE(input_shapes.size() >= 2U && !output_shapes.empty());
  auto a_shape = input_shapes[0].dims;
  auto b_shape = input_shapes[1].dims;
  auto c_shape = output_shapes[0].dims;
  auto input_size = a_shape.size();
  auto output_size = c_shape.size();
  GE_ASSERT_TRUE((input_size >= 2U) && (output_size >= 2U), "MatMul input/output shape is not valid.");
  auto m = c_shape[output_size - 2U];
  auto k = a_shape[input_size - 1U];
  auto n = c_shape[output_size - 1U];
  m = Div(m, kSymSixteen);
  k = Div(k, kSymSixteen);
  n = Div(n, kSymSixteen);
  auto bw_gm = CreateExpr(4.7087f);
  auto bw_l2 = CreateExpr(62.2890f);
  auto alpha_a = CreateExpr(0.9504f);
  auto beta_a = CreateExpr(20.0944f);
  auto gamma_a = CreateExpr(1.2069f);
  auto alpha_b = CreateExpr(0.8999f);
  auto beta_b = CreateExpr(0.3985f);
  auto gamma_b = CreateExpr(0.9217f);
  auto factor_a = Add(Mul(k, gamma_a), CreateExpr(0.0000000014f));
  auto factor_b = Add(Mul(n, gamma_b), CreateExpr(0.0000000026f));
  auto repeat_a = Add(Mul(n, alpha_a), beta_a);
  auto repeat_b = Add(Mul(m, alpha_b), beta_b);
  auto load_a_gm = Div(Mul(m, k), bw_gm);
  auto load_a_l2 = Mul(Div(Mul(m, k), bw_l2), repeat_a);
  auto load_b_gm = Div(Mul(k, n), bw_gm);
  auto load_b_l2 = Mul(Div(Mul(k, n), bw_l2), repeat_b);
  auto mte2_cycle = Add(Mul(Add(load_a_gm, load_a_l2), factor_a), Mul(Add(load_b_gm, load_b_l2), factor_b));
  auto ratio_m = Mul(m, CreateExpr(0.005784f));
  auto ratio_n = Mul(n, CreateExpr(0.003456f));
  auto ratio_k = Mul(k, CreateExpr(0.009211f));
  auto ratio_a = Div(Mul(m, k), CreateExpr(37316800400.0f));
  auto ratio_b = Div(Mul(n, k), CreateExpr(172892216000.0f));
  auto ratio_c = Div(Mul(m, n), CreateExpr(87941155700.0f));
  auto ratio = Add(Add(ratio_a, ratio_b), ratio_c);
  ratio = Add(ratio, Add(Add(ratio_m, ratio_n), ratio_k));
  perf_res.pipe_res[PipeType::AIC_MTE2] = Div(mte2_cycle, ratio);
#else
  auto func_key = GetPerfFuncKey(kMatMul, input_shapes, output_shapes);
  perf_res.pipe_res[PipeType::AIC_MTE2] = CreateExpr(func_key);
#endif
  return ge::SUCCESS;
}

ge::Status GetDatasize(const TensorShapeInfo &shape, 
                  Expr &dim_product) {
  auto dims = shape.dims;
  GE_ASSERT_TRUE(!dims.empty());
  dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return ge::sym::Mul(a, b); });
  return ge::SUCCESS;
}

ge::Status DropoutCompute([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]]const ge::AscNodePtr &node,
                    PerfOutputInfo &perf_res) {
  (void)output_shapes;
  Expr dim_product;
  Expr t = CreateExpr(50.05f);
  Expr c = CreateExpr(0.99f);
  Expr h = CreateExpr(74.52f);
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  GE_ASSERT_SUCCESS(GetDatasize(input_shapes[0], dim_product));
  auto cycles = Div(dim_product, t);
  cycles = Mul(cycles, c);
  perf_res.pipe_res[PipeType::AIV_VEC] = Add(cycles, h);
  return ge::SUCCESS;
}

ge::Status SoftmaxFlashV2([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                      [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                      [[maybe_unused]]const ge::AscNodePtr &node,
                      PerfOutputInfo &perf_res) {
  (void)output_shapes;
  Expr t = CreateExpr(0.89f);
  Expr a = CreateExpr(6.14f);
  Expr b = CreateExpr(-5.60f);
  Expr c = CreateExpr(0.06f);
  Expr h = CreateExpr(44.39f);
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  auto dims = input_shapes[0].dims;
  GE_ASSERT_TRUE(!dims.empty());
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
  auto cycles = Div(dim_product, t);
  auto weight = Add(Div(a, Add(dims.back(), b)), c);
  cycles = Mul(cycles, weight);
  perf_res.pipe_res[PipeType::AIV_VEC] = Add(cycles, h);
  return ge::SUCCESS;
}

ge::Status GetDmaParams(const vector<Expr> &dims, Expr &outer_repeat, vector<Expr> &used_dims,
                        bool need_swap = false) {
  used_dims.clear();
  GE_ASSERT_TRUE(!dims.empty());
  if (dims.size() <= kDmaMaxLen) {
    used_dims = dims;
    outer_repeat = ge::sym::kSymbolOne;
    GELOGD("Got outer loop %s, used dims %s", outer_repeat.Serialize().get(), GetVecString(used_dims).c_str());
  } else {
    size_t dim_size = dims.size();
    outer_repeat = accumulate(dims.begin(), (dims.end() - kAxisIndex3), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
    if (need_swap) {
      used_dims.emplace_back(dims[dim_size - kAxisIndex3]);
      outer_repeat = outer_repeat * dims[dim_size - kDmaMaxLen];
    } else {
      used_dims.emplace_back(dims[dim_size - kDmaMaxLen]);
      outer_repeat = outer_repeat * dims[dim_size - kAxisIndex3];
    }
    used_dims.emplace_back(dims[dim_size - kDimOne]);
    GELOGD("Got dima outer loop %s, used dims %s", outer_repeat.Serialize().get(), GetVecString(used_dims).c_str());
  }
  return ge::SUCCESS;
}

ge::Status GetOuterParams(const vector<Expr> &dims, Expr &outer_repeat, vector<Expr> &used_dims,
                          const uint32_t dma_max_len = kDmaMaxLen) {
  // 若dma_max_len为2:
  // (2, 2, 2)
  //     used_dims = {2, 2}
  // repeat=2
  GE_ASSERT_TRUE(!dims.empty());
  if (dims.size() == 1) {
    used_dims = {dims[0]};
    outer_repeat = ge::sym::kSymbolOne;
  } else {
    size_t dim_size = dims.size();
    for (int64_t i = 0L; i < static_cast<int64_t>(dma_max_len); ++i) {
      used_dims.emplace_back(dims[dim_size - static_cast<int64_t>(dma_max_len) + i]);
    }
    outer_repeat =
        accumulate(dims.begin(), (dims.end() - dma_max_len), CreateExpr(1), [](Expr a, Expr b) { return Mul(a, b); });
    GELOGD("Got outer loop %s, used dims %s", outer_repeat.Serialize().get(), GetVecString(used_dims).c_str());
  }
  return ge::SUCCESS;
}

ge::Status VectorSingleOutWithOuterApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                                       [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                                       [[maybe_unused]] const ge::AscNodePtr &node, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  Expr res;
  Expr outer_repeat(ge::sym::kSymbolZero);
  vector<Expr> used_dims;
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(kUnitVector, GetNodeOutTensorName(node, 0), merged_output_shapes));
  GE_ASSERT_SUCCESS(GetOuterParams(merged_output_shapes.dims, outer_repeat, used_dims, 1U));
  GE_ASSERT_SUCCESS(GetPerf(kCast, input_shapes[0].data_type, merged_output_shapes.data_type, used_dims, res));
  perf_res.pipe_res[PipeType::AIV_VEC] = outer_repeat * res;
  return ge::SUCCESS;
}

ge::Status GetDMAActualPerf(const NodeDetail &node_info, const Expr &repeat, const std::vector<Expr> &dims, PerfOutputInfo &perf) {
  NodeDetail cur_node = NodeDetail(node_info.name, node_info.optype, node_info.input_dtype, node_info.output_dtype);
  GE_ASSERT_SUCCESS(SetDims(dims, cur_node));
  if (cur_node.optype == kMoveUbToGm) {
    ascendcperf::StorePerf(cur_node, perf);
    perf.pipe_res[PipeType::AIV_MTE3] = repeat * GetPipeCost(perf, PipeType::AIV_MTE3);
  } else {
    ascendcperf::LoadPerf(cur_node, perf);
    perf.pipe_res[PipeType::AIV_MTE2] = repeat * GetPipeCost(perf, PipeType::AIV_MTE2);
  }
  return ge::SUCCESS;
}

ge::Status GetDmaPerf(NodeDetail &node_info, PerfOutputInfo &perf_res) {
  PerfOutputInfo non_swap_perf;
  vector<Expr> used_dims;
  PerfOutputInfo swap_perf;
  Expr non_swap_outer_repeat;
  Expr swap_outer_repeat;
  size_t dim_size = node_info.input_dims.size();
  if (dim_size <= kDimTwo) {
    GELOGD("Dim size [%zu] without dma optimize, node name[%s].", dim_size, node_info.name.c_str());
    GE_ASSERT_SUCCESS(GetDMAActualPerf(node_info, ge::sym::kSymbolOne, node_info.input_dims, non_swap_perf));
    GE_ASSERT_SUCCESS(UpdateTenary(non_swap_perf, perf_res));
  } else {
    GELOGD("Dim size [%zu] with dma optimize, node name[%s].", dim_size, node_info.name.c_str());
    GE_ASSERT_SUCCESS(GetDmaParams(node_info.input_dims, non_swap_outer_repeat, used_dims));
    GE_ASSERT_SUCCESS(GetDMAActualPerf(node_info, non_swap_outer_repeat, used_dims, non_swap_perf));
    GE_ASSERT_SUCCESS(GetDmaParams(node_info.input_dims, swap_outer_repeat, used_dims, true));
    GE_ASSERT_SUCCESS(GetDMAActualPerf(node_info, swap_outer_repeat, used_dims, swap_perf));
    GELOGD("The last two dim is [%s], the last three dim is [%s]", Str(node_info.input_dims[dim_size - kDimTwo]).c_str(),
                                                                  Str(node_info.input_dims[dim_size - kDimThree]).c_str());
    GELOGD("Perf with swap is [%s]", swap_perf.ToString().c_str());
    GELOGD("Perf without swap is [%s]", non_swap_perf.ToString().c_str());
    if (node_info.input_dims[dim_size - kDimTwo].IsConstExpr() && 
        node_info.input_dims[dim_size - kDimThree].IsConstExpr()) {
      if (ge::SymbolicUtils::StaticCheckLt(node_info.input_dims[dim_size - kDimTwo], 
                                          node_info.input_dims[dim_size - kDimThree]) == ge::TriBool::kTrue) {
        GE_ASSERT_SUCCESS(UpdateTenary(swap_perf, perf_res));
      } else {
        GE_ASSERT_SUCCESS(UpdateTenary(non_swap_perf, perf_res));
      }
    } else {
      Expr res;
      PipeType pipe_type = node_info.optype == kMoveUbToGm ? PipeType::AIV_MTE3 : PipeType::AIV_MTE2;
      GE_ASSERT_SUCCESS(UpdateTenary(swap_perf, perf_res));
      GE_ASSERT_SUCCESS(UpdateTenary(non_swap_perf, perf_res));
      GetPerfVar(node_info.name, res, perf_res.tenary_ops);
      perf_res.tenary_ops[res] = TenaryOp(CondType::K_LT, node_info.input_dims[dim_size - kDimTwo], node_info.input_dims[dim_size - kDimThree],
                                GetPipeCost(swap_perf, pipe_type), 
                                GetPipeCost(non_swap_perf, pipe_type));
      perf_res.tenary_ops[res].SetVariable(res);
      perf_res.pipe_res[pipe_type] = res;
    }
  }
  return ge::SUCCESS;
}

/*
Loadapi(DataCopy from GM to UB)的性能公式：
  1. 单次MTE2 = S(数据量Byte)/T + h(指令头开销)
  2. 总MTE2 = 单次MTE2 * 调用次数 + H(pipe启动头开销)
  3. H = 15.8854 * blockdim + 882.0878 (datasize < 25000B)
     H = 32.7221 * blockdim + 1575.0306 (datasize >= 25000B)
  4. h = 27.01
  5. T = 7.9052 + 7.3100/blockdim (datasize < 25000B)
     T = 9.9074 + 15.8960/blockdim (datasize >= 25000B)
     (单核的峰值带宽，核数越多，带宽抢占越严重，直到收敛到稳定值约为8.47)
  6. mte2 = S/T + h
  7. overall_mte2 = mte2 * mte2_count + H
  8. 外抛for循环：最外侧两个维度丢到循环次数里面去
*/
ge::Status LoadApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const ge::AscNodePtr &node, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  std::string node_name = node != nullptr ? node->GetName() : "LoadNode";
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(kMoveGmToUb, GetNodeOutTensorName(node, 0), merged_output_shapes));
  NodeDetail dma_info = NodeDetail(node_name, kMoveGmToUb, merged_output_shapes.data_type, merged_output_shapes.data_type);
  GE_ASSERT_SUCCESS(SetDims(merged_output_shapes.dims, dma_info));
  GE_ASSERT_SUCCESS(GetDmaPerf(dma_info, perf_res));
  return ge::SUCCESS;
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
  8. 外抛for循环：最外侧两个维度丢到循环次数里面去
*/
ge::Status StoreApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                    [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                    [[maybe_unused]] const ge::AscNodePtr &node, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  std::string node_name = node != nullptr ? node->GetName() : "StoreNode";
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(kMoveUbToGm, GetNodeOutTensorName(node, 0), merged_output_shapes));
  NodeDetail dma_info = NodeDetail(node_name, kMoveUbToGm, merged_output_shapes.data_type, merged_output_shapes.data_type);
  GE_ASSERT_SUCCESS(SetDims(merged_output_shapes.dims, dma_info));
  GE_ASSERT_SUCCESS(GetDmaPerf(dma_info, perf_res));
  return ge::SUCCESS;
}

ge::Status AbsApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::AbsPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status AddsApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status AddApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::AddPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status AndApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::AndPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status BlockReduceMaxApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::BlockReduceMaxPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status BlockReduceMinApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::BlockReduceMinPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status BrcbApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::BrcbPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CastApi([[maybe_unused]] const std::vector<TensorShapeInfo> &input_shapes,
                   [[maybe_unused]] const std::vector<TensorShapeInfo> &output_shapes,
                   [[maybe_unused]] const ge::AscNodePtr &node, PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  NodeDetail node_info;
  Expr outer_repeat;
  vector<Expr> used_dims;
  auto merged_output_shapes = output_shapes[0];
  GE_ASSERT_SUCCESS(MergeTensorContinuousDims(kCast, GetNodeOutTensorName(node, 0), merged_output_shapes));
  GE_ASSERT_SUCCESS(GetOuterParams(merged_output_shapes.dims, outer_repeat, used_dims));
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(SetDims(used_dims, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(node_info, perf_res));
  perf_res.pipe_res[PipeType::AIV_VEC] = outer_repeat * GetPipeCost(perf_res, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status CopyUbtoUbApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CopyUbtoUbPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CopyApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CopyPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CompareScalarEQApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CompareScalarEQPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CompareScalarGEApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CompareScalarGEPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CompareScalarGTApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CompareScalarGTPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CompareScalarLEApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CompareScalarLEPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status CompareScalarNEApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::CompareScalarNEPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status DivApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::DivPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status DuplicateApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::DuplicatePerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status ErfApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::ErfPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status ExpApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::ExpPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status GatherPerf(const std::vector<TensorShapeInfo> &input_shapes,
              const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::GatherPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status GatherMaskApi(const std::vector<TensorShapeInfo> &input_shapes,
              const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::GatherMaskPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status MaxsApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::MaxsPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status MaxApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::MaxPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status MinsApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::MinsPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status MinApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::MinPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status MulsApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::MulsPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status MulApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::MulPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status OrApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::OrPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status ReciprocalApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::ReciprocalPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status ReluApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::ReluPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status RsqrtApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::RsqrtPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status SelectApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::SelectPerf(node_info, perf_res));
  return ge::SUCCESS;
}

/*
SetVectorMaskApi与shape无关，性能为0
*/
ge::Status SetVectorMaskApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
                        [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
                        [[maybe_unused]]const ge::AscNodePtr &node,
                        PerfOutputInfo &perf_res) {
  (void)input_shapes;
  (void)output_shapes;
  perf_res.pipe_res[PipeType::AIV_VEC] = ge::sym::kSymbolZero;
  return ge::SUCCESS;
}

ge::Status SigmoidApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::SigmoidPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status SignApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::SignPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status SqrtApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::SqrtPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status SubApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::SubPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status TanhApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::TanhPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status WholeReduceMaxApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::WholeReduceMaxPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status WholeReduceMinApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::WholeReduceMinPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status WholeReduceSumApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  NodeDetail node_info;
  GE_ASSERT_SUCCESS(SetNodeDetail(input_shapes, output_shapes, node_info));
  GE_ASSERT_SUCCESS(ascendcperf::WholeReduceSumPerf(node_info, perf_res));
  return ge::SUCCESS;
}

ge::Status BroadcastOuter(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    PerfOutputInfo &perf_res) {
  (void)input_dims;
  auto it = kRptEleMap.find(data_type);
  GE_ASSERT_TRUE(it != kRptEleMap.end(), "Data type [%s] unsatisfied.", data_type.c_str());
  Expr ele_per_rpt = it->second;
  Expr dst_m = output_dims[0];
  Expr max_rpt_cnt = dst_m / kMaxRepeatTime;
  Expr tail_rpt_times = dst_m - max_rpt_cnt * kMaxRepeatTime;
  Expr tail_pad = ge::sym::Ceiling(tail_rpt_times / (tail_rpt_times + CreateExpr(1)));
  PerfOutputInfo rpt_perf;
  PerfOutputInfo tail_perf;
  NodeDetail copy_node1 = GenNodeDetail(data_type, data_type, {kMaxRepeatTime * ele_per_rpt});
  NodeDetail copy_node2 = GenNodeDetail(data_type, data_type, {tail_rpt_times * ele_per_rpt});
  GE_ASSERT_SUCCESS(ascendcperf::CopyPerf(copy_node1, rpt_perf), "Gen CopyApi perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::CopyPerf(copy_node2, tail_perf), "Gen CopyApi perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = max_rpt_cnt * GetPipeCost(rpt_perf, PipeType::AIV_VEC) + tail_pad * GetPipeCost(tail_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status BrcbToOneBlockPerf(const std::string &data_type, Expr first_dim,
                        Expr last_dim, PerfOutputInfo &perf_res) {
  (void)last_dim;
  auto iter1 = kBlkEleMap.find(data_type);
  auto iter2 = kBrcbRepeatMap.find(data_type);
  GE_ASSERT_TRUE((iter1 != kBlkEleMap.end() && iter2 != kBrcbRepeatMap.end()), "Data type [%s] unsatisfied.", data_type.c_str());
  PerfOutputInfo brcb_repeat_perf;
  PerfOutputInfo brcb_tail_perf;
  Expr brcb_rpt_times = ge::sym::Ceiling(first_dim / kBrcbSize) * kBrcbSize;
  Expr ele_per_order = iter1->second;
  Expr brcb_max_rpt_times = iter2->second;
  Expr loop_cnt = brcb_rpt_times / brcb_max_rpt_times;
  Expr tail_rpt = brcb_rpt_times - loop_cnt * brcb_max_rpt_times;
  Expr brcb_pad = ge::sym::Ceiling(tail_rpt / (tail_rpt + CreateExpr(1)));
  NodeDetail brcb_node1 = GenNodeDetail(data_type, data_type, {brcb_max_rpt_times * ele_per_order});
  NodeDetail brcb_node2 = GenNodeDetail(data_type, data_type, {tail_rpt * ele_per_order});
  GE_ASSERT_SUCCESS(ascendcperf::BrcbPerf(brcb_node1, brcb_repeat_perf), "Gen BrcbApi perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::BrcbPerf(brcb_node2, brcb_tail_perf), "Gen BrcbApi perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = loop_cnt * GetPipeCost(brcb_repeat_perf, PipeType::AIV_VEC) + brcb_pad * GetPipeCost(brcb_tail_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status TwoDimBroadCastLastDimAlignPerf(const std::string &data_type, Expr first_dim,
                                      Expr last_dim, PerfOutputInfo &perf_res) {
  auto it = kRptEleMap.find(data_type);
  GE_ASSERT_TRUE(it != kRptEleMap.end(), "Data type [%s] unsatisfied.", data_type.c_str());
  PerfOutputInfo brcb_perf;
  PerfOutputInfo copy_repeat_perf;
  PerfOutputInfo copy_tail_perf;
  Expr ele_per_rpt = it->second;
  Expr copy_cnt = first_dim / kMaxRepeatTime;
  Expr copy_tail = first_dim - copy_cnt * kMaxRepeatTime;
  Expr copy_pad = ge::sym::Ceiling(copy_tail / (copy_tail + CreateExpr(1)));
  GE_ASSERT_SUCCESS(BrcbToOneBlockPerf(data_type, first_dim, last_dim, brcb_perf), "Gen BrcbToOneBlock perf Failed.");
  NodeDetail copy_node1 = GenNodeDetail(data_type, data_type, {kMaxRepeatTime * ele_per_rpt});
  NodeDetail copy_node2 = GenNodeDetail(data_type, data_type, {copy_tail * ele_per_rpt});
  GE_ASSERT_SUCCESS(ascendcperf::CopyPerf(copy_node1, copy_repeat_perf), "Gen Copy perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::CopyPerf(copy_node2, copy_tail_perf), "Gen Copy perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(brcb_perf, PipeType::AIV_VEC) + copy_cnt * GetPipeCost(copy_repeat_perf, PipeType::AIV_VEC) + GetPipeCost(copy_tail_perf, PipeType::AIV_VEC) * copy_pad;
  return ge::SUCCESS;
}

ge::Status TwoDimBroadcastLastDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    PerfOutputInfo &perf_res) {
  (void)input_dims;
  auto it = kBlkEleMap.find(data_type);
  GE_ASSERT_TRUE(it != kBlkEleMap.end(), "Data type [%s] unsatisfied.", data_type.c_str());
  PerfOutputInfo repeat_perf;
  PerfOutputInfo tail_perf;
  Expr first_dim = output_dims[0];
  Expr last_dim = output_dims[1];
  Expr one_block_ele_num = it->second;
  Expr min_tmp_buffer_size = one_block_ele_num * one_block_ele_num;
  Expr one_repeat_size = kTempBufSize / min_tmp_buffer_size * one_block_ele_num;
  Expr range_m = first_dim / one_repeat_size;
  Expr tail_m = first_dim - one_repeat_size * range_m;
  Expr pad_m = ge::sym::Ceiling(tail_m / (tail_m + CreateExpr(1)));
  GE_ASSERT_SUCCESS(TwoDimBroadCastLastDimAlignPerf(data_type, one_repeat_size, last_dim, repeat_perf), "Gen TwoDimBroadCastLastDimAlignPerf perf Failed.");
  GE_ASSERT_SUCCESS(TwoDimBroadCastLastDimAlignPerf(data_type, tail_m, last_dim, tail_perf), "Gen TwoDimBroadCastLastDimAlignPerf perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = range_m * GetPipeCost(repeat_perf, PipeType::AIV_VEC) + pad_m * GetPipeCost(tail_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status BroadcastWithStride(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    PerfOutputInfo &perf_res) {
  (void)input_dims;
  auto it = kBlkEleMap.find(data_type);
  GE_ASSERT_TRUE(it != kBlkEleMap.end(), "Data type [%s] unsatisfied.", data_type.c_str());
  PerfOutputInfo repeat_perf;
  PerfOutputInfo tail_perf;
  Expr one_blk_num = it->second;
  Expr first_dim = output_dims[0];
  Expr last_dim = output_dims[1];
  Expr min_tmp_buf_size = one_blk_num * one_blk_num + one_blk_num;
  Expr one_repeat_size = kTempBufSize / min_tmp_buf_size * one_blk_num;
  Expr range_m = first_dim / one_repeat_size;
  Expr tail_m = first_dim - one_repeat_size * range_m;
  Expr pad_m = ge::sym::Ceiling(tail_m / (tail_m + CreateExpr(1)));
  GE_ASSERT_SUCCESS(TwoDimBroadCastLastDimAlignPerf(data_type, one_repeat_size, last_dim, repeat_perf), "Gen TwoDimBroadCastLastDimAlignPerf perf Failed.");
  GE_ASSERT_SUCCESS(TwoDimBroadCastLastDimAlignPerf(data_type, tail_m, last_dim, tail_perf), "Gen TwoDimBroadCastLastDimAlignPerf perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = range_m * GetPipeCost(repeat_perf, PipeType::AIV_VEC) + pad_m * GetPipeCost(tail_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status BroadcastMiddle(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    PerfOutputInfo &perf_res) {
  (void)input_dims;
  auto iter1 = kBlkEleMap.find(data_type);
  auto iter2 = kRptEleMap.find(data_type);
  GE_ASSERT_TRUE((iter1 != kBlkEleMap.end() && iter2 != kRptEleMap.end()), "Data type [%s] unsatisfied.", data_type.c_str());
  PerfOutputInfo duplicate_perf;
  PerfOutputInfo or_perf;
  Expr dst_m = output_dims[0];
  Expr dst_k = output_dims[1];
  Expr dst_z = output_dims[2];
  Expr one_blk_num = iter1->second;
  Expr one_rpt_num = iter2->second;
  Expr outer_dim_max_loop = kMaxRepeatTime * one_blk_num;
  Expr loop_cnt = dst_k / kSymEight;
  Expr rpt = dst_z / one_blk_num;
  Expr loop_tail = dst_k - loop_cnt * kSymEight;
  Expr loop_pad = ge::sym::Ceiling(loop_tail / (loop_tail + CreateExpr(1)));
  NodeDetail duplicate_node = GenNodeDetail("uint16", "uint16", {CreateExpr(16)});
  NodeDetail or_node = GenNodeDetail("uint16", "uint16", {rpt * one_rpt_num});
  GE_ASSERT_SUCCESS(ascendcperf::DuplicatePerf(duplicate_node, duplicate_perf), "Gen Duplicate perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::OrPerf(or_node, or_perf), "Gen Or perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = dst_m * (GetPipeCost(duplicate_perf, PipeType::AIV_VEC) + (loop_cnt + loop_pad) * GetPipeCost(or_perf, PipeType::AIV_VEC));
  return ge::SUCCESS;
}

ge::Status BroadcastBoth(const std::string &data_type, const std::vector<Expr> &input_dims,
                  const std::vector<Expr> &output_dims,
                  PerfOutputInfo &perf_res) {
  (void)input_dims;
  PerfOutputInfo duplicate_perf;
  NodeDetail duplicate_node = GenNodeDetail(data_type, data_type, output_dims);
  GE_ASSERT_SUCCESS(ascendcperf::DuplicatePerf(duplicate_node, duplicate_perf), "Gen Duplicate perf Failed.");
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(duplicate_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status BroadcastTwoDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                    const std::vector<Expr> &output_dims,
                    PerfOutputInfo &perf_res) {
  if (input_dims[0] == 1U && input_dims[1] == output_dims[1]) {
    GE_ASSERT_SUCCESS(BroadcastOuter(data_type, input_dims, output_dims, perf_res), "Gen BroadcastOuter perf Failed.");
  } else if (input_dims[0] == 1U && input_dims[1] == 1U) {
    GE_ASSERT_SUCCESS(BroadcastBoth(data_type, input_dims, output_dims, perf_res), "Gen BroadcastBoth perf Failed.");
  } else if (input_dims[0] == output_dims[0]) {
    if (input_dims[1] == 1U) {
      GE_ASSERT_SUCCESS(TwoDimBroadcastLastDim(data_type, input_dims, output_dims, perf_res), "Gen BroadcastInner perf Failed.");
    } else {
      GE_ASSERT_SUCCESS(BroadcastWithStride(data_type, input_dims, output_dims, perf_res), "Gen BroadcastWithStride perf Failed.");
    }
  }
  return ge::SUCCESS;
}

ge::Status BroadcastThreeDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                      const std::vector<Expr> &output_dims,
                      PerfOutputInfo &perf_res) {
  if (input_dims[0] == 1U && input_dims[1] == output_dims[1]) {
    GE_ASSERT_SUCCESS(BroadcastOuter(data_type, input_dims, output_dims, perf_res), "Gen BroadcastOuter perf Failed.");
  } else if (input_dims[0] == output_dims[0] && input_dims[1] == 1U && input_dims[2] == output_dims[2]) {
    GE_ASSERT_SUCCESS(BroadcastMiddle(data_type, input_dims, output_dims, perf_res), "Gen BroadcastMiddle perf Failed.");
  }
  return ge::SUCCESS;
}

ge::Status BroadcastFourDim(const std::string &data_type, const std::vector<Expr> &input_dims,
                      const std::vector<Expr> &output_dims,
                      PerfOutputInfo &perf_res) {
  std::vector<Expr> cur_input_dims;
  std::vector<Expr> cur_output_dims;
  PerfOutputInfo broadcast_perf1;
  PerfOutputInfo broadcast_perf2;
  if (input_dims[kDimZero] == 1U && input_dims[kDimTwo] == 1U && input_dims[kDimOne] == output_dims[kDimOne] && input_dims[kDimThree] == output_dims[kDimThree]) {
    cur_input_dims = {input_dims[kDimOne], input_dims[kDimTwo], input_dims[kDimThree]};
    cur_output_dims = {output_dims[kDimOne], output_dims[kDimTwo], output_dims[kDimThree]};
    GE_ASSERT_SUCCESS(BroadcastThreeDim(data_type, cur_input_dims, cur_output_dims, broadcast_perf1), "Gen Broadcast perf Failed.");
    cur_input_dims = {input_dims[kDimZero], output_dims[kDimOne] * output_dims[kDimTwo] * output_dims[kDimThree]};
    cur_output_dims = {output_dims[kDimZero], output_dims[kDimOne] * output_dims[kDimTwo] * output_dims[kDimThree]};
    GE_ASSERT_SUCCESS(BroadcastTwoDim(data_type, cur_input_dims, cur_output_dims, broadcast_perf2), "Gen Broadcast perf Failed.");
    perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(broadcast_perf1, PipeType::AIV_VEC) + GetPipeCost(broadcast_perf2, PipeType::AIV_VEC);
  } else if (input_dims[kDimZero] == output_dims[kDimZero] && input_dims[kDimOne] == 1U && input_dims[kDimTwo] == output_dims[kDimTwo] && input_dims[kDimThree] == 1U) {
    cur_input_dims = {input_dims[kDimZero] * input_dims[kDimOne] * input_dims[kDimTwo], input_dims[kDimThree]};
    cur_output_dims = {input_dims[kDimZero] * input_dims[kDimOne] * input_dims[kDimTwo], output_dims[kDimThree]};
    GE_ASSERT_SUCCESS(BroadcastTwoDim(data_type, cur_input_dims, cur_output_dims, broadcast_perf1), "Gen Broadcast perf Failed.");
    cur_input_dims = {input_dims[kDimZero], input_dims[kDimOne], input_dims[kDimTwo] * output_dims[kDimThree]};
    cur_output_dims = {output_dims[kDimZero], output_dims[kDimOne], output_dims[kDimTwo] * output_dims[kDimThree]};
    GE_ASSERT_SUCCESS(BroadcastThreeDim(data_type, cur_input_dims, cur_output_dims, broadcast_perf2), "Gen Broadcast perf Failed.");
    perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(broadcast_perf1, PipeType::AIV_VEC) + GetPipeCost(broadcast_perf2, PipeType::AIV_VEC);
  }
  return ge::SUCCESS;
}

ge::Status ExpandBroadCastDims(std::vector<Expr> &input_dims, const std::vector<Expr> &output_dims) {
  size_t offset = 0;
  Expr insert_dim;
  std::string expand_log;
  std::vector<bool> valid_dims(output_dims.size(), false);
  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (input_dims[i] != output_dims[i + offset]) {
      if (offset == 0 && input_dims[i] == output_dims[i + 1]) {
        valid_dims[i] = true;
        ++offset;
      } else {
        GELOGW("Two Dim broadcast.");
      }
    }
  }
  input_dims.clear();
  for (size_t i = 0; i < output_dims.size(); ++i) {
    if (i > 0) {
      expand_log += ", ";
    }
    insert_dim = valid_dims[i] ? ge::sym::kSymbolOne : output_dims[i];
    input_dims.emplace_back(insert_dim);
    expand_log += Str(insert_dim);
  }
  GELOGD("Expand input shape: {%s}", expand_log.c_str());
  return ge::SUCCESS;
}

/*
BroadCast合轴处理：
(1, A, B) -> (1, A * B)
(A, 1, B, C) -> (A, 1, B * C)
*/
ge::Status MergeAxis(std::vector<Expr> &input_dims, std::vector<Expr> &output_dims) {
  Expr tmp = ge::sym::kSymbolOne;
  bool status = true;
  for (const auto &expr : input_dims) {
    if (expr == 1U) {
      status = false;
      break;
    }
  }
  if (status) {
    return ge::SUCCESS;
  }
  std::vector<Expr> tmp_input_dims = input_dims;
  std::vector<Expr> tmp_output_dims = output_dims;
  input_dims.clear();
  output_dims.clear();
  for (size_t i = 0; i < tmp_input_dims.size(); ++i) {
    if (tmp_input_dims[i] == 1 && tmp_output_dims[i] != 1) {
      if (tmp != 1) {
        input_dims.emplace_back(tmp);
        output_dims.emplace_back(tmp);
      }
      tmp = ge::sym::kSymbolOne;
      input_dims.emplace_back(tmp_input_dims[i]);
      output_dims.emplace_back(tmp_output_dims[i]);
    } else {
      if (tmp_input_dims[i] != tmp_output_dims[i]) {
        GELOGW("Invalid merge.");
      }
      tmp = Mul(tmp, tmp_input_dims[i]);
    }
  }
  if (tmp != 1) {
    input_dims.emplace_back(tmp);
    output_dims.emplace_back(tmp);
  }
  return ge::SUCCESS;
}

/*
Broadcastapi的性能公式：
1) input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = output_shapes[0].dims[1]:
  (1, B) -> (A, B)
  (1, B, C) -> (A, B, C)
  调用BroadcastFirstDim函数
  A * CopyApi(B * C)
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
      Duplicate + Or
3) input_shapes[0].dims.size() == 2 && output_shapes[0].dims.size() == 2 && 
  input_shapes[0].dims[0] = 1 && input_shapes[0].dims[1] = 1
    (1, 1) -> (A, B)
    DuplicateApi(A * B)
4) input_dims[0] == 1U && input_dims[2] == 1U && input_dims[1] == output_dims[1] && input_dims[3] == output_dims[3]
  (1, B, 1, B) -> (A, B, A, B)
  Broadcast (B,1,B)->(B,A,B)
  Broadcast (1,BAB)->(A,BAB)
*/
ge::Status BroadcastApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  auto input_dims = input_shapes[0].dims;
  auto output_dims = output_shapes[0].dims;
  GE_ASSERT_TRUE(!input_dims.empty() && !output_dims.empty());
  if (input_dims.size() != output_dims.size()) {
    GE_ASSERT_SUCCESS(ExpandBroadCastDims(input_dims, output_dims), "Expand failed, input size {%s}, output size {%s}.", input_shapes[0].GetDimExpr().c_str(), output_shapes[0].GetDimExpr().c_str());
  }
  GE_ASSERT_TRUE(input_dims.size() == output_dims.size(), "input_dims.size() != output_dims.size()");
  GE_ASSERT_SUCCESS(MergeAxis(input_dims, output_dims), "MergeAxis Failed!");
  if (input_dims.size() == 2U) {
    GE_ASSERT_SUCCESS(BroadcastTwoDim(input_shapes[0].data_type, input_dims, output_dims, perf_res), "Gen BroadcastTwoDim perf Failed, input size {%s}, output size {%s}.", input_shapes[0].GetDimExpr().c_str(), output_shapes[0].GetDimExpr().c_str());
  } else if (input_dims.size() == 3U) {
    GE_ASSERT_SUCCESS(BroadcastThreeDim(input_shapes[0].data_type, input_dims, output_dims, perf_res), "Gen BroadcastThreeDim perf Failed, input size {%s}, output size {%s}.", input_shapes[0].GetDimExpr().c_str(), output_shapes[0].GetDimExpr().c_str());
  } else if (input_dims.size() == 4U) {
    GE_ASSERT_SUCCESS(BroadcastFourDim(input_shapes[0].data_type, input_dims, output_dims, perf_res), "Gen BroadcastThreeDim perf Failed, input size {%s}, output size {%s}.", input_shapes[0].GetDimExpr().c_str(), output_shapes[0].GetDimExpr().c_str());
  } else if (input_dims.size() == 1U) {
    GE_ASSERT_SUCCESS(ascendcperf::DuplicatePerf(GenNodeDetail(input_shapes[0].data_type, output_shapes[0].data_type, output_dims), perf_res), "Gen DuplicateApi perf Failed.");
  } else {
    GELOGW("input_dims.size[%zu] unsupported, input size {%s}, output size {%s}.", input_dims.size(), input_shapes[0].GetDimExpr().c_str(), output_shapes[0].GetDimExpr().c_str());
    perf_res.pipe_res[PipeType::AIV_VEC] = ge::sym::kSymbolZero;
  }
  return ge::SUCCESS;
}

/*
LogicalAndapi的性能公式：
  float16：1个Cast(halftouint8_t)搭配1个Mul
  float32: 1个Cast(halftouint8_t)搭配1个Mul搭配2个Cast(fp32tofp16)
*/
ge::Status LogicalAndApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty());
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min(kTempBufSize / kSymPowerofEight, kMaxRepeatTime) * kSymPowerofSeven;
  GE_ASSERT_SUCCESS(GetDatasize(output_shapes[0], data_size));
  PerfOutputInfo cast_perf1;
  PerfOutputInfo cast_perf2;
  PerfOutputInfo cast_perf3;
  PerfOutputInfo cast_perf4;
  PerfOutputInfo mul_perf1;
  PerfOutputInfo mul_perf2;
  Expr cycle_num = data_size / max_repeat_size;
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail(output_shapes[0].data_type, "float16", {max_repeat_size}), cast_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail("float16", "uint8", {max_repeat_size}), cast_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail(output_shapes[0].data_type, "float16", {data_size - cycle_num * max_repeat_size}), cast_perf3));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail("float16", "uint8", {data_size - cycle_num * max_repeat_size}), cast_perf4));
  GE_ASSERT_SUCCESS(ascendcperf::MulPerf(GenNodeDetail("float16", "float16", {max_repeat_size}), mul_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MulPerf(GenNodeDetail("float16", "float16", {data_size - cycle_num * max_repeat_size}), mul_perf2));
  perf_res.pipe_res[PipeType::AIV_VEC] = kSymTwo * cycle_num * GetPipeCost(cast_perf1, PipeType::AIV_VEC) +
        cycle_num * GetPipeCost(mul_perf1, PipeType::AIV_VEC) + cycle_num * GetPipeCost(cast_perf2, PipeType::AIV_VEC) +
        kSymTwo * GetPipeCost(cast_perf3, PipeType::AIV_VEC) + GetPipeCost(mul_perf2, PipeType::AIV_VEC) + GetPipeCost(cast_perf4, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

/*
LogicalOrapi的性能公式：
  float16：1个Cast(halftouint8_t)搭配1个Max
  float32: 1个Cast(halftouint8_t)搭配1个Max搭配2个Cast(fp32tofp16)
*/
ge::Status LogicalOrApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty());
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min(kTempBufSize / kSymPowerofEight, kMaxRepeatTime) * kSymPowerofSeven;
  GE_ASSERT_SUCCESS(GetDatasize(output_shapes[0], data_size));
  PerfOutputInfo cast_perf1;
  PerfOutputInfo cast_perf2;
  PerfOutputInfo cast_perf3;
  PerfOutputInfo cast_perf4;
  PerfOutputInfo max_perf1;
  PerfOutputInfo max_perf2;
  Expr cycle_num = data_size / max_repeat_size;
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail(output_shapes[0].data_type, "float16", {max_repeat_size}), cast_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail("float16", "uint8", {max_repeat_size}), cast_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail(output_shapes[0].data_type, "float16", {data_size - cycle_num * max_repeat_size}), cast_perf3));
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail("float16", "uint8", {data_size - cycle_num * max_repeat_size}), cast_perf4));
  GE_ASSERT_SUCCESS(ascendcperf::MaxPerf(GenNodeDetail("float16", "float16", {max_repeat_size}), max_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MaxPerf(GenNodeDetail("float16", "float16", {data_size - cycle_num * max_repeat_size}), max_perf2));
  perf_res.pipe_res[PipeType::AIV_VEC] = kSymTwo * cycle_num * GetPipeCost(cast_perf1, PipeType::AIV_VEC) +
        cycle_num * GetPipeCost(max_perf1, PipeType::AIV_VEC) + cycle_num * GetPipeCost(cast_perf2, PipeType::AIV_VEC) +
        kSymTwo * GetPipeCost(cast_perf3, PipeType::AIV_VEC) + GetPipeCost(max_perf2, PipeType::AIV_VEC) + GetPipeCost(cast_perf4, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

/*
LogicalNotapi的性能公式：
  比较复杂，按顺序执行Abs、Min、Sub、Abs算子
*/
ge::Status LogicalNotApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty());
  Expr data_size;
  Expr max_repeat_size = ge::sym::Min((CreateExpr(8160)) / kSymPowerofEight, kMaxRepeatTime) * kSymPowerofSeven;
  GE_ASSERT_SUCCESS(GetDatasize(output_shapes[0], data_size));
  GE_ASSERT_TRUE(output_shapes[0].data_type != "float32");
  PerfOutputInfo duplicate_perf;
  PerfOutputInfo abs_perf1;
  PerfOutputInfo min_perf1;
  PerfOutputInfo sub_perf1;
  PerfOutputInfo abs_perf2;
  PerfOutputInfo min_perf2;
  PerfOutputInfo sub_perf2;
  Expr cycle_num = data_size / max_repeat_size;
  GE_ASSERT_SUCCESS(ascendcperf::DuplicatePerf(GenNodeDetail("float16", "float16", {kSymSixteen}), duplicate_perf));
  GE_ASSERT_SUCCESS(ascendcperf::AbsPerf(GenNodeDetail("float16", "float16", {max_repeat_size}), abs_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MinPerf(GenNodeDetail("float16", "float16", {max_repeat_size}), min_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::SubPerf(GenNodeDetail("float16", "float16", {max_repeat_size}), sub_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::AbsPerf(GenNodeDetail("float16", "float16", {data_size - cycle_num * max_repeat_size}), abs_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::MinPerf(GenNodeDetail("float16", "float16", {data_size - cycle_num * max_repeat_size}), min_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::SubPerf(GenNodeDetail("float16", "float16", {data_size - cycle_num * max_repeat_size}), sub_perf2));
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(duplicate_perf, PipeType::AIV_VEC) + kSymTwo * cycle_num * GetPipeCost(abs_perf1, PipeType::AIV_VEC) +
        cycle_num * GetPipeCost(min_perf1, PipeType::AIV_VEC) + cycle_num * GetPipeCost(sub_perf1, PipeType::AIV_VEC) +
        kSymTwo * GetPipeCost(abs_perf2, PipeType::AIV_VEC) + GetPipeCost(min_perf2, PipeType::AIV_VEC) + GetPipeCost(sub_perf2, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

/*
ReduceMaxapi的性能公式：
  比较复杂，目前先实现AR形式且isReuseSource=false的场景
  建模时根据尾轴>32B且<256B的分支建模
*/
ge::Status ReduceMaxPerf([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes, PerfOutputInfo &perf_res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  GE_ASSERT_TRUE(dims.size() == 2U);
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  GE_ASSERT_TRUE(it != kBlkEleMap.end());
  PerfOutputInfo adds_perf;
  PerfOutputInfo max_perf1;
  PerfOutputInfo max_perf2;
  PerfOutputInfo max_perf3;
  PerfOutputInfo blockreducemax_perf;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr first_repeat = first / kMaxRepeatTime;
  Expr repeat_tail = first - first_repeat * kMaxRepeatTime;
  Expr ele_per_blk = it->second;
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(GenNodeDetail(data_type, data_type, {first * ele_per_blk}), adds_perf));
  GE_ASSERT_SUCCESS(ascendcperf::MaxPerf(GenNodeDetail(data_type, data_type, {first * ele_per_blk}), max_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MaxPerf(GenNodeDetail(data_type, data_type, {kMaxRepeatTime}), max_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::MaxPerf(GenNodeDetail(data_type, data_type, {repeat_tail}), max_perf3));
  GE_ASSERT_SUCCESS(ascendcperf::BlockReduceMaxPerf(GenNodeDetail(data_type, data_type, {first * ele_per_blk}), blockreducemax_perf));
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(adds_perf, PipeType::AIV_VEC) + blk_count * GetPipeCost(max_perf1, PipeType::AIV_VEC) +
      blk_pad * first_repeat * GetPipeCost(max_perf2, PipeType::AIV_VEC) + blk_pad * GetPipeCost(max_perf3, PipeType::AIV_VEC) +
      GetPipeCost(blockreducemax_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status ReduceMaxApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  return ReduceMaxPerf(input_shapes, perf_res);
}

/*
ReduceMinapi的性能公式：
  比较复杂，目前先实现AR形式且isReuseSource=false的场景
  建模时根据尾轴>32B且<256B的分支建模
*/
ge::Status ReduceMinPerf([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes, PerfOutputInfo &perf_res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  GE_ASSERT_TRUE(dims.size() == 2U);
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  GE_ASSERT_TRUE(it != kBlkEleMap.end());
  PerfOutputInfo adds_perf;
  PerfOutputInfo min_perf1;
  PerfOutputInfo min_perf2;
  PerfOutputInfo min_perf3;
  PerfOutputInfo blockreducemin_perf;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr first_repeat = first / kMaxRepeatTime;
  Expr repeat_tail = first - first_repeat * kMaxRepeatTime;
  Expr ele_per_blk = it->second;
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(GenNodeDetail(data_type, data_type, {first * ele_per_blk}), adds_perf));
  GE_ASSERT_SUCCESS(ascendcperf::MinPerf(GenNodeDetail(data_type, data_type, {first * ele_per_blk}), min_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MinPerf(GenNodeDetail(data_type, data_type, {kMaxRepeatTime}), min_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::MinPerf(GenNodeDetail(data_type, data_type, {repeat_tail}), min_perf3));
  GE_ASSERT_SUCCESS(ascendcperf::BlockReduceMinPerf(GenNodeDetail(data_type, data_type, {first * ele_per_blk}), blockreducemin_perf));
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(adds_perf, PipeType::AIV_VEC) + blk_count * GetPipeCost(min_perf1, PipeType::AIV_VEC) + blk_pad * first_repeat * GetPipeCost(min_perf2, PipeType::AIV_VEC) + 
        blk_pad * GetPipeCost(min_perf3, PipeType::AIV_VEC) + GetPipeCost(blockreducemin_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status ReduceMinApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  return ReduceMinPerf(input_shapes, perf_res);
}

/*
  ReduceAllapi的性能公式：
*/
ge::Status ReduceAllApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  GE_ASSERT_TRUE(input_shapes[0].data_type != "uint8");
  return ReduceMinPerf(input_shapes, perf_res);
}

/*
  ReduceAnyapi的性能公式：
*/
ge::Status ReduceAnyApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  GE_ASSERT_TRUE(input_shapes[0].data_type != "uint8");
  return ReduceMaxPerf(input_shapes, perf_res);
}

/*
ReduceSumapi的性能公式：
  比较复杂，目前先实现RA形式且isReuseSource=false的场景
  ReduceSum在计算时会触发log2(first)次Add操作，由于目前symengine不支持，因此不建模
  这会导致计算出的cycle数偏小(差不多少log2(first/2)*40cycle)
*/
ge::Status ReduceSumPerf([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes, PerfOutputInfo &perf_res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  GE_ASSERT_TRUE(dims.size() == 2U);
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  GE_ASSERT_TRUE(it != kBlkEleMap.end());
  PerfOutputInfo adds_perf1;
  PerfOutputInfo adds_perf2;
  PerfOutputInfo add_perf1;
  PerfOutputInfo add_perf2;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr split_k = (first / kSymTwo) * kSymTwo;
  Expr tail = first - split_k;
  Expr ele_per_blk = it->second;
  Expr tail_pad = ge::sym::Ceiling(tail / (tail + CreateExpr(1)));
  Expr pad_last = ge::sym::Ceiling(last / ele_per_blk) * ele_per_blk;
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(GenNodeDetail(data_type, data_type, {split_k * pad_last}), adds_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::AddPerf(GenNodeDetail(data_type, data_type, {tail * pad_last}), add_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::AddPerf(GenNodeDetail(data_type, data_type, {(kSymTwo * split_k - kSymTwo) * pad_last}), add_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(GenNodeDetail(data_type, data_type, {last}), adds_perf2));
  perf_res.pipe_res[PipeType::AIV_VEC] = tail_pad * GetPipeCost(adds_perf1, PipeType::AIV_VEC) + tail_pad * GetPipeCost(add_perf1, PipeType::AIV_VEC) +
        GetPipeCost(add_perf2, PipeType::AIV_VEC) + GetPipeCost(adds_perf2, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status ReduceSumApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  return ReduceSumPerf(input_shapes, perf_res);
}

/*
ReduceProdapi的性能公式：
  比较复杂，目前先实现RA形式且isReuseSource=false的场景
  ReduceProd在计算时会触发log2(first)次Mul操作，由于目前symengine不支持，因此不建模
  这会导致计算出的cycle数偏小(差不多少log2(first/2)*40cycle)
*/
ge::Status ReduceProdPerf([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes, PerfOutputInfo &perf_res) {
  std::string data_type = input_shapes[0].data_type;
  auto dims = input_shapes[0].dims;
  GE_ASSERT_TRUE(dims.size() == 2U);
  auto it = kBlkEleMap.find(input_shapes[0].data_type);
  GE_ASSERT_TRUE(it != kBlkEleMap.end());
  PerfOutputInfo adds_perf1;
  PerfOutputInfo adds_perf2;
  PerfOutputInfo mul_perf1;
  PerfOutputInfo mul_perf2;
  Expr first = dims[0];
  Expr last = dims[1];
  Expr split_k = (first / kSymTwo) * kSymTwo;
  Expr remain = first - split_k;
  Expr remain_pad = ge::sym::Ceiling(remain / (remain + CreateExpr(1)));
  Expr ele_per_blk = it->second;
  Expr pad_last = ge::sym::Ceiling(last / ele_per_blk) * ele_per_blk;
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(GenNodeDetail(data_type, data_type, {pad_last * split_k}), adds_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MulPerf(GenNodeDetail(data_type, data_type, {pad_last * remain}), mul_perf1));
  GE_ASSERT_SUCCESS(ascendcperf::MulPerf(GenNodeDetail(data_type, data_type, {(kSymTwo * split_k - kSymTwo) * pad_last}), mul_perf2));
  GE_ASSERT_SUCCESS(ascendcperf::AddsPerf(GenNodeDetail(data_type, data_type, {last}), adds_perf2));
  perf_res.pipe_res[PipeType::AIV_VEC] = remain_pad * GetPipeCost(adds_perf1, PipeType::AIV_VEC) + remain_pad * GetPipeCost(mul_perf1, PipeType::AIV_VEC) +
        GetPipeCost(mul_perf2, PipeType::AIV_VEC) + GetPipeCost(adds_perf2, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status ReduceProdApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  return ReduceProdPerf(input_shapes, perf_res);
}

ge::Status ReduceMeanApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!output_shapes.empty() && !input_shapes.empty());
  auto dims = input_shapes[0].dims;
  GE_ASSERT_TRUE(dims.size() == 2U);
  PerfOutputInfo reduce_perf;
  PerfOutputInfo muls_perf;
  GE_ASSERT_SUCCESS(ReduceSumPerf(input_shapes, reduce_perf));
  GE_ASSERT_SUCCESS(ascendcperf::MulsPerf(GenNodeDetail(input_shapes[0].data_type, input_shapes[0].data_type, {dims[1]}), muls_perf));
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(reduce_perf, PipeType::AIV_VEC) + GetPipeCost(muls_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

/*
Gatherapi的性能公式：
  DataCopy一次：处理src1的shape(gm->ub)
  DataCopy一次：处理src0的shape(gm->ub)
  Cast一次：处理src1的shape(int64_t->int32_t)
  Muls一次：处理src1的shape(int32_t)
  Gather一次：处理src1的shape
*/
ge::Status GatherApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  Expr data_size0;
  Expr data_size1;
  PerfOutputInfo load_perf0;
  PerfOutputInfo load_perf1;
  PerfOutputInfo cast_perf;
  PerfOutputInfo muls_perf;
  PerfOutputInfo gather_perf;
  GE_ASSERT_SUCCESS(GetDatasize(input_shapes[0], data_size0));
  GE_ASSERT_SUCCESS(GetDatasize(input_shapes[1], data_size1));
  GE_ASSERT_SUCCESS(ascendcperf::LoadPerf(GenNodeDetail(input_shapes[0].data_type, input_shapes[0].data_type, {data_size0}), load_perf0), "Gen LoadApi perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::LoadPerf(GenNodeDetail(input_shapes[1].data_type, input_shapes[1].data_type, {data_size1}), load_perf1), "Gen LoadApi perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::CastPerf(GenNodeDetail(input_shapes[1].data_type, "int32", {data_size0}), cast_perf), "Gen Cast perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::MulsPerf(GenNodeDetail("int32", "int32", {data_size1}), muls_perf), "Gen Muls perf Failed.");
  GE_ASSERT_SUCCESS(ascendcperf::GatherPerf(GenNodeDetail(input_shapes[0].data_type, input_shapes[0].data_type, {data_size1}), gather_perf), "Gen Gather perf Failed.");
  GE_ASSERT_SUCCESS(UpdateTenary(load_perf0, perf_res));
  GE_ASSERT_SUCCESS(UpdateTenary(load_perf1, perf_res));
  perf_res.pipe_res[PipeType::AIV_MTE2] = GetPipeCost(load_perf0, PipeType::AIV_MTE2) + GetPipeCost(load_perf0, PipeType::AIV_MTE2);
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(cast_perf, PipeType::AIV_VEC) + GetPipeCost(muls_perf, PipeType::AIV_VEC) + GetPipeCost(gather_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

/*
RemovePad的性能公式：
  执行gathermask操作，重复mergeaxis次
*/
ge::Status RemovePadApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  PerfOutputInfo gather_perf;
  GE_ASSERT_SUCCESS(ascendcperf::GatherMaskPerf(GenNodeDetail(input_shapes[0].data_type, output_shapes[0].data_type, output_shapes[0].dims), gather_perf));
  perf_res.pipe_res[PipeType::AIV_VEC] = GetPipeCost(gather_perf, PipeType::AIV_VEC);
  return ge::SUCCESS;
}

ge::Status DefaultMTE1Api([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  perf_res.pipe_res[PipeType::AICORE_MTE1] = ge::sym::kSymbolOne;
  return ge::SUCCESS;
}

ge::Status DefaultMTE2Api([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  perf_res.pipe_res[PipeType::AICORE_MTE2] = ge::sym::kSymbolOne;
  return ge::SUCCESS;
}

ge::Status DefaultMTE3Api([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  perf_res.pipe_res[PipeType::AICORE_MTE3] = ge::sym::kSymbolOne;
  return ge::SUCCESS;
}

ge::Status DefaultVECApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  perf_res.pipe_res[PipeType::AIV_VEC] = ge::sym::kSymbolOne;
  return ge::SUCCESS;
}

ge::Status DefaultCUBEApi([[maybe_unused]]const std::vector<TensorShapeInfo> &input_shapes,
              [[maybe_unused]]const std::vector<TensorShapeInfo> &output_shapes,
              [[maybe_unused]]const ge::AscNodePtr &node,
              PerfOutputInfo &perf_res) {
  GE_ASSERT_TRUE(!input_shapes.empty() && !output_shapes.empty());
  perf_res.pipe_res[PipeType::AICORE_CUBE] = ge::sym::kSymbolOne;
  return ge::SUCCESS;
}

EvalCosts &EvalCosts::Instance() {
  static EvalCosts eval_costs;
  return eval_costs;
}

REGISTER_EVAL_FUNC(kMoveGmToL1, MoveGmtoL1Api);
REGISTER_EVAL_FUNC(kMoveUbToGm, StoreApi);
REGISTER_EVAL_FUNC(kMoveGmToUb, LoadApi);
REGISTER_EVAL_FUNC(kMoveL2ToL1, MoveL2ToL1Api);
REGISTER_EVAL_FUNC(kMoveL1ToL0a, MoveL1toL0aApi);
REGISTER_EVAL_FUNC(kMoveL1ToL0b, MoveL1toL0bApi);
REGISTER_EVAL_FUNC(kMoveL0cToL2, MoveL0cToL2Api);
REGISTER_EVAL_FUNC(kMoveL0cToGm, MoveL0cToGmApi);
REGISTER_EVAL_FUNC(kComputeVector, VectorCompute);
REGISTER_EVAL_FUNC(kComputeCube, CubeCompute);
REGISTER_EVAL_FUNC(kAbs, AbsApi);
REGISTER_EVAL_FUNC(kAdds, AddsApi);
REGISTER_EVAL_FUNC(kAdd, AddApi);
REGISTER_EVAL_FUNC(kAnd, AndApi);
REGISTER_EVAL_FUNC(kBlockReduceMax, BlockReduceMaxApi);
REGISTER_EVAL_FUNC(kBlockReduceMin, BlockReduceMinApi);
REGISTER_EVAL_FUNC(kBrcb, BrcbApi);
REGISTER_EVAL_FUNC(kBroadcast, BroadcastApi);
REGISTER_EVAL_FUNC(kCast, CastApi);
REGISTER_EVAL_FUNC(kCopyUbtoUb, CopyUbtoUbApi);
REGISTER_EVAL_FUNC(kCompareScalarEQ, CompareScalarEQApi);
REGISTER_EVAL_FUNC(kCompareScalarGE, CompareScalarGEApi);
REGISTER_EVAL_FUNC(kCompareScalarGT, CompareScalarGTApi);
REGISTER_EVAL_FUNC(kCompareScalarLE, CompareScalarLEApi);
REGISTER_EVAL_FUNC(kCompareScalarNE, CompareScalarNEApi);
REGISTER_EVAL_FUNC(kDiv, DivApi);
REGISTER_EVAL_FUNC(kDuplicate, DuplicateApi);
REGISTER_EVAL_FUNC(kErf, ErfApi);
REGISTER_EVAL_FUNC(kExp, ExpApi);
REGISTER_EVAL_FUNC(kGather, GatherApi);
REGISTER_EVAL_FUNC(kGatherMask, GatherMaskApi);
REGISTER_EVAL_FUNC(kLogicalAnd, LogicalAndApi);
REGISTER_EVAL_FUNC(kLogicalOr, LogicalOrApi);
REGISTER_EVAL_FUNC(kLogicalNot, LogicalNotApi);
REGISTER_EVAL_FUNC(kMaximum, MaxApi);
REGISTER_EVAL_FUNC(kMaxs, MaxsApi);
REGISTER_EVAL_FUNC(kMax, WholeReduceMaxApi);
REGISTER_EVAL_FUNC(kMinimum, MinApi);
REGISTER_EVAL_FUNC(kMins, MinsApi);
REGISTER_EVAL_FUNC(kMin, WholeReduceMinApi);
REGISTER_EVAL_FUNC(kMuls, MulsApi);
REGISTER_EVAL_FUNC(kMul, MulApi);
REGISTER_EVAL_FUNC(kNeg, MulsApi);
REGISTER_EVAL_FUNC(kOr, OrApi);
REGISTER_EVAL_FUNC(kReciprocal, ReciprocalApi);
REGISTER_EVAL_FUNC(kRelu, ReluApi);
REGISTER_EVAL_FUNC(kReduceAll, ReduceAllApi);
REGISTER_EVAL_FUNC(kReduceAny, ReduceAnyApi);
REGISTER_EVAL_FUNC(kReduceMax, ReduceMaxApi);
REGISTER_EVAL_FUNC(kReduceMean, ReduceMeanApi);
REGISTER_EVAL_FUNC(kReduceMin, ReduceMinApi);
REGISTER_EVAL_FUNC(kReduceSum, ReduceSumApi);
REGISTER_EVAL_FUNC(kReduceProd, ReduceProdApi);
REGISTER_EVAL_FUNC(kRemovePad, RemovePadApi);
REGISTER_EVAL_FUNC(kRsqrt, RsqrtApi);
REGISTER_EVAL_FUNC(kSetVectorMask, SetVectorMaskApi);
REGISTER_EVAL_FUNC(kSelect, SelectApi);
REGISTER_EVAL_FUNC(kSigmoid, SigmoidApi);
REGISTER_EVAL_FUNC(kSign, SignApi);
REGISTER_EVAL_FUNC(kSqrt, SqrtApi);
REGISTER_EVAL_FUNC(kSub, SubApi);
REGISTER_EVAL_FUNC(kSum, WholeReduceSumApi);
REGISTER_EVAL_FUNC(kTanh, TanhApi);
REGISTER_EVAL_FUNC(kWholeReduceMax, WholeReduceMaxApi);
REGISTER_EVAL_FUNC(kWholeReduceMin, WholeReduceMinApi);
REGISTER_EVAL_FUNC(kWholeReduceSum, WholeReduceSumApi);
REGISTER_EVAL_FUNC(kZerosLike, DuplicateApi);
REGISTER_EVAL_FUNC(kWhere, VectorSingleOutWithOuterApi);
REGISTER_EVAL_FUNC(kGe, VectorSingleOutWithOuterApi); // 先简单处理，后续需要按照CodeGen实际接口适配
REGISTER_EVAL_FUNC(kEq, VectorSingleOutWithOuterApi); // 先简单处理，后续需要按照CodeGen实际接口适配
REGISTER_EVAL_FUNC(kNe, VectorSingleOutWithOuterApi); // 先简单处理，后续需要按照CodeGen实际接口适配
REGISTER_EVAL_FUNC(kGt, VectorSingleOutWithOuterApi); // 先简单处理，后续需要按照CodeGen实际接口适配
REGISTER_EVAL_FUNC(kLe, VectorSingleOutWithOuterApi); // 先简单处理，后续需要按照CodeGen实际接口适配
REGISTER_EVAL_FUNC(kLt, VectorSingleOutWithOuterApi); // 先简单处理，后续需要按照CodeGen实际接口适配
// 工具场景
REGISTER_EVAL_FUNC(kConstant, VectorCompute);
REGISTER_EVAL_FUNC(kReduction, VectorCompute);
REGISTER_EVAL_FUNC(kStoreReduce, VectorCompute);
REGISTER_EVAL_FUNC(kToType, VectorCompute);
REGISTER_EVAL_FUNC(kFlashSoftmax, SoftmaxFlashV2);
REGISTER_EVAL_FUNC(kDropOut, DropoutCompute);
REGISTER_EVAL_FUNC(kMatMul, MatmulCompute);
REGISTER_EVAL_FUNC(kCalcMean, VectorCompute);
REGISTER_EVAL_FUNC(kCalcRstd, VectorCompute);
REGISTER_EVAL_FUNC(kCalcY, VectorCompute);
REGISTER_EVAL_FUNC(kCalcMeanSlice, VectorCompute);
REGISTER_EVAL_FUNC(kCalcRstdSlice, VectorCompute);
REGISTER_EVAL_FUNC(kVFWelfordPart1Update, VectorCompute);
REGISTER_EVAL_FUNC(kVFWelfordPart1Finalize, VectorCompute);
REGISTER_EVAL_FUNC(kVFCalcYWelford, VectorCompute);

REGISTER_EVAL_FUNC(kUnitMTE1, DefaultMTE1Api);
REGISTER_EVAL_FUNC(kUnitMTE2, DefaultMTE2Api);
REGISTER_EVAL_FUNC(kUnitMTE3, DefaultMTE3Api);
REGISTER_EVAL_FUNC(kUnitVector, DefaultVECApi);
REGISTER_EVAL_FUNC(kUnitCube, DefaultCUBEApi);
} // namespace att
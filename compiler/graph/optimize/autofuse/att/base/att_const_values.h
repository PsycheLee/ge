/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ATT_BASE_ATT_CONST_VALUE_H_
#define ATT_BASE_ATT_CONST_VALUE_H_
#include <string>
#include <cstdint>
#include "base_types.h"

namespace att {
const size_t kBinaryOpFirstArgIdx = 0u;
const size_t kBinaryOpSecondArgIdx = 1u;
const std::string kNullStr = "";
const int32_t kMinusOne = -1;
const int32_t kConstOne = 1;
const int32_t kConstTwo = 2;
const size_t kSizeNumTwo = 2u;
const size_t kIndexOne = 1u;
const size_t kIndexTwo = 2u;
const int32_t kBaseTwo = 2;
const int32_t kMinDimLength = 1;
const auto kNd2NzStartCost = CreateExpr(210U);
const auto kMte1StartCost = CreateExpr(26U);
const auto kHeadCost = CreateExpr(4U);
const auto kInitA = CreateExpr(1U);
const auto kInitB = CreateExpr(1U);
const auto kTempBufSize = CreateExpr(8192U);
const auto kBrcbSize = CreateExpr(8U);
const auto kMaxRepeatTime = CreateExpr(255U);
const auto kSymOneRepeatByteSize = CreateExpr(256U);
const auto kSymTwo = CreateExpr(2U);
const auto kRptSizeHalf = CreateExpr(128);
const auto kRptSizeFloat = CreateExpr(64);
const auto kSymEight = CreateExpr(8U);
const auto kSymFifteen = CreateExpr(15U);
const auto kSymSixteen = CreateExpr(16U);
const auto kSymPowerofSeven = CreateExpr(128U);
const auto kSymPowerofEight = CreateExpr(256U);
const uint64_t kNumZero = 0U;
const uint64_t kNumOne = 1U;
const uint64_t kNumTwo = 2U;
const uint64_t kNumThree = 3U;
const uint64_t kDmaMaxLen = 2U;
const uint64_t kAxisIndex3 = 3U;
inline const std::map<std::string, Expr> kBlkEleMap = {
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

inline const std::map<std::string, Expr> kRptEleMap = {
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

inline const std::map<std::string, Expr> kBrcbRepeatMap = {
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

// options
const std::string kOutputFilePath = "output_file_path";
const std::string kTilingDataTypeName = "tiling_data_type_name";
const std::string kGenExtraInfo = "gen_extra_info";
const std::string kVariableReplace = "do_variable_replace";
const std::string kDumpDebugInfo = "dump_debug_info";
const std::string kGenTilingDataDef = "gen_tiling_data_def";
const std::string kWithTilingContext = "with_tiling_context";
const std::string kDefaultFilePath = "./";
const std::string kDefaultTilingDataTypeName = "TilingData";
const std::string kIsTrue = "1";
const std::string kIsFalse = "0";
const std::string kTilingFuncIdentify = "TilingFunc";
const std::string kDefaultTilingDataFileName = "tiling_data.h";
const std::string kDefaultTilingFuncFileName = "tiling_func.cpp";
const std::string kOpenDT = "open_dt";
const std::string kDTDebug = "dt_debug";
const std::string kHighPrecision = "high_precision";
const std::string kDurationLevelName = "duration_level";
const std::string kDurationLevelDefault = "0";
const std::string kSocVersion = "soc_version";
const std::string kRegisterNoDefault = "";
const std::string kGenConfigType = "solver_type";
const std::string kDTConfigPath = "dt_config_path";
const std::string kTilingScenarioType = "tiling_scenario";
const std::string kAttToolsScenario = "att_tools";
const std::string kAutofuseScenario = "cann_autofuse";
const std::string kGenConfigTypeDefault = "UNKNOWN";

inline const std::string kConstant = "Constant";
inline const std::string kFlashSoftmax = "FlashSoftmax";
inline const std::string kDropOut = "Dropout";
// 各pipe的描述
inline const std::string kUnitMTE1 = "UnitMTE1";
inline const std::string kUnitMTE2 = "UnitMTE2";
inline const std::string kUnitMTE3 = "UnitMTE3";
inline const std::string kUnitCube = "UnitCube";
inline const std::string kUnitVector = "UnitVector";
// mte
inline const std::string kMoveGmToL1 = "T_LoadTscm";
inline const std::string kMoveL2ToL1 = "CopyL2ToL1";
inline const std::string kMoveL1ToL0a = "T_LoadA";
inline const std::string kMoveL1ToL0b = "T_LoadB";
inline const std::string kMoveL0cToL2 = "CopyL0CToL2";
inline const std::string kMoveL0cToGm = "T_FixPipeTrans";
inline const std::string kMoveGmToUb = "Load"; // ASCIR
inline const std::string kLoad = "Load"; // ASCIR
inline const std::string kMoveUbToGm = "Store"; // ASCIR
// cube
inline const std::string kComputeCube = "T_Mmad";
inline const std::string kMatMul = "MatMul";
// vec
inline const std::string kComputeVector = "VectorCompute"; // 默认Vector性能评估公式
// ascendc api名
inline const std::string kAdds = "Adds";
inline const std::string kAnd = "And";
inline const std::string kBrcb = "Brcb";
inline const std::string kBlockReduceMax = "BlockReduceMax";
inline const std::string kBlockReduceMin = "BlockReduceMin";
inline const std::string kCopy = "Copy";
inline const std::string kCompareEQ = "CompareEQ";
inline const std::string kCompareScalarEQ = "CompareScalarEQ";
inline const std::string kCompareGE = "CompareGE";
inline const std::string kCompareScalarGE = "CompareScalarGE";
inline const std::string kCompareGT = "CompareGT";
inline const std::string kCompareScalarGT = "CompareScalarGT";
inline const std::string kCompareLE = "CompareLE";
inline const std::string kCompareScalarLE = "CompareScalarLE";
inline const std::string kCompareLT = "CompareLT";
inline const std::string kCompareScalarLT = "CompareScalarLT";
inline const std::string kCompareNE = "CompareNE";
inline const std::string kCompareScalarNE = "CompareScalarNE";
inline const std::string kPower = "Power";
inline const std::string kDuplicate = "Duplicate";
inline const std::string kGatherMask = "GatherMask";
inline const std::string kMaxs = "Maxs";
inline const std::string kMax = "Max";
inline const std::string kMins = "Mins";
inline const std::string kMuls = "Muls";
inline const std::string kOr = "Or";
inline const std::string kSetVectorMask = "SetVectorMask";
inline const std::string kSigmoid = "Sigmoid";
inline const std::string kWholeReduceMax = "WholeReduceMax";
inline const std::string kWholeReduceMin = "WholeReduceMin";
inline const std::string kWholeReduceSum = "WholeReduceSum";
// 下面均为ASCIR定义（已有性能评估）
inline const std::string kGather = "Gather";
inline const std::string kAbs = "Abs";
inline const std::string kAdd = "Add";
inline const std::string kBroadcast = "Broadcast";
inline const std::string kCast = "Cast";
inline const std::string kDiv = "Div";
inline const std::string kErf = "Erf";
inline const std::string kExp = "Exp";
inline const std::string kLogicalAnd = "LogicalAnd";
inline const std::string kLogicalOr = "LogicalOr";
inline const std::string kLogicalNot = "LogicalNot";
inline const std::string kMaximum = "Maximum";
inline const std::string kMinimum = "Minimum";
inline const std::string kMin = "Min";
inline const std::string kMul = "Mul";
inline const std::string kNeg = "Neg";
inline const std::string kReciprocal = "Reciprocal";
inline const std::string kRelu = "Relu";
inline const std::string kReduceAll = "ReduceAll";
inline const std::string kReduceAny = "ReduceAny";
inline const std::string kReduceMax = "ReduceMax";
inline const std::string kReduceMean = "ReduceMean";
inline const std::string kReduceMin = "ReduceMin";
inline const std::string kReduceSum = "ReduceSum";
inline const std::string kReduceProd = "ReduceProd";
inline const std::string kRemovePad = "RemovePad";
inline const std::string kRsqrt = "Rsqrt";
inline const std::string kSelect = "Select";
inline const std::string kSign = "Sign";
inline const std::string kSqrt = "Sqrt";
inline const std::string kSub = "Sub";
inline const std::string kSum = "Sum";
inline const std::string kTanh = "Tanh";
inline const std::string kWhere = "Where";
inline const std::string kZerosLike = "ZerosLike";
inline const std::string kUb2ub = "Ub2ub";
inline const std::string kGe = "Ge";
inline const std::string kEq = "Eq";
inline const std::string kNe = "Ne";
inline const std::string kGt = "Gt";
inline const std::string kLe = "Le";
inline const std::string kLt = "Lt";
// 下面为暂未有性能评估的ASCIR
inline const std::string kPow = "Pow";
inline const std::string kPad = "Pad";
inline const std::string kLn = "Ln";
inline const std::string kIsnan = "Isnan";
inline const std::string kIsFinite = "IsFinite";
inline const std::string kTrueDiv = "TrueDiv";
inline const std::string kClipByValue = "ClipByValue";
inline const std::string kLeakyRelu = "LeakyRelu";
inline const std::string kBitwiseAnd = "BitwiseAnd";
inline const std::string kFloorDiv = "FloorDiv";
inline const std::string kGelu = "Gelu";
}  // namespace att

#endif  // ATT_BASE_ATT_CONST_VALUE_H_
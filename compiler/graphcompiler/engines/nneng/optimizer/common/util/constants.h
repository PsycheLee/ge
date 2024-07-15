/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_COMMON_UTIL_CONSTANTS_H_
#define FUSION_ENGINE_OPTIMIZER_COMMON_UTIL_CONSTANTS_H_

#include "common/aicore_util_constants.h"

namespace fe {
/* type of AI core and vector core */
constexpr char AI_CORE_TYPE[] = "AiCore";
constexpr char VECTOR_CORE_TYPE[] = "VectorCore";
constexpr char CUBE_CORE_TYPE[] = "CubeCore";
constexpr char kMixCoreType[] = "MixAiCore";
constexpr char TRUE_STR[] = "true";
constexpr char FALSE_STR[] = "false";
constexpr char MUST_PRECOMPILE[] = "need_precompile";
constexpr char TBE_APPEND_ARGS_MODE[] = "l2_mode";
constexpr char TBE_DEVICE_ID[] = "device_id";
constexpr char TBE_DETERMINISTIC[] = "deterministic";
constexpr char OP_STATUS_CHECK[] = "ge.status_check";

constexpr char kFeEngineType[] = "fe.engineType";
// fusion switch
constexpr char const *UB_FUSION = "UBFusion";
constexpr char const *GRAPH_FUSION = "GraphFusion";
// min coefficients of reduce op which needed ub size
const int REDUCE_COEFFICIENTS = 2;
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_COMMON_UTIL_CONSTANTS_H_

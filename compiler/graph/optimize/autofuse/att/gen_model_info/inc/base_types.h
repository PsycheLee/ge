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
#ifndef GENERAL_TILING_GEN_BASE_TYPES_
#define GENERAL_TILING_GEN_BASE_TYPES_
#include <cstdint>
#include <limits>
#include <cstdint>
#include "log.h"

namespace att {
enum SolverType : uint32_t { L0_TILE = 0, L2_TILE, SEARCH_TILE, ERROR };

enum class HardwareDef {
  GM = 0,
  L1,
  L2,
  L0A,
  L0B,
  L0C,
  UB,
  BTBUF,
  CORENUM,
  HARDWAREERR = std::numeric_limits<int32_t>::max()
};

enum class PipeType {
  AIC_MTE1 = 0,
  AIC_MTE2,
  AIC_FIXPIPE,
  AIC_MAC,
  AIV_MTE2,
  AIV_MTE3,
  AIV_VEC,
  AICORE_MTE1,
  AICORE_MTE2,
  AICORE_MTE3,
  AICORE_CUBE,
  AICORE_VEC,
  PIPE_NONE = std::numeric_limits<int32_t>::max()
};

enum class AxisPosition {
  ORIGIN = 0,
  INNER,
  OUTER,
  MERGED,
  POSERR = std::numeric_limits<int32_t>::max()
};

}


#endif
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

#ifndef ATT_BASIC_BASIC_TYPE_H_
#define ATT_BASIC_BASIC_TYPE_H_
#include <limits>
#include <string>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>
#include <fstream>
#include <iostream>
#include <sstream>
#include <cmath>
#include <algorithm>
#include "ascend_ir/expression.h"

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

enum SocVersion {
  Ascend910B2 = 0,
  Ascend910B4,
  Ascend910D,
  Unknown = -1
};

enum class TilingDataType {
  // Axis params
  AXIS_ALIGNED_SIZE = 0,
  AXIS_LOOP_NUM,
  AXIS_TAIL_SIZE,
  SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
  SPLIT_OUTER_AXIS_TAIL_TAIL_SIZE,
  // genera params
  USED_BLOCK_DIM,
  // buffer params
  BUFFER_SIZE,
  TENSOR_SIZE,
  GM_SIZE,
  OUTPUT_GM_SIZE,
  OUTPUT_SINGLE_CORE_SIZE,
  // attr params
  ATTR_PARAMS,
  TILING_DATA_TYPE_ERR = std::numeric_limits<int32_t>::max(),
};

struct AxisTilingData {
  TilingDataType arg_type;
  std::string arg_name;
  std::string arg_expr;
};

using Expr = ge::expression::ExpressionPtr;

struct ExprCmp {
  bool operator()(const Expr &lhs, const Expr &rhs) const
  {
    if (lhs == nullptr) {
      return true;
    }
    if (rhs == nullptr) {
      return false;
    }
    std::string lhs_str = lhs->Str();
    std::string rhs_str = rhs->Str();
    auto cmp_res = lhs_str.compare(rhs_str);
    if (cmp_res < 0) {
      return true;
    }
    return false;
  }
};

template<typename T>
inline Expr CreateExpr(T value) {
  return ge::expression::Expression::CreateExpression(value);
}
}  // namespace

#endif  // ATT_BASIC_BASIC_TYPE_H_

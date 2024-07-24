/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 */
#ifndef ATT_BASIC_BASIC_TYPE_H_
#define ATT_BASIC_BASIC_TYPE_H_
#include <limits>
#include <cstdint>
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
  POSERR = std::numeric_limits<int32_t>::max()
};
}  // namespace

#endif  // ATT_BASIC_BASIC_TYPE_H_
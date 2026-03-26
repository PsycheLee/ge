/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/lowering/shape_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/math_util.h"
#include "common/checker.h"
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include "runtime/rt_external.h"

namespace gert {
namespace {
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGE(ge::GRAPH_FAILED, "[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGE(ge::GRAPH_FAILED, "[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    GELOGE(ge::GRAPH_FAILED, "[Check][PaddingSize] padding_size is negative: %" PRId64, padding_size);
    return false;
  }

  return true;
}

static int64_t GetPaddingSizeFromSocSpec() {
  static std::once_flag g_padding_size_flag;
  static int64_t g_cached_padding_size = 0;

  std::call_once(g_padding_size_flag, []() {
    constexpr uint64_t kAlignBytes = 32U;
    int64_t padding_size = static_cast<int64_t>(kAlignBytes);
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = static_cast<int64_t>(kAlignBytes);
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
}  // namespace
const Shape g_vec_1_shape = {1};

ge::graphStatus CalcAlignedSizeByShape(const Shape &shape, ge::DataType data_type, uint64_t &ret_tensor_size) {
  constexpr uint64_t kAlignBytes = 32U;
  auto shape_size = shape.GetShapeSize();
  int64_t cal_size = 0;
  if (data_type == ge::DT_STRING) {
    uint32_t type_size = 0U;
    GE_ASSERT_TRUE(ge::TypeUtils::GetDataTypeLength(data_type, type_size));
    if (ge::MulOverflow(shape_size, static_cast<int64_t>(type_size), cal_size)) {
      GELOGE(ge::GRAPH_FAILED, "[Calc][TensorSizeByShape] shape_size[%ld] multiplied by type_size[%u] overflowed!",
             shape_size, type_size);
      return ge::GRAPH_FAILED;
    }
  } else {
    cal_size = ge::GetSizeInBytes(shape_size, data_type);
  }
  if (cal_size < 0) {
    GELOGE(ge::GRAPH_FAILED, "[Calc][TensorSizeByShape] shape_size[%" PRId64 "] data_type[%s] failed", shape_size,
           ge::TypeUtils::DataTypeToSerialString(data_type).c_str());
    return ge::GRAPH_FAILED;
  }

  // 不可能溢出，因为ret最大值也只有int64的最大值
  const int64_t padding_size = GetPaddingSizeFromSocSpec();
  ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes)
                    + static_cast<uint64_t>(padding_size);
  return ge::GRAPH_SUCCESS;
}
}  // namespace gert

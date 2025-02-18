/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_FRAMEWORK_COMMON_GE_TILING_SINK_UTIL_H_
#define INC_FRAMEWORK_COMMON_GE_TILING_SINK_UTIL_H_

#include "exe_graph/runtime/data_dependent_interpreter.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/debug/log.h"
#include "runtime/config.h"
#include "runtime/dev.h"
#include "common/ge_common/ge_types.h"
#include "common/checker.h"
#include "graph/ge_context.h"

namespace ge {
namespace {
  constexpr char_t const *kOffline = "offline";
} // namespace

static Status IsSupportTilingSink(gert::DataDependentInterpreter &ddi, bool &is_support) {
  is_support = false;
  std::string tiling_schedule_optimize = "0";
  (void)ge::GetContext().GetOption(ge::TILING_SCHEDULE_OPTIMIZE, tiling_schedule_optimize);
  if (tiling_schedule_optimize != "1") {
    GELOGD("Tiling sink is not supported. If support is needed, configure the tiling_schedule_optimize option.");
    return SUCCESS;
  }

  // 判断是否为离线编译场景，离线场景值根据option判断是否支持tiling下沉
  std::string build_graph_mode;
  const bool is_build_graph_offline =
      ((GetContext().GetOption(OPTION_BUILD_GRAPH_MODE, build_graph_mode) == GRAPH_SUCCESS) &&
       (build_graph_mode.compare(kOffline) == 0));
  if (!is_build_graph_offline) {
    int32_t value = 0;
    constexpr int32_t STUB_DEV_ID = 64;
    GE_CHK_RT_RET(rtGetDeviceCapability(STUB_DEV_ID, RT_MODULE_TYPE_TSCPU, FEATURE_TYPE_MODEL_TASK_UPDATE, &value));
    if (value != RT_DEV_CAP_SUPPORT) {
      GELOGD("tiling sink feature not support.");
      return SUCCESS;
    }
  }

  // 判断算子是否支持tiling下沉在aicpu上执行
  GE_ASSERT_SUCCESS(ddi.IsSupportTilingDependPlacement(static_cast<uint32_t>(gert::TilingPlacement::TILING_ON_AICPU),
                                                       is_support));
  return SUCCESS;
}
}  // namespace ge
#endif  // INC_FRAMEWORK_COMMON_GE_TILING_SINK_UTIL_H_

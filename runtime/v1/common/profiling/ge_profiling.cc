/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "framework/common/profiling/ge_profiling.h"
#include "common/profiling/profiling_manager.h"

#include "runtime/rt.h"
#include "framework/common/debug/log.h"
#include "graph/load/graph_loader.h"
#include "graph/ge_context.h"
#include "framework/common/ge_types.h"

namespace {
constexpr uint16_t kStepStart = 0U;
constexpr uint16_t kStepEnd = 1U;
}  // namespace

// For: msprof/engine/src/prof_acl_core.cpp
ge::Status ProfSetStepInfo(const uint64_t index_id, const uint16_t tag_id, rtStream_t const stream) {
  if ((tag_id != kStepStart) && (tag_id != kStepEnd)) {
    GELOGE(ge::FAILED, "Param tag_id:%u invalid, [0: first run, 1: second run]", static_cast<uint32_t>(tag_id));
    REPORT_PREDEFINED_ERR_MSG(
        "E10001", std::vector<const char_t *>({"value", "parameter", "reason"}),
        std::vector<const char_t *>({std::to_string(static_cast<int32_t>(tag_id)).c_str(), "tag_id",
                                     "tag id must be 0 when first run, must be 1 when second run"}));
    return ge::FAILED;
  }

  int32_t device_id = 0;
  const rtError_t rt_ret = rtGetDevice(&device_id);
  if (rt_ret != RT_ERROR_NONE) {
    GELOGE(ge::RT_FAILED, "[Get][LogicDeviceId]Failed, ret %d", rt_ret);
    REPORT_INNER_ERR_MSG("E19999", "Get logic device id failed, ret %d", rt_ret);
    return ge::RT_FAILED;
  }

  const uint32_t prof_dev_id = static_cast<uint32_t>(device_id);
  auto &prof_mgr = ge::ProfilingManager::Instance();
  prof_mgr.SetStepInfoIndex(static_cast<int64_t>(index_id));
  return prof_mgr.ProfileStepInfo(index_id, ge::kInvalidModelId, tag_id, stream, prof_dev_id);
}

ge::Status ProfGetDeviceFormGraphId(const uint32_t graph_id, uint32_t &device_id) {
  return ge::ProfilingManager::Instance().GetDeviceIdFromGraph(graph_id, device_id);
}

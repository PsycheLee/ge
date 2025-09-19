/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_LOG_H
#define AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_LOG_H

// LLM_ERROR_CODES has been defined in metadef, that will cause can't find the info in llm_error_codes.h
#include "llm_datadist/llm_error_codes.h"
#include "common/ge_common/debug/log.h"
#include "runtime/rt_error_codes.h"
#include "base/err_msg.h"

namespace llm {
inline ge::Status ConvertAclError2Ge(int32_t ret) {
  return static_cast<ge::Status>(ret);
}

// If expr is not 0, print the log and return
#define LLM_CHK_ACL_RET(expr)                                                   \
  do {                                                                          \
    const int32_t _ret = static_cast<int32_t>(expr);                          \
    if (_ret != RT_ERROR_NONE) {                                                            \
      REPORT_INNER_ERR_MSG("E19999", "Call %s fail, ret: 0x%X", #expr, static_cast<uint32_t>(_ret));      \
      GELOGE(ge::RT_FAILED, "Call rt api failed, ret: 0x%X", static_cast<uint32_t>(_ret));             \
      return llm::ConvertAclError2Ge(_ret);                                      \
    }                                                                           \
  } while (false)
}

#define LLM_CHK_ACL(expr)                                              \
  do {                                                                 \
    const rtError_t _rt_err = (expr);                \
    if (_rt_err != RT_ERROR_NONE) {                                                 \
      GELOGE(ge::RT_FAILED, "Call rt api failed, ret: 0x%X", static_cast<uint32_t>(_rt_err)); \
    }                                                                  \
  } while (false)

#define LLM_FREE_ACL_LOG(addr)                                        \
  do {                                                              \
    if ((addr) != nullptr) {                                        \
      const rtError_t error = rtFree(addr);     \
      if (error != RT_ERROR_NONE) {                                 \
        GELOGE(ge::RT_FAILED, "Call rtFree failed, error:  0x%X", static_cast<uint32_t>(error)); \
      }                                                             \
      (addr) = nullptr;                                             \
    }                                                               \
  } while (false)

#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_LOG_H

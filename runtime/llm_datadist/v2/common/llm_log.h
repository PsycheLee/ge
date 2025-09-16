/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LLM_LOG_H
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LLM_LOG_H

// LLM_ERROR_CODES has been defined in metadef, that will cause can't find the info in llm_error_codes.h
#include "llm_datadist/llm_error_codes.h"
#include "common/ge_common/debug/log.h"
#include "base/err_msg.h"
#include "acl/acl.h"

namespace llm {
inline ge::Status ConvertAclError2Ge(int32_t ret) {
    const static std::map<int32_t, ge::Status> acl_to_ge_status = {
      {static_cast<int32_t>(ACL_ERROR_RT_STREAM_SYNC_TIMEOUT), ge::LLM_TIMEOUT}};
    const auto &it = acl_to_ge_status.find(ret);
    if (it != acl_to_ge_status.cend()) {
      return it->second;
    }
    return static_cast<ge::Status>(ret);
}

// If expr is not 0, print the log and return
#define LLM_CHK_ACL_RET(expr)                                                   \
  do {                                                                          \
    const aclError _ret = (expr);                          \
    if (_ret != ACL_ERROR_NONE) {                                                            \
      REPORT_INNER_ERR_MSG("E19999", "Call %s fail, ret: 0x%X", #expr, static_cast<int32_t>(_ret));      \
      GELOGE(ge::RT_FAILED, "Call aclrt api failed, ret: 0x%X", static_cast<int32_t>(_ret));             \
      return llm::ConvertAclError2Ge(static_cast<int32_t>(_ret));                                      \
    }                                                                           \
  } while (false)

#define LLM_CHK_ACL(expr)                                              \
  do {                                                                 \
    const aclError _rt_err = (expr);                \
    if (_rt_err != ACL_ERROR_NONE) {                                                 \
      GELOGE(ge::RT_FAILED, "Call aclrt api failed, ret: 0x%X", static_cast<int32_t>(_rt_err)); \
    }                                                                  \
  } while (false)

#define LLM_FREE_ACL_LOG(addr)                                        \
  do {                                                              \
    if ((addr) != nullptr) {                                        \
      const aclError error = aclrtFree(addr);     \
      if (error != ACL_ERROR_NONE) {                                 \
        GELOGE(ge::RT_FAILED, "Call aclrtFree failed, error: %#x", static_cast<int32_t>(error)); \
      }                                                             \
      (addr) = nullptr;                                             \
    }                                                               \
  } while (false)
}
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LLM_LOG_H

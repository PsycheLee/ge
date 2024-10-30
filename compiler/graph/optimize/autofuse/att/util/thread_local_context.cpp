/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "thread_local_context.h"
#include "common_utils/error_code.h"

namespace att {
ThreadLocalContext &GetThreadLocalContext() {
  static thread_local ThreadLocalContext thread_context;
  return thread_context;
}

Status ThreadLocalContext::GetOption(const std::string &key, std::string &option) {
  const std::map<std::string, std::string>::const_iterator global_iter = all_options_.find(key);
  if (global_iter != all_options_.end()) {
    option = global_iter->second;
    return SUCCESS;
  }
  return INPUT_PARAM_NULL;
}

void ThreadLocalContext::SetOption(const std::map<std::string, std::string> &options_map) {
  all_options_ = options_map;
}
}
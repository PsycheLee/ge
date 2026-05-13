/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/update_host_args_context.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "exe_graph/runtime/gert_mem_block.h"

namespace gert {
uintptr_t UpdateHostArgsContext::GetWorkspaceAddr() const {
  auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    return 0;
  }
  
  auto ws_vec = GetOutputPointer<std::vector<GertMemBlock*>>(
      static_cast<size_t>(additional_output_start) +
      static_cast<size_t>(AdditionalOutputIndex::kWorkSpace));
  
  if (ws_vec == nullptr || ws_vec->empty()) {
    return 0;
  }
  
  return reinterpret_cast<uintptr_t>(ws_vec->front()->GetAddr());
}
}  // namespace gert
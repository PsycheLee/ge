/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/checker.h"
#include "graph/utils/file_utils.h"
#include "can_fuse/backend/backend_utils.h"
#include "asc_backend_post_processor.h"

namespace ge {
Status AscBackendPostProcessor::Do(const ComputeGraphPtr &graph) const {
  const int32_t ret = CreateDir(kPostProcessDir);
  if (ret != 0) {
    GELOGW("[DumpGraph][CreateDir] Create dump graph dir failed, path:%s", kPostProcessDir.c_str());
    kPostProcessDir = "./";
  }
  const auto start = std::chrono::high_resolution_clock::now();
  GE_ASSERT_SUCCESS(adapter_.DoBeforePass(graph));
  GE_ASSERT_SUCCESS(pass_.Run(graph));
  GE_ASSERT_SUCCESS(adapter_.DoAfterPass(graph));
  const auto end = std::chrono::high_resolution_clock::now();
  GEEVENT("[AUTOFUSE_PERFTRACE] The time cost of [PostProcess] in [CanFuse] is [%lu] micro seconds.",
          std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return SUCCESS;
}
}  // namespace ge
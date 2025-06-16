/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist_base.h"
#include "common/plugin/ge_util.h"
#include "llm_datadist.h"
#include "llm_datadist_v3.h"

namespace llm {
std::unique_ptr<LLMDataDistBase> LLMDataDistFactory::Create(const ge::AscendString &local_rank_info,
                                                            uint64_t cluster_id) {
  if (local_rank_info.GetLength() != 0U) {
    GELOGI("Create LLMDataDistV3, cluster_id = %ld", cluster_id);
    return ge::MakeUnique<LLMDataDistV3>(cluster_id);
  } else {
    GELOGI("Create LLMDataDist, cluster_id = %ld", cluster_id);
    return ge::MakeUnique<LLMDataDist>(cluster_id);
  }
}
}  // namespace llm

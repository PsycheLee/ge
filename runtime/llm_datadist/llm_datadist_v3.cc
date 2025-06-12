/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist_v3.h"
#include "llm_utils.h"
#include "v2/llm_datadist_timer.h"
#include "v2/statistic_manager.h"
#include "common/plugin/ge_util.h"

namespace llm {
ge::Status LLMDataDistV3::LLMDataDistInitialize(const std::map<ge::AscendString, ge::AscendString> &options) {
  return ge::SUCCESS;
}

void LLMDataDistV3::LLMDataDistFinalize() {
  return;
}

ge::Status LLMDataDistV3::LinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                              std::vector<ge::Status> &rets,
                                              const LinkCfg &cfg,
                                              const int32_t timeout) {
  return ge::SUCCESS;
}

ge::Status LLMDataDistV3::UnlinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                                std::vector<ge::Status> &rets,
                                                const LinkCfg &cfg,
                                                const int32_t timeout) {
  return ge::SUCCESS;
}

ge::Status LLMDataDistV3::UnregisterCache(int64_t cache_id) {
  return ge::SUCCESS;
}

ge::Status LLMDataDistV3::RegisterCache(const CacheDesc &cache_desc, Cache &cache,
                                        const std::vector<CacheKey> &cache_keys) {
  return ge::SUCCESS;
}
}  // namespace llm

/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "rank_table_generator.h"
#include <atomic>
#include "nlohmann/json.hpp"
#include "llm_datadist/llm_datadist.h"
#include "common/llm_utils.h"
#include "common/mem_utils.h"
#include "rank_table_generator_v1.h"
#include "rank_table_generator_v2.h"

namespace llm {
namespace {
const std::string kConfigVersion = "version";
constexpr const char kConfigVersionV1[] = "1.0";
constexpr const char kConfigVersionV2[] = "1.2";
}

std::unique_ptr<RankTableGenerator> RankTableGeneratorFactory::Create(const std::string &local_comm_res,
                                                                      const std::string &peer_comm_res) {
  nlohmann::json local_res;
  nlohmann::json peer_res;
  std::string local_version;
  std::string peer_version;
  try {
    local_res = nlohmann::json::parse(local_comm_res);
    peer_res = nlohmann::json::parse(peer_comm_res);
    LLMUtils::AssignRequired(local_version, kConfigVersion, local_res);
    LLMUtils::AssignRequired(peer_version, kConfigVersion, peer_res);
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Invalid json, exception:%s", e.what());
    return nullptr;
  }

  if (local_version != peer_version) {
    GELOGE(ge::LLM_PARAM_INVALID, "local and peer version in option:%s must be the same now.",
           llm_datadist::OPTION_LOCAL_COMM_RES);
    return nullptr;
  }

  if (local_version != kConfigVersionV1 && local_version != kConfigVersionV2) {
    GELOGE(ge::LLM_PARAM_INVALID, "version in option:%s only support %s and %s.",
           llm_datadist::OPTION_LOCAL_COMM_RES, kConfigVersionV1, kConfigVersionV2);
    return nullptr;
  }

  if (local_version == kConfigVersionV1) {
    return MakeUnique<RankTableGeneratorV1>(local_comm_res, peer_comm_res);
  }
  return MakeUnique<RankTableGeneratorV2>(local_comm_res, peer_comm_res);
}

std::string CommNameGenerator::Generate() {
  static std::atomic<uint64_t> id{0};
  return std::to_string(getpid()) + "_" + std::to_string(id++);
}
}  // namespace llm

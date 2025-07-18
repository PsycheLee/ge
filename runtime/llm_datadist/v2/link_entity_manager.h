/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_ENTITY_MANAGER_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_ENTITY_MANAGER_H_

#include <map>
#include <mutex>
#include "comm_entity_manager.h"
#include "link_entity.h"

namespace llm {
class LinkEntityManager : public CommEntityManager {
 public:
  LinkEntityManager() = default;
  ~LinkEntityManager() override = default;
  ge::Status Initialize() const;
  void Finalize() override;
  ge::Status CreateEntity(const LinkEntityInfo &entity_info, LinkEntityPtr &entity_ptr);
  ge::Status DestroyEntity(uint64_t peer_cluster_id);
  EntityPtr GetEntityByRemoteClusterId(const uint64_t remote_cluster_id) override;
  ge::Status RemapRegisteredMemory(const std::vector<LLMMemInfo> &mem_infos);
  size_t GetEntitySize();
  void Dump();

 private:
  std::mutex mutex_;
  std::map<uint64_t, LinkEntityPtr> entity_map_{};
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_ENTITY_MANAGER_H_

/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_ENTITY_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_ENTITY_H_

#include "comm_entity.h"

namespace llm {
struct LinkEntityInfo {
  uint64_t peer_cluster_id;
  uint32_t peer_rank_id;
  uint64_t local_cluster_id;
  uint32_t local_rank_id;
  HcclCommConfig comm_config;
  std::string rank_table;
  vector<void *> register_mem_handles;
  HcclComm comm;
  int32_t link_timeout;
  uint64_t peer_cache_table_addr;
  uint64_t peer_cache_table_size;
};

class LinkEntity : public CommEntity {
 public:
  explicit LinkEntity(const LinkEntityInfo &info)
    : CommEntity(0U, info.peer_cluster_id, info.peer_rank_id, info.local_cluster_id, info.local_rank_id, {}),
      entity_info_(info) {};
  ~LinkEntity() override = default;
  ge::Status Initialize();
  ge::Status Finalize();
  const LinkEntityInfo &GetEntityInfo() const;

 private:
  LinkEntityInfo entity_info_;
};
using LinkEntityPtr = std::shared_ptr<LinkEntity>;
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_LINK_ENTITY_H_

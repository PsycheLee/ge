/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "v2/comm_mem_manager.h"
#include "graph/def_types.h"

namespace llm {
void CommMemManager::Finalize() {
  comm_mem_addrs_.clear();
  return;
}

ge::Status CommMemManager::RegisterCommMemAddr(void *addr, uint64_t size, HcclMemType type) {
  (void)comm_mem_addrs_.emplace_back(CommAddr{addr, size, type});
  return ge::SUCCESS;
}

const vector<CommAddr> &CommMemManager::GetCommMemAddrs() const {
  return comm_mem_addrs_;
}

ge::Status CommMemManager::RegisterCacheMem(int64_t cache_id,
                                            const CacheDesc &cache_desc,
                                            const std::vector<uintptr_t> &addrs,
                                            int64_t tensor_size) {
  (void)cache_id;
  if (!cache_desc.remote_accessible) {
    GELOGI("No need to register mem, remote_accessible is false");
    return ge::SUCCESS;
  }

  for (const auto &addr : addrs) {
    GE_CHK_BOOL_RET_STATUS(addr != 0U, ge::LLM_PARAM_INVALID, "The addr of cache can not be zero.");
    void *mem_ptr = ge::ValueToPtr(addr);
    HcclMemType mem_type = (cache_desc.placement == static_cast<uint32_t>(CachePlacement::DEVICE))
                            ? HcclMemType::HCCL_MEM_TYPE_DEVICE : HcclMemType::HCCL_MEM_TYPE_HOST;
    GE_CHK_STATUS_RET(RegisterCommMemAddr(mem_ptr, tensor_size, mem_type));
  }
  return ge::SUCCESS;
}
}  // namespace llm

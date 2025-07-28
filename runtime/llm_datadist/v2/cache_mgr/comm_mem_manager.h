/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_COMM_MEM_MANAGER_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_COMM_MEM_MANAGER_H_

#include <vector>
#include "ge/ge_api_types.h"
#include "common/llm_inner_types.h"
#include "hccl/hccl_adapter.h"

namespace llm {
struct CommAddr {
  void *addr;
  uint64_t size;
  HcclMemType type;
};

class CommMemManager {
 public:
  CommMemManager() = default;
  virtual ~CommMemManager() = default;
  virtual void Finalize();
  virtual ge::Status RegisterCommMemAddr(void *addr, uint64_t size, HcclMemType type);
  const vector<CommAddr> &GetCommMemAddrs() const;
  virtual ge::Status RegisterCacheMem(int64_t cache_id, const CacheDesc &cache_desc,
                                      const std::vector<uintptr_t> &addrs,
                                      int64_t tensor_size);
  virtual ge::Status UnregisterCacheMem(int64_t cache_id) {
    (void)cache_id;
    return ge::SUCCESS;
  }

 private:
  std::vector<CommAddr> comm_mem_addrs_;
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_COMM_MEM_MANAGER_H_

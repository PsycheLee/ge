/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_REG_MEM_MANAGER_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_REG_MEM_MANAGER_H_

#include <vector>
#include <mutex>
#include <map>
#include "v2/comm_mem_manager.h"

namespace llm {
class RegMemManager : public CommMemManager {
 public:
  RegMemManager() = default;
  ~RegMemManager() override = default;
  void Finalize() override;
  ge::Status RegisterCommMemAddr(void *addr, uint64_t size, HcclMemType type) override;
  ge::Status RegisterCacheMem(int64_t cache_id, const CacheDesc &cache_desc, const std::vector<uintptr_t> &addrs,
                              int64_t tensor_size) override;
  ge::Status UnregisterCacheMem(int64_t cache_id) override;
  vector<void *> GetAllRegisterMemHandles();

 private:
  std::mutex mutex_;
  std::vector<void *> comm_register_mem_handles_;
  std::map<int64_t, std::vector<void *>> cache_id_to_mem_handles_;
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_REG_MEM_MANAGER_H_

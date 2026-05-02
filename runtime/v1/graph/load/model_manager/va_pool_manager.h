/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_VA_POOL_MANAGER_H_
#define GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_VA_POOL_MANAGER_H_

#include <cstdint>
#include <vector>
#include <memory>
#include "ge/ge_api_types.h"

namespace ge {

struct VaPoolSegment {
  void *va_base = nullptr;
  size_t va_size = 0U;
  size_t va_used_offset = 0U;
  std::unique_ptr<uint8_t[]> host_args;
  uint8_t *host_args_ptr = nullptr;
  size_t host_args_size = 0U;
  size_t host_used_offset = 0U;
  aclrtDrvMemHandle physical_mem = nullptr;
  bool bound = false;
};

class VaPoolManager {
 public:
  VaPoolManager() = default;
  ~VaPoolManager();

  Status Init(uint32_t device_id, size_t built_in_total_len,
              size_t initial_pool_size = 16UL * 1024UL * 1024UL);

  struct AllocationResult {
    void *va_ptr;
    void *host_addr;
  };
  AllocationResult Allocate(size_t size);

  struct SegDefaultInfo {
    std::unique_ptr<uint8_t[]> host_args;
    uint64_t va_base;
  };
  SegDefaultInfo GetDefaultSegInfo();

  size_t GetSegDefaultUsedOffset() const;

  Status BindAllPhysicalMemory();
  Status H2DExtendedSegments(void *stream);
  void Release();

 private:
  std::vector<VaPoolSegment> segments_;
  uint32_t device_id_ = 0U;
  Status ExpandWithNewSegment(size_t min_size);
  static constexpr size_t kDefaultAlignment = 64UL;
};

}  // namespace ge

#endif  // GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_VA_POOL_MANAGER_H_
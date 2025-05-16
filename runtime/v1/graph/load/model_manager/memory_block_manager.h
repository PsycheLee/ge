/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_MEMORY_BLOCK_MANAGER_H
#define AIR_CXX_EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_MEMORY_BLOCK_MANAGER_H
#include <cstdint>
#include <vector>
#include <string>
#include "runtime/mem.h"

namespace ge {
struct RtMemBlock {
  void *addr;
  int64_t size;
  int64_t used_size;
};

class MemoryBlockManager {
 public:
  explicit MemoryBlockManager(const uint32_t mem_type = RT_MEMORY_HBM) : mem_type_(mem_type) {}
  virtual void *Malloc(const std::string &purpose, const int64_t size);
  void Release();
  virtual ~MemoryBlockManager() = default;
 private:
  void *FindFreeMem(const int64_t aligned_size);
 private:
  uint32_t mem_type_;
  std::vector<RtMemBlock> mem_blocks_;
};
}  // namespace ge
#endif  // AIR_CXX_EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_MEMORY_BLOCK_MANAGER_H

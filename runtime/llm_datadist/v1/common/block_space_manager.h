/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_BLOCK_SPACE_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_COMMON_BLOCK_SPACE_MANAGER_H_

#include <queue>
#include <unordered_map>
#include <list>
#include <vector>
#include <mutex>
#include <sstream>
#include "framework/common/ge_inner_error_codes.h"
#include "llm_datadist/llm_engine_types.h"
#include "common/util/mem_utils.h"
#include "common/checker.h"
#include "common/ge_common/string_util.h"

namespace llm {
struct Slot {
  Slot() {}
  Slot(int64_t x, int64_t y) : x_(x), y_(y) {}
  int64_t x_{-1L};
  int64_t y_{-1L};
};

struct TokenBlock {
  int64_t block_index;
  uint64_t block_size;
  uint64_t free_size;
  int32_t ref_count = 0;
  TokenBlock(int32_t index, uint64_t size) : block_index(index), block_size(size), free_size(size) {}
};
using TokenBlockPtr = std::shared_ptr<TokenBlock>;
using BlockTable = std::list<TokenBlockPtr>;

struct SlotsInfo {
  void Init(const size_t max_seq_len, const size_t max_prompt_len, const size_t actual_len) {
    slots_.reserve(max_seq_len);
    if (actual_len > max_prompt_len) {
      GELOGW("The actual_len[%lu] is bigger than max_prompt_len[%lu]", actual_len, max_prompt_len);
      return;
    }
    slots_.resize(max_prompt_len - actual_len, Slot());
  }

  void SlotsInfoPushBack(const Slot &slot) {
    slots_.emplace_back(slot);
  }

  const std::vector<Slot> &GetSlots() const {
    return slots_;
  }

  const Slot &SlotsInfoGetLastSlot() const {
    if (slots_.empty()) {
      static Slot slot;
      return slot;
    }
    return slots_.back();
  }

 private:
  std::vector<Slot> slots_;
};

class BlockAllocator {
 public:
  BlockAllocator(const uint64_t num_blocks, const uint64_t block_size);
  ~BlockAllocator() = default;

  ge::Status Initialize();
  TokenBlockPtr Allocate();
  void Free(TokenBlockPtr block);
  size_t GetNumFreeBlocks() const;

 private:
  std::mutex free_blocks_mutex_;
  uint64_t num_blocks_;
  uint64_t block_size_;
  std::queue<TokenBlockPtr> free_blocks_{};
};
using BlockAllocatorPtr = std::shared_ptr<BlockAllocator>;

class BlockSpaceManager {
 public:
  BlockSpaceManager() = default;
  ~BlockSpaceManager() = default;

  ge::Status Init(const uint64_t max_prompt_len, const uint64_t max_seq_len, const uint64_t num_blocks,
                  const uint64_t block_size = 16UL);
  bool CanAllocate(const LLMReq &req) const;
  ge::Status Allocate(const LLMReq &req);
  bool CanAppendSlot(const LLMReq &req);
  ge::Status AppendSlot(const LLMReq &req);
  const BlockTable &GetBlockTable(const LLMReq &req) {
    return GetBlockTableInside(req);
  }
  const std::vector<Slot> &GetSlots(const LLMReq &req);
  const Slot &GetLastSlot(const LLMReq &req);
  size_t GetNumFreeBlock();
  ge::Status Fork(const LLMReq &parent_req, const LLMReq &child_req);
  void Free(const LLMReq &req);
  std::string GetBlockTableInfo(const LLMReq &req);

 private:
  uint64_t CalcReqBlockNum(const LLMReq &req) const;
  BlockTable &GetBlockTableInside(const LLMReq &req);
  SlotsInfo &GetSlotsInfo(const LLMReq &req);

  std::mutex blocks_mutex_;
  uint64_t num_blocks_;
  uint64_t block_size_;
  uint64_t max_prompt_len_;
  uint64_t max_seq_len_;
  BlockAllocatorPtr block_allocator_;
  std::unordered_map<uint64_t, BlockTable> block_tables_;
  std::unordered_map<uint64_t, SlotsInfo> req_to_slots_info_;
  std::unordered_map<uint64_t, std::string> block_table_info_;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_BLOCK_SPACE_MANAGER_H_

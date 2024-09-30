/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "block_space_manager.h"
#include "common/checker.h"
#include "common/ge_common/string_util.h"
#include "llm_datadist/llm_error_codes.h"

namespace llm {
// clase BlockAllocator
BlockAllocator::BlockAllocator(const uint64_t num_blocks, const uint64_t block_size)
    : num_blocks_(num_blocks), block_size_(block_size) {}

ge::Status BlockAllocator::Initialize() {
  for (uint64_t i = 0UL; i < num_blocks_; i++) {
    auto token_block = std::make_shared<TokenBlock>(i, block_size_);
    GE_ASSERT_NOTNULL(token_block, "TokenBlock make shared fail");
    free_blocks_.emplace(token_block);
  }
  return ge::SUCCESS;
}

TokenBlockPtr BlockAllocator::Allocate() {
  std::lock_guard<std::mutex> lock_guard(free_blocks_mutex_);
  GE_ASSERT_TRUE(!free_blocks_.empty(), "NO free block");
  TokenBlockPtr free_block = free_blocks_.front();
  free_block->ref_count = 1;
  free_blocks_.pop();
  return free_block;
}

void BlockAllocator::Free(TokenBlockPtr block) {
  if (block == nullptr) {
    GELOGE(ge::FAILED, "[BlockAllocator][Free]The block ptr is null");
    return;
  }
  std::lock_guard<std::mutex> lock_guard(free_blocks_mutex_);
  if (block->ref_count == 0) {
    GELOGE(ge::FAILED, "[BlockAllocator][Free]Double free, the block is already free");
    return;
  }
  block->ref_count -= 1;
  if (block->ref_count == 0) {
    free_blocks_.push(block);
    block->free_size = block_size_;
  }
}

size_t BlockAllocator::GetNumFreeBlocks() const {
  return free_blocks_.size();
}

// class BlockSpaceManager
ge::Status BlockSpaceManager::Init(const uint64_t max_prompt_len, const uint64_t max_seq_len, const uint64_t num_blocks,
                                   const uint64_t block_size) {
  max_prompt_len_ = max_prompt_len;
  max_seq_len_ = max_seq_len;
  num_blocks_ = num_blocks;
  block_size_ = block_size;
  GE_ASSERT_TRUE(block_size_ != 0UL, "Block size can't set zero");
  block_allocator_ = ge::MakeShared<BlockAllocator>(num_blocks_, block_size_);
  GE_ASSERT_NOTNULL(block_allocator_, "BlockAllocator make shared fail");
  GE_ASSERT_SUCCESS(block_allocator_->Initialize());
  return ge::SUCCESS;
}

uint64_t BlockSpaceManager::CalcReqBlockNum(const LLMReq &req) const {
  const uint64_t seq_len = req.GetSequenceLen();
  const uint64_t req_blocks_num =
      (seq_len % block_size_ == 0UL) ? seq_len / block_size_ : (seq_len / block_size_) + 1UL;
  return req_blocks_num;
}

bool BlockSpaceManager::CanAllocate(const LLMReq &req) const {
  return (CalcReqBlockNum(req) <= block_allocator_->GetNumFreeBlocks());
}

ge::Status BlockSpaceManager::Allocate(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  const auto exist_table = block_tables_.find(req_id);
  GE_ASSERT_TRUE(exist_table == block_tables_.cend(), "Double allocate, req[%lu] is already allocated", req_id);
  if (!CanAllocate(req)) {
    GELOGE(ge::LLM_NO_FREE_BLOCK, "Free block is not enough. req id:%lu", req_id);
    return ge::LLM_NO_FREE_BLOCK;
  }

  auto &token_blocks = block_tables_[req_id];
  auto &slots_info = req_to_slots_info_[req_id];
  uint64_t left_size = req.GetSequenceLen();
  slots_info.Init(static_cast<size_t>(max_seq_len_), static_cast<size_t>(max_prompt_len_),
                  static_cast<size_t>(left_size));

  while (left_size > block_size_) {
    const auto &block = block_allocator_->Allocate();
    GE_ASSERT_NOTNULL(block);
    block->free_size = 0UL;
    token_blocks.push_back(block);
    for (uint64_t i = 0UL; i < block_size_; i++) {
      slots_info.SlotsInfoPushBack(Slot(block->block_index, static_cast<int64_t>(i)));
    }
    left_size -= block_size_;
  }
  if (left_size > 0UL) {
    const auto &block = block_allocator_->Allocate();
    GE_ASSERT_NOTNULL(block);
    block->free_size = block->block_size - left_size;
    token_blocks.push_back(block);
    for (uint64_t i = 0UL; i < left_size; i++) {
      slots_info.SlotsInfoPushBack(Slot(block->block_index, static_cast<int64_t>(i)));
    }
  }

  return ge::SUCCESS;
}

// 限制条件 每次append只增加1个slot
bool BlockSpaceManager::CanAppendSlot(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  const auto &token_blocks = GetBlockTableInside(req);
  if (token_blocks.empty()) {
    GELOGW("The req[%lu] block table is empty", req_id);
    return false;
  }
  const auto &block = token_blocks.back();
  // 最后一个block还有空余
  if (block->free_size != 0UL) {
    return true;
  }
  // 所有block都占满 还有free block可申请
  if (block_allocator_->GetNumFreeBlocks() > 0UL) {
    return true;
  }
  return false;
}

// 限制条件 每次调用append只增加1个slot
ge::Status BlockSpaceManager::AppendSlot(const LLMReq &req) {
  GE_ASSERT_TRUE(block_size_ != 0UL, "Block size is 0, please check option");
  const auto req_id = req.GetReqId();
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  auto &token_blocks = GetBlockTableInside(req);
  GE_ASSERT_TRUE(!(token_blocks.empty()), "[BlockSpaceManager][AppendSlot]The req[%lu] block table is empty", req_id);
  // 获取 last block
  const auto &block = token_blocks.back();
  const uint64_t seq_len_new = req.GetSequenceLen();
  const uint64_t seq_len_old = token_blocks.size() * block_size_ - block->free_size;
  uint64_t cur_need_slot_num = seq_len_new - seq_len_old;
  auto &slot_info = GetSlotsInfo(req);
  while (cur_need_slot_num > 0UL) {
    // 最后一个block还有空余
    if (block->free_size != 0UL) {
      slot_info.SlotsInfoPushBack(Slot(block->block_index, static_cast<int64_t>(block->block_size - block->free_size)));
      (block->free_size)--;
    } else {
      // 最后一个block所有slot都占满 需要再次申请
      const auto &new_block = block_allocator_->Allocate();
      if (new_block == nullptr) {
        GELOGE(ge::LLM_NO_FREE_BLOCK, "Free block is not enough. req id:%lu", req_id);
        return ge::LLM_NO_FREE_BLOCK;
      }
      (new_block->free_size)--;
      token_blocks.push_back(new_block);
      slot_info.SlotsInfoPushBack(Slot(new_block->block_index, 0L));
    }
    cur_need_slot_num--;
  }
  return ge::SUCCESS;
}

BlockTable &BlockSpaceManager::GetBlockTableInside(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  auto req_block_table = block_tables_.find(req_id);
  if (req_block_table == block_tables_.cend()) {
    static std::list<TokenBlockPtr> empty;
    return empty;
  }
  return req_block_table->second;
}

size_t BlockSpaceManager::GetNumFreeBlock() {
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  return block_allocator_->GetNumFreeBlocks();
}

ge::Status BlockSpaceManager::Fork(const LLMReq &parent_req, const LLMReq &child_req) {
  uint64_t parent_req_id = parent_req.GetReqId();
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  auto parent_block_table = block_tables_.find(parent_req_id);
  GE_ASSERT_TRUE(parent_block_table != block_tables_.cend(), "Parent req[%lu] has not allocate, please allocate first",
                 parent_req_id);
  uint64_t child_req_id = child_req.GetReqId();
  const auto child_block_table = block_tables_.find(child_req_id);
  GE_ASSERT_TRUE(child_block_table == block_tables_.cend(), "Double allocate, child req[%lu] is already allocated",
                 child_req_id);

  block_tables_.emplace(child_req_id, parent_block_table->second);
  for (auto &block : parent_block_table->second) {
    block->ref_count += 1;
  }
  return ge::SUCCESS;
}

void BlockSpaceManager::Free(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  auto &token_blocks = GetBlockTableInside(req);
  for (auto &iter : token_blocks) {
    if (iter != nullptr) {
      block_allocator_->Free(iter);
    }
  }
  req_to_slots_info_.erase(req_id);
  block_tables_.erase(req_id);
}

// return vector with {block_index, slot_index}
const std::vector<Slot> &BlockSpaceManager::GetSlots(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  const auto slot_info = req_to_slots_info_.find(req_id);
  if (slot_info == req_to_slots_info_.cend()) {
    static std::vector<Slot> empty;
    return empty;
  }
  return slot_info->second.GetSlots();
}

SlotsInfo &BlockSpaceManager::GetSlotsInfo(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  const auto slot_info = req_to_slots_info_.find(req_id);
  if (slot_info == req_to_slots_info_.cend()) {
    static SlotsInfo slots_info;
    return slots_info;
  }
  return slot_info->second;
}

const Slot &BlockSpaceManager::GetLastSlot(const LLMReq &req) {
  uint64_t req_id = req.GetReqId();
  static Slot empty;
  const auto &slot_info = req_to_slots_info_.find(req_id);
  if (slot_info == req_to_slots_info_.cend()) {
    return empty;
  }
  if (slot_info->second.GetSlots().empty()) {
    return empty;
  }
  return slot_info->second.SlotsInfoGetLastSlot();
}

std::string BlockSpaceManager::GetBlockTableInfo(const LLMReq &req) {
  std::lock_guard<std::mutex> lock_guard(blocks_mutex_);
  const auto &token_blocks = GetBlockTableInside(req);
  std::stringstream ss;
  ss << req.GetReqId() << "-";
  for (const auto &iter : token_blocks) {
    ss << iter->block_index << ",";
  }
  const auto &last_slot = GetLastSlot(req);
  ss << "-" << last_slot.x_ << "," << last_slot.y_;
  return ss.str();
}
}  // namespace llm

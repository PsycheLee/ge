/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <string>
#include "ge/ge_api_types.h"
#include "ge/ge_api.h"
#include "macro_utils/dt_public_scope.h"
#include "inc/external/llm_datadist/llm_engine.h"
#include "common/block_space_manager.h"
#include "macro_utils/dt_public_unscope.h"
#include "common/debug/ge_log.h"

using namespace std;
using namespace ::testing;

namespace ge {
class BlockManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
  }

  void TearDown() override {}
};

TEST_F(BlockManagerTest, CanAllocateTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(200UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(200UL);
    // 200UL > 10UL * 16UL expect false
    EXPECT_FALSE(block_manager.CanAllocate(req));
  }

  {
    llm::LLMReq req;
    req.SetReqId(1);
    req.SetSequenceLen(10UL);
    // 10UL < 10UL * 16UL expect true
    EXPECT_TRUE(block_manager.CanAllocate(req));

    llm::LLMReq req2;
    req2.SetReqId(2);
    req2.SetSequenceLen(150UL);
    // 150UL < 10UL * 16UL expect true
    EXPECT_TRUE(block_manager.CanAllocate(req2));
    EXPECT_EQ(block_manager.Allocate(req2), ge::SUCCESS);
    // 150UL 占用10个block 虽然有剩余slot 但无剩余block expect false
    EXPECT_FALSE(block_manager.CanAllocate(req));
  }
}

TEST_F(BlockManagerTest, AllocateTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(200UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(10UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
  }

  {
    llm::LLMReq req;
    req.SetReqId(1);
    req.SetSequenceLen(200UL);
    EXPECT_FALSE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::LLM_NO_FREE_BLOCK);
  }

  {
    llm::LLMReq req;
    req.SetReqId(2);
    req.SetSequenceLen(10UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
  }
}

TEST_F(BlockManagerTest, CanAppendSlotTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(160UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(144UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);

    // 已申请block都已占满
    EXPECT_TRUE(block_manager.CanAppendSlot(req));
    block_manager.Free(req);
  }

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(150UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);

    // 已申请block未占满
    EXPECT_TRUE(block_manager.CanAppendSlot(req));
    block_manager.Free(req);
  }

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(160UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);

    // 无空间
    EXPECT_FALSE(block_manager.CanAppendSlot(req));
    block_manager.Free(req);
  }

  {
    llm::LLMReq req;
    req.SetReqId(1);
    req.SetSequenceLen(20UL);
    // 未申请 直接调用Append
    EXPECT_FALSE(block_manager.CanAppendSlot(req));
  }
}

TEST_F(BlockManagerTest, AppendSlotTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(150UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(150UL);
    // Not allocate
    EXPECT_NE(block_manager.AppendSlot(req), ge::SUCCESS);

    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
    for (uint64_t i = 1; i <= 10UL; i++) {
      req.SetSequenceLen(150UL + i);
      EXPECT_EQ(block_manager.AppendSlot(req), ge::SUCCESS);
    }
    // for循环结束后 appendslot占满所有block block不足
    req.SetSequenceLen(req.GetSequenceLen() + 1);
    EXPECT_EQ(block_manager.AppendSlot(req), ge::LLM_NO_FREE_BLOCK);
    block_manager.Free(req);
  }

  {
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 10UL);
    llm::LLMReq req;
    req.SetReqId(1);
    req.SetSequenceLen(10UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
    // req1 长度10 占用1个block
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 9UL);
    for (uint64_t i = 1; i <= 10UL; i++) {
      req.SetSequenceLen(10UL + i);
      EXPECT_EQ(block_manager.AppendSlot(req), ge::SUCCESS);
    }
    // req1 append 10次 增加占用1个block 该req1共占用2个block
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 8UL);
    block_manager.Free(req);
  }
}

TEST_F(BlockManagerTest, ForkTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(60UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq parent_req;
    parent_req.SetReqId(0);
    parent_req.SetSequenceLen(60UL);
    EXPECT_TRUE(block_manager.CanAllocate(parent_req));
    EXPECT_EQ(block_manager.Allocate(parent_req), ge::SUCCESS);

    llm::LLMReq child_req;
    child_req.SetReqId(1);
    child_req.SetSequenceLen(60UL);
    EXPECT_EQ(block_manager.Fork(parent_req, child_req), ge::SUCCESS);
  }
}

TEST_F(BlockManagerTest, GetSlotsTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(64UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(64UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
    
    std::vector<llm::Slot> slots = block_manager.GetSlots(req);
    EXPECT_EQ(slots.size(), 64UL);
  }

  {
    llm::LLMReq req;
    req.SetReqId(1);
    req.SetSequenceLen(60UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
    
    std::vector<llm::Slot> slots = block_manager.GetSlots(req);
    // 按照max_prompt_len 左padding
    EXPECT_EQ(slots.size(), 64UL);
  }

  {
    llm::LLMReq req;
    req.SetReqId(2);
    req.SetSequenceLen(60UL);
    
    std::vector<llm::Slot> slots = block_manager.GetSlots(req);
    // 未申请block 返回为0
    EXPECT_EQ(slots.size(), 0UL);
  }
}

TEST_F(BlockManagerTest, GetLastSlotTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(64UL, 1024UL, 10UL, 16UL);

  {
    llm::LLMReq req;
    req.SetReqId(0);
    req.SetSequenceLen(64UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
    
    llm::Slot last_slot = block_manager.GetLastSlot(req);
    EXPECT_EQ(last_slot.y_, 15);
  }

  {
    llm::LLMReq req;
    req.SetReqId(1);
    req.SetSequenceLen(60UL);
    EXPECT_TRUE(block_manager.CanAllocate(req));
    EXPECT_EQ(block_manager.Allocate(req), ge::SUCCESS);
    
    llm::Slot last_slot = block_manager.GetLastSlot(req);
    EXPECT_EQ(last_slot.y_, 11);

    req.SetSequenceLen(61UL);
    EXPECT_TRUE(block_manager.CanAppendSlot(req));
    EXPECT_EQ(block_manager.AppendSlot(req), ge::SUCCESS);
    last_slot = block_manager.GetLastSlot(req);
    EXPECT_EQ(last_slot.y_, 12);
  }

  {
    llm::LLMReq req;
    req.SetReqId(2);
    req.SetSequenceLen(10UL);
    
    llm::Slot last_slot = block_manager.GetLastSlot(req);
    EXPECT_EQ(last_slot.y_, -1);
  }
}

TEST_F(BlockManagerTest, FreeTest) {
  llm::BlockSpaceManager block_manager;
  block_manager.Init(60UL, 1024UL, 10UL, 16UL);

  {
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 10UL);

    llm::LLMReq parent_req;
    parent_req.SetReqId(0);
    parent_req.SetSequenceLen(60UL);
    EXPECT_TRUE(block_manager.CanAllocate(parent_req));
    EXPECT_EQ(block_manager.Allocate(parent_req), ge::SUCCESS);
    // 60 sequence len 占用4个blocks
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 6UL);

    llm::LLMReq child_req;
    child_req.SetReqId(1);
    child_req.SetSequenceLen(60UL);
    EXPECT_EQ(block_manager.Fork(parent_req, child_req), ge::SUCCESS);
    // fork child不占用新的blocks 直接复用parent的block
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 6UL);
    block_manager.Free(child_req);
    // 释放子请求 时ref_count - 1 不实际释放block到内存池
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 6UL);
    block_manager.Free(parent_req);
    // 父子请求全部释放 ref_count 为0 实际释放block到内存池
    EXPECT_EQ(block_manager.GetNumFreeBlock(), 10UL);
  }

  llm::BlockAllocator block_alloc(10UL, 16UL);
  block_alloc.Initialize();
  {
    EXPECT_EQ(block_alloc.GetNumFreeBlocks(), 10UL);
    auto block = block_alloc.Allocate();
    EXPECT_TRUE(block != nullptr);
    EXPECT_EQ(block_alloc.GetNumFreeBlocks(), 9UL);
    // 健壯性測試
    block_alloc.Free(nullptr);
    block_alloc.Free(block);
    // 重複釋放測試
    block_alloc.Free(block);
    EXPECT_EQ(block_alloc.GetNumFreeBlocks(), 10UL);
  }
}

}  // namespace ge

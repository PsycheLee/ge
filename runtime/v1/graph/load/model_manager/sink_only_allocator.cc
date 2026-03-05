/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "sink_only_allocator.h"
#include <checker.h>
#include "exe_graph/runtime/gert_tensor_data.h"

namespace gert::memory {
  const std::string kMallocPurpose = "davinci_model_load";
  std::vector<GertMemBlock*> allocated_blocks_;
  std::mutex blocks_mutex_; // 多线程保护容器操作
  SinkOnlyAllocator::SinkOnlyAllocator()
    : GertAllocator(-1, kTensorPlacementEnd) {}
  SinkOnlyAllocator::~SinkOnlyAllocator() noexcept {
    GELOGI("SinkOnlyAllocator::~SinkOnlyAllocator start to free all sinkOnlyGertMemBlock objects");
    std::lock_guard<std::mutex> lock(blocks_mutex_); // 线程安全
    // 遍历释放所有 sinkOnlyGertMemBlock 对象（仅释放对象本身，底层内存由其他位置处理）
    size_t freed_count = 0;
    for (auto block : allocated_blocks_) {
      if (block != nullptr) {
        delete block;
        freed_count++;
        GELOGI("SinkOnlyAllocator::~SinkOnlyAllocator: freed sinkOnlyGertMemBlock %p", block);
      }
    }
    allocated_blocks_.clear(); // 清空容器
    GELOGI("SinkOnlyAllocator::~SinkOnlyAllocator: total freed %zu sinkOnlyGertMemBlock objects", freed_count);
  }

  GertTensorData SinkOnlyAllocator::MallocTensorData(size_t size) {
    (void)size;
    return {};
  }

  GertMemBlock *SinkOnlyAllocator::Malloc(size_t size) {
    GE_ASSERT_NOTNULL(allocator_);
    if (size == 0) {
      GELOGW("SinkOnlyAllocator Malloc size is 0, return nullptr");
      return nullptr;
    }
    void* ptr = allocator_->Malloc(kMallocPurpose, size);
    if (ptr == nullptr) {
      GELOGE(ge::FAILED, "SinkOnlyAllocator MemoryBlockManager Malloc failed, size: %zu", size);
      return nullptr;
    }
    auto sinkOnlyGertMemBlock = new SinkOnlyGertMemBlock(ptr);
    std::lock_guard<std::mutex> lock(blocks_mutex_);
    allocated_blocks_.push_back(sinkOnlyGertMemBlock);
    return sinkOnlyGertMemBlock;
  }

  void SinkOnlyAllocator::Free(GertMemBlock *block) {
    (void)block;
  }

  ge::graphStatus SinkOnlyAllocator::FreeAt(int64_t stream_id, GertMemBlock *block) {
    (void)stream_id;
    (void)block;
    return ge::SUCCESS;
  }

  int64_t SinkOnlyAllocator::GetStreamNum() {
    return 1LL;
  }

  ge::graphStatus SinkOnlyAllocator::SetL1Allocator(ge::Allocator *allocator) {
    (void)allocator;
    return ge::SUCCESS; // 若框架要求GRAPH_SUCCESS，需改为ge::GRAPH_SUCCESS
  }

  TensorData SinkOnlyAllocator::MallocTensorDataFromL1(size_t size) {
    (void)size;
    return TensorData();
  }

  ge::graphStatus SinkOnlyAllocator::ShareFromTensorData(const TensorData &td, GertTensorData &gtd) {
    (void)td;
    (void)gtd;
    return ge::GRAPH_SUCCESS;
  }
} // namespace gert::memory


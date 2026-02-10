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
#include "core/utils/tensor_utils.h"

namespace gert::memory {
  const std::string kMallocPurpose = "davinci_model_load";
  SinkOnlyAllocator::SinkOnlyAllocator()
    : GertAllocator(-1, kTensorPlacementEnd) {}
  SinkOnlyAllocator::~SinkOnlyAllocator() noexcept = default;


  GertTensorData SinkOnlyAllocator::MallocTensorData(size_t size) {
    if (static_cast<size_t>(index_) > addr_.size()) {
      GELOGE(ge::FAILED, "SinkOnlyAllocator index_ out of range! index_: %" PRId64 ", addr_ size: %zu",
             index_, addr_.size());
      return {};
    }
    uint64_t addr_uint64 = addr_[index_ - 1];
    auto addr_ptr = reinterpret_cast<void*>(addr_uint64);
    if (addr_ptr == nullptr) {
      GELOGE(ge::FAILED, "SinkOnlyAllocator addr_[%lld] is null! index_: %" PRId64, (long long)(index_ - 1), index_);
      return {};
    }
    GertTensorData tensor_data(addr_ptr, size, GetPlacement(), GetStreamId());
    return tensor_data;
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
    return sinkOnlyGertMemBlock;
  }

  void SinkOnlyAllocator::Free(GertMemBlock *block) {
    GELOGW("SinkOnlyAllocator Free: empty implementation");
  }

  ge::graphStatus SinkOnlyAllocator::FreeAt(int64_t stream_id, GertMemBlock *block) {
    return ge::SUCCESS;
  }

  int64_t SinkOnlyAllocator::GetStreamNum() {
    return 1LL;
  }

  ge::graphStatus SinkOnlyAllocator::SetL1Allocator(ge::Allocator *allocator) {
    return ge::SUCCESS;
  }

  TensorData SinkOnlyAllocator::MallocTensorDataFromL1(size_t size) {
    GELOGW("SinkOnlyAllocator::MallocTensorDataFromL1: empty implementation (not supported)");
    return TensorData();
  }

  ge::graphStatus SinkOnlyAllocator::ShareFromTensorData(const TensorData &td, GertTensorData &gtd) {
    GELOGE(ge::FAILED, "SinkOnlyAllocator::ShareFromTensorData: empty implementation (not supported)");
    return ge::GRAPH_FAILED;  // 框架规范返回GRAPH_FAILED（而非SUCCESS）
  }


} // namespace gert::memory


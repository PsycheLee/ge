// /**
// * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */
// #include "sink_only_allocator.h"
// #include <checker.h>
// #include "core/utils/tensor_utils.h"
//
// namespace gert::memory {
//   const std::string kMallocPurpose = "davinci_model_load";
//   std::vector<GertMemBlock*> allocated_blocks_;
//   std::mutex blocks_mutex_; // 多线程保护容器操作
//   SinkOnlyAllocator::SinkOnlyAllocator()
//     : GertAllocator(-1, kTensorPlacementEnd) {}
//   SinkOnlyAllocator::~SinkOnlyAllocator() noexcept = default;
//   // {
//   //   // GELOGI("SinkOnlyAllocator::~SinkOnlyAllocator start to free all sinkOnlyGertMemBlock objects");
//   //   // std::lock_guard<std::mutex> lock(blocks_mutex_); // 线程安全
//   //   // // 遍历释放所有 sinkOnlyGertMemBlock 对象（仅释放对象本身，底层内存由其他位置处理）
//   //   // size_t freed_count = 0;
//   //   // for (auto block : allocated_blocks_) {
//   //   //   if (block != nullptr) {
//   //   //     delete block;
//   //   //     freed_count++;
//   //   //     GELOGI("SinkOnlyAllocator::~SinkOnlyAllocator: freed sinkOnlyGertMemBlock %p", block);
//   //   //   }
//   //   // }
//   //   // allocated_blocks_.clear(); // 清空容器
//   //   // GELOGI("SinkOnlyAllocator::~SinkOnlyAllocator: total freed %zu sinkOnlyGertMemBlock objects", freed_count);
//   // }
//
//   GertTensorData SinkOnlyAllocator::MallocTensorData(size_t size) {
//     GELOGI("SinkOnlyAllocator::MallocTensorData start, input size: %zu (bytes)", size);
//     if (static_cast<size_t>(index_) > addr_.size()) {
//       GELOGE(ge::FAILED, "SinkOnlyAllocator index_ out of range! index_: %" PRId64 ", addr_ size: %zu",
//              index_, addr_.size());
//       return {};
//     }
//     uint64_t addr_uint64 = addr_[index_ - 1];
//     auto addr_ptr = reinterpret_cast<void*>(addr_uint64);
//     if (addr_ptr == nullptr) {
//       GELOGE(ge::FAILED, "SinkOnlyAllocator addr_[%lld] is null! index_: %" PRId64, (long long)(index_ - 1), index_);
//       return {};
//     }
//     GertTensorData tensor_data(addr_ptr, size, kTensorPlacementEnd, -1);
//     return tensor_data;
//   }
//
//   GertMemBlock *SinkOnlyAllocator::Malloc(size_t size) {
//     GELOGI("SinkOnlyAllocator::Malloc start, input size: %zu (bytes)", size);
//     GE_ASSERT_NOTNULL(allocator_);
//     if (size == 0) {
//       GELOGW("SinkOnlyAllocator Malloc size is 0, return nullptr");
//       return nullptr;
//     }
//     void* ptr = allocator_->Malloc(kMallocPurpose, size);
//     if (ptr == nullptr) {
//       GELOGE(ge::FAILED, "SinkOnlyAllocator MemoryBlockManager Malloc failed, size: %zu", size);
//       return nullptr;
//     }
//     auto sinkOnlyGertMemBlock = new SinkOnlyGertMemBlock(ptr);
//     GELOGI("SinkOnlyAllocator::Malloc: created sinkOnlyGertMemBlock %p", sinkOnlyGertMemBlock);
//     // std::lock_guard<std::mutex> lock(blocks_mutex_);
//     // allocated_blocks_.push_back(sinkOnlyGertMemBlock);
//     return sinkOnlyGertMemBlock;
//   }
//
//   void SinkOnlyAllocator::Free(GertMemBlock *block) {
//     (void)block;
//     GELOGW("SinkOnlyAllocator Free: empty implementation, block ptr: %p", block);
//   }
//
//   ge::graphStatus SinkOnlyAllocator::FreeAt(int64_t stream_id, GertMemBlock *block) {
//     (void)stream_id;
//     (void)block;
//     GELOGW("SinkOnlyAllocator FreeAt: empty implementation, stream_id: %" PRId64 ", block ptr: %p", stream_id, block);
//     return ge::SUCCESS;
//   }
//
//   int64_t SinkOnlyAllocator::GetStreamNum() {
//     GELOGI("SinkOnlyAllocator GetStreamNum: return fixed value 1LL");
//     return 1LL;
//   }
//
//   ge::graphStatus SinkOnlyAllocator::SetL1Allocator(ge::Allocator *allocator) {
//     (void)allocator;
//     GELOGW("SinkOnlyAllocator SetL1Allocator: empty implementation, allocator ptr: %p", allocator);
//     return ge::SUCCESS; // 若框架要求GRAPH_SUCCESS，需改为ge::GRAPH_SUCCESS
//   }
//
//   TensorData SinkOnlyAllocator::MallocTensorDataFromL1(size_t size) {
//     (void)size;
//     GELOGW("SinkOnlyAllocator::MallocTensorDataFromL1: empty implementation (not supported), size: %zu",
//            size);
//     return TensorData();
//   }
//
//   ge::graphStatus SinkOnlyAllocator::ShareFromTensorData(const TensorData &td, GertTensorData &gtd) {
//     (void)td;
//     (void)gtd;
//     GELOGE(ge::FAILED,
//            "SinkOnlyAllocator::ShareFromTensorData: empty implementation (not supported), "
//            "td addr: %p, td size: %zu, gtd addr: %p, gtd size: %zu",
//            td.GetAddr(), td.GetSize(), gtd.GetAddr(), gtd.GetSize());
//     return ge::GRAPH_FAILED;
//   }
// } // namespace gert::memory
//

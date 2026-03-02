// /**
// * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */
// #ifndef AIR_CXX_RUNTIME_V2_KERNEL_MEMORY_SINK_ONLY_ALLOCATOR_H_
// #define AIR_CXX_RUNTIME_V2_KERNEL_MEMORY_SINK_ONLY_ALLOCATOR_H_
// #include <vector>
//
// #include "exe_graph/runtime/gert_mem_allocator.h"
// #include "exe_graph/runtime/gert_mem_block.h"
// #include "graph/load/model_manager/memory_block_manager.h"
//
// namespace gert::memory {
//   class SinkOnlyGertMemBlock : public GertMemBlock {
//   public:
//     explicit SinkOnlyGertMemBlock(void *addr) : addr_(addr) {}
//
//     ~SinkOnlyGertMemBlock() override {
//       addr_ = nullptr;
//     }
//
//     void Free(int64_t stream_id) override {
//       (void)stream_id;
//       free(addr_);
//       addr_ = nullptr;
//     }
//     void *GetAddr() override { return addr_; }
//   private:
//     void *addr_;
//   };
//
//   class SinkOnlyAllocator : public GertAllocator {
//   public:
//     SinkOnlyAllocator();
//     ~SinkOnlyAllocator() noexcept override;
//     GertTensorData MallocTensorData(size_t size) override;
//     GertMemBlock *Malloc(size_t size) override;
//     void Free(GertMemBlock *block) override;
//     ge::graphStatus FreeAt(int64_t stream_id, GertMemBlock *block) override;
//     int64_t GetStreamNum() override;
//     ge::graphStatus SetL1Allocator(ge::Allocator *allocator) override;
//     TensorData MallocTensorDataFromL1(size_t size)  override;
//     ge::graphStatus ShareFromTensorData(const TensorData &td, GertTensorData &gtd) override;
//
//
//     /**
//      * 获取当前分配索引
//      * @return 索引值int64_t
//      */
//     int64_t GetIndex() const {
//       return index_;
//     }
//
//     /**
//      * 设置分配索引（UT/外部适配用）
//      * @param index 待设置的索引值
//      */
//     void SetIndex(int64_t index) {
//       index_ = index;
//     }
//
//     /**
//      * 获取地址列表的常量引用（只读，避免外部修改原数据）
//      * @return 地址列表std::vector<uint64_t>的const&
//      */
//     const std::vector<uint64_t>& GetAddr() const {
//       return addr_;
//     }
//
//     /**
//      * 直接设置地址列表（UT批量赋值用）
//      * @param addr 待设置的地址列表
//      */
//     void SetAddr(const std::vector<uint64_t>& addr) {
//       addr_ = addr;
//     }
//
//     /**
//      * 追加单个地址到列表（UT单地址添加用，贴合业务Malloc的地址记录逻辑）
//      * @param addr 待追加的64位地址值
//      */
//     void AddAddr(uint64_t addr) {
//       addr_.push_back(addr);
//     }
//
//     /**
//      * 获取内存块管理器的智能指针
//      * @return std::shared_ptr<ge::MemoryBlockManager>
//      */
//     std::shared_ptr<ge::MemoryBlockManager> GetAllocator() const {
//       return allocator_;
//     }
//
//     /**
//      * 设置内存块管理器（UT绑定Mock对象核心方法）
//      * @param allocator 待设置的MemoryBlockManager智能指针
//      */
//     void SetAllocator(const std::shared_ptr<ge::MemoryBlockManager>& allocator) {
//       allocator_ = allocator;
//     }
//
//   private:
//     int64_t index_ = 0;
//     std::vector<uint64_t> addr_;
//     std::shared_ptr<ge::MemoryBlockManager> allocator_{};
//   };
// } // namespace gert::memory
// #endif  // AIR_CXX_RUNTIME_V2_KERNEL_MEMORY_SINK_ONLY_ALLOCATOR_H_

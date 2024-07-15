/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/manager/active_memory_allocator.h"
#include <string>
#include "common/math/math_util.h"
#include "common/checker.h"

namespace {
void AlignSize(size_t &size) {
  size = (size + ge::kLargePageSize - 1U) / ge::kLargePageSize * ge::kLargePageSize;
}

uint8_t *Malloc(const std::string &purpose, const rtMemType_t memory_type, const uint32_t device_id,
                size_t &malloc_size) {
  void *memory_addr = nullptr;
  // 2M对齐减少内存浪费，如果不对齐，比如申请大小2.1M，最终驱动会申请4M内存，后面1.9M没使用
  // 对齐后这里就会申请4M，实际使用2.1M剩余的可以继续被复用
  if (malloc_size > ge::kLargePageSize) {
    AlignSize(malloc_size);
  }

  if (rtMalloc(&memory_addr, malloc_size, memory_type, GE_MODULE_NAME_U16) != RT_ERROR_NONE) {
    memory_addr = nullptr;
  }

  GE_PRINT_DYNAMIC_MEMORY(rtMalloc, ge::ToMallocMemInfo(purpose, memory_addr, device_id, GE_MODULE_NAME_U16).c_str(),
                          malloc_size);
  return reinterpret_cast<uint8_t *>(memory_addr);
}

static bool CompareSize(const ge::LogicalMemoryBlock &left, const ge::LogicalMemoryBlock &right) {
  return left.memory_size > right.memory_size;
}
}

namespace ge {
uint8_t *ActiveMemoryAllocator::MallocMemory(const std::string &purpose, LogicalMemorys &logical_memorys,
                                             const uint32_t device_id) {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  used_count_++;
  int64_t memory_size = 0;
  GELOGI("Before malloc logical_memorys:");
  for (auto &logical_memory : logical_memorys) {
    GELOGI("%s", logical_memory.ToString().c_str());
    GE_ASSERT_TRUE(logical_memory.memory_size >= 0);
    if (logical_memory.alloc) {
      memory_size += logical_memory.memory_size;
    }
  }
  GE_ASSERT_TRUE(memory_size >= 0);
  memory_size_ = memory_size;
  for (auto &block : active_memorys_) {
    block.Reset();
  }

  // 用已有内存进行分配
  MallocByActiveMemorys(logical_memorys);
  // 合并连续在一起的内存
  MergeBlocks(logical_memorys);
  // 分配增量ActiveMemory
  MallocActiveMemorys(purpose, logical_memorys);

  GELOGI("After malloc logical_memorys:");
  bool all_success = logical_memorys.empty() ? false : true;
  for (auto &logical_memory : logical_memorys) {
    // 有一个没分配成功最后就返回nullptr
    if (logical_memory.active_addr == nullptr) {
      all_success = false;
    }
    GELOGI("%s", logical_memory.ToString().c_str());
  }

  GELOGI("ActiveMemoryAllocator::MallocMemory device_id = %u, size = %lu used_count = %zu.", device_id, memory_size,
         used_count_);
  return all_success ? logical_memorys[0].active_addr : nullptr;
}

Status ActiveMemoryAllocator::FreeMemory(const uint32_t device_id) {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (used_count_ > 0U) {
    used_count_--;
  }

  if (used_count_ == 0U) {
    for (auto memory : active_memorys_) {
      (void) rtFree(reinterpret_cast<void *>(memory.active_addr));
    }
    active_memorys_.clear();
    memory_size_ = 0;
    maximum_active_addr_ = nullptr;
    peak_size_ = 0U;
  }

  GELOGI("ActiveMemoryAllocator::FreeMemory used_count = %zu device_id = %u", used_count_, device_id);
  return ge::SUCCESS;
}

int64_t ActiveMemoryAllocator::MemorySize() {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  return memory_size_;
}

void ActiveMemoryAllocator::MallocByActiveMemorys(LogicalMemorys &logical_memorys) {
  // 按内存从大到小排序，减少内存浪费
  std::sort(logical_memorys.begin(), logical_memorys.end(), CompareSize);
  for (auto &block : active_memorys_) {
    for (auto &logical_memory : logical_memorys) {
      if (logical_memory.active_addr == reinterpret_cast<uint8_t *>(logical_memory.logical_addr)
          || (logical_memory.active_addr == nullptr)) {
        logical_memory.active_addr = block.Malloc(static_cast<size_t>(logical_memory.memory_size));
      }
    }
  }
  // 恢复原来按逻辑地址排序
  std::sort(logical_memorys.begin(), logical_memorys.end());
}

void ActiveMemoryAllocator::MergeBlocks(LogicalMemorys &logical_memorys) const {
  if (logical_memorys.size() <= 1U) {
    return;
  }
  LogicalMemorys merged_memorys;
  auto logical_memory = logical_memorys[0];
  for (size_t i = 1U; i < logical_memorys.size(); ++i) {
    // logic_memory_base和memory_base都满足连续的，进行合并，零拷贝段不参加合并
    const auto &current = logical_memorys[i];
    const auto &pre = logical_memorys[i - 1U];
    if (current.alloc && (current.logical_addr == (pre.logical_addr + pre.memory_size))
        && ((current.active_addr == (pre.active_addr + pre.memory_size))
            || ((current.active_addr == nullptr) && (pre.active_addr == nullptr))) && (!current.is_zero_copy)) {
      logical_memory.memory_size += current.memory_size;
    } else {
      merged_memorys.emplace_back(logical_memory);
      logical_memory = current;
    }
    // 最后一个直接添加到合并列表
    if (i == (logical_memorys.size() - 1U)) {
      merged_memorys.emplace_back(logical_memory);
    }
  }

  logical_memorys = merged_memorys;
}

void ActiveMemoryAllocator::MallocActiveMemorys(const std::string &purpose, LogicalMemorys &logical_memorys) {
  for (auto &logical_memory : logical_memorys) {
    if (logical_memory.active_addr != nullptr) {
      continue;
    }
    // Malloc memory
    if (logical_memory.alloc) {
      size_t malloc_size = static_cast<size_t>(logical_memory.memory_size);
      logical_memory.active_addr = Malloc(purpose, memory_type_, device_id_, malloc_size);
      if (logical_memory.active_addr == nullptr) {
        return;
      }
      if ((logical_memory.active_addr + malloc_size) > maximum_active_addr_) {
        maximum_active_addr_ = logical_memory.active_addr + malloc_size;
      }

      ActiveMemoryBlock
          active_memory(logical_memory.active_addr, malloc_size, static_cast<size_t>(logical_memory.memory_size));
      active_memorys_.emplace_back(std::move(active_memory));
      std::sort(active_memorys_.begin(), active_memorys_.end());
    } else {
      // 防止地址交叉，取最大内存地址
      logical_memory.active_addr = maximum_active_addr_;
    }
  }

  size_t total_size = 0U;
  size_t used_size = 0U;
  for (auto &active_memory : active_memorys_) {
    GELOGI("%s", active_memory.ToString().c_str());
    total_size += active_memory.total_size;
    used_size += active_memory.used_size;
    if (active_memory.used_size > 0U) {
      (void) rtMemset(active_memory.active_addr, active_memory.used_size, 0U, active_memory.used_size);
    }
  }
  if (used_size > peak_size_) {
    peak_size_ = used_size;
  }
  GELOGI("Total active memory alloc_size:%zu, used_size:%zu, peak_size:%zu", total_size, used_size, peak_size_);
}

uint8_t *ExpandableActiveMemoryAllocator::MallocMemory(const std::string &purpose, int64_t memory_size,
                                                       bool incremental) {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  GE_WARN_ASSERT(support_reserve_mem_address_);
  GE_ASSERT_TRUE(memory_size >= 0);
  // incremental为true是再扩展memory_size大小，否则是扩展到memory_size的大小
  const size_t malloc_size =
      incremental ? (used_memory_size_ + static_cast<size_t>(memory_size)) : static_cast<size_t>(memory_size);
  if (MallocVirtualMemory(malloc_size) != SUCCESS) {
    support_reserve_mem_address_ = false;
    GELOGW("Maybe not support rtReserveMemAddress.");
    return nullptr;
  }
  GE_ASSERT_SUCCESS(MallocPhysicalMemoryAndMap(purpose, malloc_size));
  auto memory_addr = virtual_active_addr_;
  if (incremental) {
    memory_addr = virtual_active_addr_ + used_memory_size_;
    used_memory_size_ += static_cast<size_t>(memory_size);
  } else {
    used_count_++;
    used_memory_size_ = std::max(used_memory_size_, static_cast<size_t>(memory_size));
  }
  GELOGI("[%s] Total[virtual_memory_addr:%p virtual_memory_size:%zu, used_memory_size:%zu],"
         " current[memory_addr:%p memory_size:%lld incremental:%d]", purpose.c_str(), virtual_active_addr_,
         virtual_memory_size_, used_memory_size_, memory_addr, memory_size,
         static_cast<int32_t>(incremental));
  return memory_addr;
}

Status ExpandableActiveMemoryAllocator::FreeMemory() {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (used_count_ > 0U) {
    used_count_--;
  }

  if (used_count_ == 0U) {
    for (const auto &addr : mapped_memory_addrs_) {
      (void) active_memory_allocator_.FreePhysicalMemory(addr.first, addr.second);
    }
    mapped_memory_addrs_.clear();
    used_memory_size_ = 0U;
    if (virtual_active_addr_ != nullptr) {
      active_memory_allocator_.ReleaseVirtualMemory();
      virtual_active_addr_ = nullptr;
    }
  }
  GELOGI("ActiveMemoryAllocator::FreeMemory used_count = %zu device_id = %u", used_count_, device_id_);
  return SUCCESS;
}

Status ExpandableActiveMemoryAllocator::MallocVirtualMemory(const size_t memory_size) {
  const std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (virtual_active_addr_ == nullptr) {
    size_t free_mem = 0U;
    size_t total_mem_size = 0U;
    GE_ASSERT_RT_OK(rtMemGetInfoEx(RT_MEMORYINFO_HBM, &free_mem, &total_mem_size));
    if (total_mem_size == 0U) {
      GE_ASSERT_RT_OK(rtMemGetInfoEx(RT_MEMORYINFO_DDR, &free_mem, &total_mem_size));
    }
    (void) free_mem;
    GE_ASSERT_TRUE(memory_size <= total_mem_size);
    virtual_memory_size_ = total_mem_size;
    virtual_active_addr_ = active_memory_allocator_.ReserveVirtualMemory(virtual_memory_size_, device_id_);
    GE_WARN_ASSERT(virtual_active_addr_ != nullptr);
  }
  return SUCCESS;
}

Status ExpandableActiveMemoryAllocator::MallocPhysicalMemoryAndMap(const std::string &purpose,
                                                                   const size_t memory_size) {
  if (memory_size > used_memory_size_) {
    auto virtual_active_addr = virtual_active_addr_ + used_memory_size_;
    GE_ASSERT_SUCCESS(active_memory_allocator_.MallocPhysicalMemory(purpose, virtual_active_addr,
                                                                    memory_size - used_memory_size_));
    mapped_memory_addrs_.emplace_back(virtual_active_addr, memory_size - used_memory_size_);
  }
  return SUCCESS;
}

ExpandableActiveMemoryAllocatorImp::~ExpandableActiveMemoryAllocatorImp() {
  ReleaseVirtualMemory();
}

uint8_t *ExpandableActiveMemoryAllocatorImp::ReserveVirtualMemory(size_t &virtual_memory_size,
                                                                  const uint32_t device_id) {
  if (virtual_memory_addr_base_ != nullptr) {
    return virtual_memory_addr_base_;
  }

  AlignSize(virtual_memory_size);
  virtual_memory_size_ = virtual_memory_size;

  GE_ASSERT_TRUE((virtual_memory_size_ % page_size_) == 0U);
  const size_t memory_block_count = virtual_memory_size_ / page_size_;
  physical_memorys_.resize(memory_block_count);
  device_id_ = device_id;
  prop_.side = 1U; // device memory
  prop_.devid = device_id;
  prop_.module_id = GE_MODULE_NAME_U16;
  prop_.pg_type = 1U; // huge page
  prop_.mem_type = 0U;
  prop_.reserve = 0U;

  void *virtual_addr = nullptr;
  GE_WARN_ASSERT(rtReserveMemAddress(&virtual_addr, virtual_memory_size_, 0U, nullptr, 1U) == RT_ERROR_NONE);
  virtual_memory_addr_base_ = reinterpret_cast<uint8_t *>(virtual_addr);
  GE_WARN_ASSERT(virtual_memory_addr_base_ != nullptr);
  GEEVENT("virtual_active_addr_base:%p virtual_memory_size:%zu device_id:%u.",
          virtual_memory_addr_base_, virtual_memory_size_, device_id_);
  return virtual_memory_addr_base_;
}

void ExpandableActiveMemoryAllocatorImp::ReleaseVirtualMemory() noexcept {
  if (virtual_memory_addr_base_ != nullptr) {
    (void) FreePhysicalMemory(virtual_memory_addr_base_, virtual_memory_size_);
    (void) rtReleaseMemAddress(virtual_memory_addr_base_);
    GEEVENT("virtual_active_addr_base:%p virtual_memory_size:%zu device_id:%u.",
            virtual_memory_addr_base_, virtual_memory_size_, device_id_);
    virtual_memory_size_ = 0U;
    virtual_memory_addr_base_ = nullptr;
  }
}

Status ExpandableActiveMemoryAllocatorImp::GetIndex(const uint8_t *const virtual_memory_addr,
                                                    const size_t virtual_memory_size,
                                                    size_t &index_begin,
                                                    size_t &index_end) const {
  const size_t
      offset_begin = static_cast<size_t>(PtrToValue(virtual_memory_addr) - PtrToValue(virtual_memory_addr_base_));
  index_begin = offset_begin / page_size_;
  index_end = (offset_begin + virtual_memory_size) / page_size_;

  // |****|****|****|****|
  //           |****|
  //         begin end
  // end恰好处于边界点时，实际上用的是index - 1对应的物理内存
  if ((index_end >= 1U) && ((offset_begin + virtual_memory_size) % page_size_) == 0U) {
    index_end -= 1U;
  }

  // |****|****|****|****|
  //              |******|
  if ((index_end >= physical_memorys_.size()) && (physical_memorys_.size() > 0U)) {
    if ((offset_begin + virtual_memory_size) > (page_size_ * physical_memorys_.size())) {
      GELOGE(FAILED, "virtual_memory_addr:%p virtual_memory_size:%zu is invalid.",
             virtual_memory_addr, virtual_memory_size);
      return FAILED;
    }
    index_end = physical_memorys_.size() - 1U;
  }
  GE_ASSERT_TRUE(index_end < physical_memorys_.size());
  return SUCCESS;
}

Status ExpandableActiveMemoryAllocatorImp::MallocPhysicalMemory(const std::string &purpose,
                                                                const uint8_t *const virtual_memory_addr,
                                                                const size_t virtual_memory_size) {
  if (!IsValidVirtualAddr(virtual_memory_addr)) {
    return SUCCESS;
  }
  size_t index_begin = 0U;
  size_t index_end = 0U;
  GE_ASSERT_SUCCESS(GetIndex(virtual_memory_addr, virtual_memory_size, index_begin, index_end));

  auto release_func = [index_begin, this] (const size_t index) {
    for (size_t i = index_begin; i < index; ++i) {
      if (physical_memorys_[i].ref_count > 0U) {
        physical_memorys_[i].ref_count--;
        if (physical_memorys_[i].ref_count == 0U) {
          ReleasePhysicalMemoryByIndex(i);
        }
      }
    }
  };
  for (size_t index = index_begin; index <= index_end; ++index) {
    if (physical_memorys_[index].handle == nullptr) {
      rtDrvMemHandle_t *handle = nullptr;
      if (rtMallocPhysical(&handle, page_size_, &prop_, 0U) != RT_ERROR_NONE) {
        release_func(index);
        REPORT_INNER_ERROR("E19999", "call rtMallocPhysical failed, size:%zu", page_size_);
        GELOGE(FAILED, "call rtMallocPhysical failed, size:%zu", page_size_);
        return FAILED;
      }
      void *map_addr = reinterpret_cast<void *>(virtual_memory_addr_base_ + index * page_size_);
      if (rtMapMem(map_addr, page_size_, 0U, handle, 0U) != RT_ERROR_NONE) {
        (void) rtFreePhysical(handle);
        release_func(index);
        REPORT_INNER_ERROR("E19999", "call rtMapMem failed, map_addr:%p", map_addr);
        GELOGE(FAILED, "call rtMapMem failed, map_addr:%p", map_addr);
        return FAILED;
      }
      physical_memorys_[index].handle = handle;
      physical_memorys_[index].ref_count = 1UL;
      physical_memory_size_ += page_size_;
      GELOGD("MapMem addr:%p size:%zu success, total physical_memory_size:%zu.",
             map_addr, page_size_, physical_memory_size_);
      GE_PRINT_DYNAMIC_MEMORY(rtMalloc, ToMallocMemInfo(purpose, map_addr, device_id_, GE_MODULE_NAME_U16).c_str(),
                              page_size_);
    } else {
      physical_memorys_[index].ref_count++;
    }
    GELOGD("index:%zu ref_count:%zu, total physical_memory_size:%zu.",
           index, physical_memorys_[index].ref_count, physical_memory_size_);
  }
  GELOGI("virtual_memory_addr:%p virtual_memory_size:%zu success, total physical_memory_size:%zu.",
         virtual_memory_addr, virtual_memory_size, physical_memory_size_);
  return SUCCESS;
}

Status ExpandableActiveMemoryAllocatorImp::FreePhysicalMemory(const uint8_t *const virtual_memory_addr,
                                                              const size_t virtual_memory_size,
                                                              const bool reduce_ref,
                                                              const bool release) {
  if (!IsValidVirtualAddr(virtual_memory_addr)) {
    return SUCCESS;
  }
  size_t index_begin = 0U;
  size_t index_end = 0U;
  GE_ASSERT_SUCCESS(GetIndex(virtual_memory_addr, virtual_memory_size, index_begin, index_end));
  for (size_t index = index_begin; index <= index_end; ++index) {
    if (physical_memorys_[index].handle == nullptr) {
      continue;
    }
    if (reduce_ref && (physical_memorys_[index].ref_count > 0U)) {
      physical_memorys_[index].ref_count--;
      GELOGD("Reduce reference count index:%zu ref_count:%zu, total physical_memory_size:%zu.",
             index, physical_memorys_[index].ref_count, physical_memory_size_);
    }

    if (release && (physical_memorys_[index].ref_count == 0U)) {
      ReleasePhysicalMemoryByIndex(index);
    }
  }
  if (release || reduce_ref) {
    GELOGI("virtual_memory_addr:%p virtual_memory_size:%zu success, total physical_memory_size:%zu.",
           virtual_memory_addr, virtual_memory_size, physical_memory_size_);
  }
  return SUCCESS;
}

void ExpandableActiveMemoryAllocatorImp::ReleasePhysicalMemoryByIndex(const size_t index) {
  void *map_addr = reinterpret_cast<void *>(virtual_memory_addr_base_ + index * page_size_);
  (void) rtUnmapMem(map_addr);
  (void) rtFreePhysical(physical_memorys_[index].handle);
  physical_memory_size_ -= page_size_;
  physical_memorys_[index].handle = nullptr;
  GELOGI("Unmap and free addr:%p size:%zu success, total physical_memory_size:%zu.", map_addr, page_size_,
         physical_memory_size_);
}
}  // namespace ge

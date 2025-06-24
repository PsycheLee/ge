/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef GE_GRAPH_BUILD_MEMORY_CHECKER_ATOMIC_CLEAN_CHECKER_H
#define GE_GRAPH_BUILD_MEMORY_CHECKER_ATOMIC_CLEAN_CHECKER_H
#include "inc/graph/node.h"
#include "graph/utils/graph_utils.h"
#include "ge/ge_api_types.h"
#include "graph/build/memory/block_mem_assigner.h"
#include "graph/build/memory/graph_mem_assigner.h"

namespace ge {
struct CleanAddrSizeType {
  OpMemoryType iow_type;
  int64_t index;
  int64_t size;
  int64_t offset;
  uint32_t type;

  std::string ToString() const {
    std::stringstream ss;
    ss << NodeTypeIndex::GetMemType(iow_type) << "[" << index << "], offset: " << offset
        << ", size: " << size  << ", type: " << type;
    return ss.str();
  }
};

class AtomicCleanChecker {
 public:
  explicit AtomicCleanChecker(const GraphMemoryAssigner *const assigner) : graph_memory_assigner_(assigner) {}
  // 内存分配完成后调用，用于检查需要进行集中清零的算子，其内存是不是在MemSet的workspace内存中
  Status Check(const ComputeGraphPtr &graph);
 private:
  Status GetMemSetAddrs(const Node *const node);
  Status GetCleanAddrs(const Node *const node, std::vector<CleanAddrSizeType> &clean_addrs) const;
  Status GetInputCleanAddrs(const Node *const node, std::vector<CleanAddrSizeType> &clean_addrs) const;
  Status GetOutputCleanAddrs(const Node *const node, std::vector<CleanAddrSizeType> &clean_addrs) const;
  bool FindInMemSetOffsets(const CleanAddrSizeType &addr_size_type) const;
  Status GetMemType(const Node *const node, const IOType &io_type, const uint32_t index, uint32_t &mem_type) const;
  void PrintMemSet() const;
 private:
  const GraphMemoryAssigner *const graph_memory_assigner_;
  std::map<const Node *const, std::map<int64_t, CleanAddrSizeType>> memset_to_offset_to_clean_addr_info_;
};
}  // namespace ge

#endif  // GE_GRAPH_BUILD_MEMORY_CHECKER_ATOMIC_CLEAN_CHECKER_H

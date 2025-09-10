/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_BUFFER_ALLOCATE_BUF_QUE_ALLOCATOR_H_
#define OPTIMIZE_BUFFER_ALLOCATE_BUF_QUE_ALLOCATOR_H_

#include <queue>
#include "buffer_pool.h"
#include "ascir.h"
#include "schedule_result.h"
#include "ascgen_log.h"

namespace optimize {
struct MemReuseAttr {
  int64_t group_id{-1};
  int64_t depends{std::numeric_limits<int64_t>::max()};
  bool can_be_reused{true};        // 输出空间是否可以被复用
  bool can_reuse_other_mem{true};  // 输出空间是否可以复用其他空间
};

using TensorReuseAttrMap = std::map<ge::AscTensorAttr *, MemReuseAttr>;

class BufQueAllocator {
 public:
  Status AllocBufQue(::ascir::FusedScheduledResult &fused_scheduled_result);

 private:
  Status AllocBufQueForSingleImplGraph(ge::AscGraph &impl_graph, bool is_reduce_mem_reuse = false) const;
  Status AllocateForIoNodes(::ascir::FusedScheduledResult &fused_scheduled_result);
  Status AllocateForIoNodes(const ge::AscGraph &impl_graph);
  Status SetOutputTensorAttr(const ge::AscGraph &impl_graph) const;
  static void SetGlobalMemInfo(const ge::AscTensor &tensor, int64_t tensor_id);
  static bool IsTensorUsedByOtherUnit(const ge::AscNodePtr &node, const ge::AscTensor *output);
  void AllocateWithinGroup(ge::AscGraph &graph, size_t &total_vecin_nums, size_t &total_vecout_nums,
                           bool is_reduce_mem_reuse = false) const;
  static void DoBufQueAllocate(const ge::AscGraph &graph, TensorReuseAttrMap &tensor_attr_to_sch_attr,
                               size_t &total_vecin_nums, size_t &total_vecout_nums);
  static Status ShortenVecinLifetime(ge::AscGraph &graph);
  static Status ShortenVecoutLifetime(ge::AscGraph &graph);
  static Status GetAndSetNodeTempBuffer(const ge::AscNodePtr &node);
  static Status TopoSortByLoadPriority(ge::AscGraph &graph);

  int64_t prev_tensor_id_ = 0;
  std::map<std::string, std::map<int64_t, int64_t>> node_type_to_index_to_tensor_id_;
  std::map<std::string, std::map<int64_t, ::ascir::NodeView>> node_type_to_index_to_node_;
  // workspace 根据name来表达是否同一块
  std::map<std::string, int64_t> workspace_name_to_tensor_id_;
};
}  // namespace optimize

#endif  // OPTIMIZE_BUFFER_ALLOCATE_BUF_QUE_ALLOCATOR_H_

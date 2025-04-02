/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_BUF_QUE_ALLOCATOR_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_BUF_QUE_ALLOCATOR_H_

#include "ascir.h"
#include "schedule_result.h"
#include "ascgen_log.h"

#include <queue>

namespace optimize {
struct MemReuseAttr {
  int64_t group_id{-1};
  int64_t depends{std::numeric_limits<int64_t>::max()};
  bool reusable{true};
};
class BufQueAllocator {
 public:
  Status AllocBufQue(::ascir::ScheduleResult &schedule_result);

 private:
  Status AllocateForIoNodes(::ascir::ScheduleResult &schedule_result);
  Status AllocateForIoNodes(const ge::AscGraph &impl_graph);
  Status SetOutputTensorAttr(const ge::AscGraph &impl_graph) const;
  static void SetGlobalMemInfo(const ge::AscTensor &tensor, int64_t tensor_id);
  void DoWork(std::queue<int64_t> vecin_free, std::set<int64_t> vecin_used, int64_t &cur_que_id,
              std::map<int64_t, int64_t> shared_id_to_que_id, ge::AscTensor *&output,
              std::map<ge::AscTensorAttr *, MemReuseAttr>::mapped_type &sch_attr);
  static bool IsTensorUsedByOtherUnit(const ge::AscNodePtr &node, const ge::AscTensor *output);
  void AllocateWithinGroup(ge::AscGraph &graph, size_t &total_vecin_nums) const;
  static size_t DoBufQueAllocate(const ge::AscGraph &graph,
                                 std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr);
  static Status ShortenLoadLifetime(ge::AscGraph &graph);
  static Status GetAndSetNodeTempBuffer(const ge::AscNodePtr &node);

  int64_t prev_tensor_id_ = 0;
  int64_t workspace_tensor_id_ = -1L;
  std::map<std::string, std::map<int64_t, int64_t>> node_type_to_index_to_tensor_id_;
  std::map<std::string, std::map<int64_t, ::ascir::NodeView>> node_type_to_index_to_node_;
};
}  // namespace optimize

#endif  // ASCGEN_DEV_SRC_OPTIMIZE_BUF_QUE_ALLOCATOR_H_

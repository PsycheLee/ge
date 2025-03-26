/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_BUF_QUE_ALLOCATOR_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_BUF_QUE_ALLOCATOR_H_

#include "ascir.h"
#include "schedule_result.h"
#include "ascgen_log.h"

namespace optimize {
struct MemReuseAttr {
  int64_t group_id{-1};
  int64_t depends{std::numeric_limits<int64_t>::max()};
};
class BufQueAllocator {
 public:
  Status AllocBufQue(::ascir::ScheduleResult &schedule_result);

 private:
  Status AllocateForIoNodes(::ascir::ScheduleResult &schedule_result);
  Status AllocateForIoNodes(::ascir::ImplGraph &impl_graph);
  Status DoAllocate(ascir::ImplGraph &impl_graph) const;
  static void SetGlobalMemInfo(ge::AscTensor &tensor, int64_t tensor_id);
  static bool IsTensorUsedByOtherUnit(const ge::AscNodePtr &node, const ge::AscTensor *output);
  void NodeNumber(ge::AscGraph &graph);
  void AssignReuseId(ge::AscGraph &graph, std::map<ge::AscTensorAttr *, MemReuseAttr> &tensor_attr_to_sch_attr);

  int64_t prev_tensor_id_ = 0;
  int64_t workspace_tensor_id_ = -1L;
  std::map<std::string, std::map<int64_t, int64_t>> node_type_to_index_to_tensor_id_;
  std::map<std::string, std::map<int64_t, ::ascir::NodeView>> node_type_to_index_to_node_;
};
}  // namespace optimize

#endif  // ASCGEN_DEV_SRC_OPTIMIZE_BUF_QUE_ALLOCATOR_H_

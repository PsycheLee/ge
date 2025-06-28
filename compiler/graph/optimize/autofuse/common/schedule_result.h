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

#ifndef ASCGEN_DEV_BASE_COMMON_SCHEDULE_RESULT_H_
#define ASCGEN_DEV_BASE_COMMON_SCHEDULE_RESULT_H_

#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"

namespace ascir {
struct ScheduleGroup {
  std::vector<ge::AscGraph> impl_graphs;
};

struct ScheduleResult {
  ge::AscendString fused_graph_name;
  std::vector<ge::AscNodePtr> input_nodes;
  std::vector<ge::AscNodePtr> output_nodes;
  std::vector<ge::AscNodePtr> workspace_nodes;
  std::vector<ScheduleGroup> schedule_groups;
  // dst -> src, <dst_groupid, <src_groupid, <dst_var_name, src_var>>>
  std::map<size_t, std::map<size_t, std::map<std::string, ge::Expression>>> var_relations;
  std::vector<ge::Expression> origin_vars;
  ge::AscendString score_func;
};

struct ScheduledResult {
  std::vector<ScheduleGroup> schedule_groups;
  // dst -> src, <dst_groupid, <src_groupid, <dst_var_name, src_var>>>;
  std::map<size_t, std::map<size_t, std::map<std::string, ge::Expression>>> var_relations;
  ge::AscendString score_func;
  bool is_reduce_mem_reuse{false};
};

struct FusedScheduledResult {
  ge::AscendString fused_graph_name;
  std::vector<ge::AscNodePtr> input_nodes;
  std::vector<ge::AscNodePtr> output_nodes;
  std::vector<ge::AscNodePtr> workspace_nodes;
  std::vector<ge::Expression> origin_vars;
  std::vector<std::vector<ScheduledResult>> node_idx_to_scheduled_results;
};
}  // namespace ascir

#endif  // ASCGEN_DEV_BASE_COMMON_SCHEDULE_RESULT_H_

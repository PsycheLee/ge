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

#include "schedule_utils.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "graph/compute_graph.h"

namespace optimize {
Status ScheduleUtils::TopologicalSorting(ge::AscGraph &graph) {
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_GRAPH_SUCCESS(compute_graph->TopologicalSorting(ge::TopoSortingMode::kRDFS),
                          "TopologicalSorting failed, graph:[%s].", compute_graph->GetName().c_str());

  return ge::SUCCESS;
}

}  // namespace optimize
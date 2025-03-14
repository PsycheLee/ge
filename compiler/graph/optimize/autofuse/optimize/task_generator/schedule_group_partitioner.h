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

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_GROUP_PARTITIONER_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_GROUP_PARTITIONER_H_

#include "ascir.h"
#include "ascgen_log.h"

namespace optimize {
class ScheduleGroupGraphPartitioner {
 public:
  static Status PartitionByConnectivity(const ::ascir::ImplGraph &optimize_graph,
                                         std::vector<::ascir::ImplGraph> &sub_optimize_graphs);
 private:
  static Status AddConnectedNodes(const ge::AscNodePtr &root_node,
                                   ::ascir::ImplGraph &sub_graph,
                                   std::set<ge::NodePtr> &all_visited);

  static Status DoCopyAscNodeTensorAttr(const ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node);

  static Status CopyHintGraphAttr(const ascir::HintGraph &src_graph, ascir::HintGraph &dst_graph);
  static bool CompareByNodeId(const ge::AscNodePtr &lhs, const ge::AscNodePtr &rhs);
};
}  // optimize

#endif  // ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_GROUP_PARTITIONER_H_

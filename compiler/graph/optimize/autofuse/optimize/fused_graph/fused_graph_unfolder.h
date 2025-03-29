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

#ifndef __OPTIMIZE_FUSED_GRAPH_FUSED_GRAPH_UNFOLDER_H__
#define __OPTIMIZE_FUSED_GRAPH_FUSED_GRAPH_UNFOLDER_H__

#include "ascend_ir.h"
#include "ascgen_log.h"
#include "node.h"
namespace optimize {
const char *const kAscGraphNodeType = "AscGraph";
using AscGraphPtr = ge::AscGraph;

class FusedGraphUnfolder {
 public:
  static Status UnfoldFusedGraph(const ge::ComputeGraphPtr &fused_graph,
                                 std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                 ge::AscGraph &unfolded_asc_graph);

 private:
  static Status CheckAndSelectLoop(const std::map<ge::Node *, ge::AscGraph> &asc_backend_to_asc_graph,
                                   std::vector<ge::AxisPtr> &new_loop_axes);
  static Status UnfoldAscbcNode(ge::Node *const &ascbc_node, const ge::AscGraph &asc_graph,
                                const ge::ComputeGraphPtr &target_graph);

  static Status TransferInControlEdges(const std::set<ge::NodePtr> &src_nodes, ge::Node *const &asc_backend);
  static Status MergeInputNodes(const ge::ComputeGraphPtr &graph, ge::Node *const &asc_backend);
  static Status MergeOutputNodes(const ge::ComputeGraphPtr &graph, ge::Node *const &asc_backend);
  static Status RemoveSameIndexData(const ge::ComputeGraphPtr &graph);
  static Status IsSameLoadNode(const ge::NodePtr &old_load, const ge::NodePtr &cur_load, bool &is_same);
  static Status RemoveRedundantLoads(const ge::ComputeGraphPtr &graph);
  static Status RemoveUnusedNode(const ge::ComputeGraphPtr &graph, const ge::NodePtr &node, const bool force = false);
};
}  // namespace optimize

#endif  // __OPTIMIZE_FUSED_GRAPH_FUSED_GRAPH_UNFOLDER_H__

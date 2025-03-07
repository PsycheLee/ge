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

#include "schedule_group_partitioner.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "ascend_ir.h"
#include "ascgen_log.h"
#include "ascir_ops.h"

using namespace ge;

namespace optimize {
int32_t ScheduleGroupGraphPartitioner::PartitionByConnectivity(const ::ascir::ImplGraph &optimize_graph,
                                                               std::vector<::ascir::ImplGraph> &sub_optimize_graphs) {
  std::map<std::string, ::ascir::NodeView> root_nodes;
  size_t num_nodes = 0;
  for (const auto &node : optimize_graph.GetAllNodes()) {
    if (node->GetInNodesSize() == 0U) {
      root_nodes.emplace(node->GetName(), node);
      LOG_PRINT("Input node: %s[%s]", node->GetName().c_str(), node->GetType().c_str());
    }
    ++num_nodes;
  }
  int32_t index = 0;
  std::set<ge::NodePtr> visited;
  for (const auto &name_and_node : root_nodes) {
    const auto &root_node = name_and_node.second;
    if (visited.find(root_node) == visited.cend()) {
      ::ascir::ImplGraph sub_graph((optimize_graph.GetName() + "_" + std::to_string(index)).c_str());
      CopyHintGraphAttr(optimize_graph, sub_graph);
      ASCCOMMON_CHK_STATUS_RET(AddConnectedNodes(root_node, sub_graph, visited),
                               "Failed to add connected nodes, root_node = %s", root_node->GetNamePtr());
      auto compute_graph = ge::AscGraphUtils::GetComputeGraph(sub_graph);
      ASCCOMMON_ASSERT_NOTNULL(compute_graph);
      compute_graph->TopologicalSorting();
      sub_optimize_graphs.emplace_back(sub_graph);
      ++index;
    }
  }
  if (visited.size() != num_nodes) {
    for (const auto &node : optimize_graph.GetAllNodes()) {
      if (visited.find(node) == visited.cend()) {
        ERROR_PRINT("node: %s[%s] not visited", node->GetName().c_str(), node->GetType().c_str());
      }
    }
    ERROR_PRINT("number of visited nodes = %zu, num_nodes = %zu", visited.size(), num_nodes);
    return ASCCOMMON_ERR;
  }

  LOG_PRINT("Partition success, subgraph number = %zu", sub_optimize_graphs.size());
  return ASCCOMMON_SUC;
}

int32_t ScheduleGroupGraphPartitioner::AddConnectedNodes(const ge::AscNodePtr &root_node,
                                                         ::ascir::ImplGraph &sub_graph,
                                                         std::set<ge::NodePtr> &all_visited) {
  LOG_PRINT("AddConnectedNodes in, root_node = %s[%s]", root_node->GetName().c_str(), root_node->GetType().c_str());
  std::unordered_map<std::string, ge::NodePtr> all_new_nodes;
  std::list<ge::NodePtr> next_nodes{root_node};
  std::set<ge::NodePtr> visited{root_node};
  std::vector<ge::AscNodePtr> asc_nodes;
  while (!next_nodes.empty()) {
    auto node = next_nodes.front();
    next_nodes.pop_front();
    auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(node);
    ASCCOMMON_CHECK_NOTNULL(asc_node);
    asc_nodes.emplace_back(std::move(asc_node));
    for (auto &in_node : node->GetInNodes()) {
      if (visited.find(in_node) == visited.cend()) {
        next_nodes.emplace_back(in_node);
        visited.emplace(in_node);
      }
    }
    for (auto &out_node : node->GetOutDataNodes()) {
      if (visited.find(out_node) == visited.cend()) {
        next_nodes.emplace_back(out_node);
        visited.emplace(out_node);
      }
    }
  }

  std::sort(asc_nodes.begin(), asc_nodes.end(), CompareByNodeId);
  for (const auto &asc_node : asc_nodes) {
    const auto &op_desc = ge::GraphUtils::CopyOpDesc(asc_node->GetOpDesc(), nullptr);
    ASCCOMMON_CHECK_NOTNULL(op_desc);
    op_desc->SetName(asc_node->GetName());
    ge::Operator op = ge::OpDescUtils::CreateOperatorFromOpDesc(op_desc);
    auto dst_new_node = sub_graph.AddNode(op);
    all_new_nodes[dst_new_node->GetName()] = dst_new_node;
    ASCCOMMON_CHK_STATUS_RET(DoCopyAscNodeTensorAttr(asc_node, dst_new_node),
                             "DoCopyAscNodeTensorAttr failed, node = %s[%s]",
                             asc_node->GetNamePtr(), asc_node->GetTypePtr());
  }

  for (const auto &src_node : visited) {
    ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RelinkGraphEdges(src_node, "", all_new_nodes),
                             "RelinkGraphEdges failed");
  }
  all_visited.insert(visited.cbegin(), visited.cend());
  return ASCCOMMON_SUC;
}

int32_t ScheduleGroupGraphPartitioner::DoCopyAscNodeTensorAttr(const AscNodePtr &src_node, AscNodePtr &dst_node) {
  auto op_desc = dst_node->GetOpDesc();
  auto dst_asc_node_attr = op_desc->GetOrCreateAttrsGroup<AscNodeAttr>();
  auto src_asc_node_attr = src_node->GetOpDesc()->GetOrCreateAttrsGroup<AscNodeAttr>();
  if (src_asc_node_attr != nullptr && dst_asc_node_attr != nullptr) {
    *dst_asc_node_attr = *src_asc_node_attr;
  }
  for (size_t i = 0U; i < src_node->outputs().size(); i++) {
    ASCCOMMON_CHECK_NOTNULL(op_desc->MutableOutputDesc(i));
    auto tensor_attr_group = op_desc->MutableOutputDesc(i)->GetOrCreateAttrsGroup<ge::AscTensorAttr>();
    ASCCOMMON_CHECK_NOTNULL(tensor_attr_group);
    const auto &output_attr = src_node->outputs[i].attr;
    tensor_attr_group->dtype = output_attr.dtype;
    tensor_attr_group->axis = output_attr.axis;
    tensor_attr_group->repeats = output_attr.repeats;
    tensor_attr_group->strides = output_attr.strides;
  }
  return ASCCOMMON_SUC;
}

int32_t ScheduleGroupGraphPartitioner::CopyHintGraphAttr(const ::ascir::HintGraph &src_graph,
                                                         ::ascir::HintGraph &dst_graph) {
  const auto &dst_compute_graph = ge::AscGraphUtils::GetComputeGraph(dst_graph);
  const auto &src_compute_graph = ge::AscGraphUtils::GetComputeGraph(src_graph);
  ASCCOMMON_CHECK_NOTNULL(src_compute_graph, "src_compute_graph is null");
  ASCCOMMON_CHECK_NOTNULL(dst_compute_graph, "dst_compute_graph is null");
  const auto dst_graph_attr = dst_compute_graph->GetOrCreateAttrsGroup<AscGraphAttr>();
  const auto src_graph_attr = src_compute_graph->GetOrCreateAttrsGroup<AscGraphAttr>();
  ASCCOMMON_CHECK_NOTNULL(dst_graph_attr, "dst_graph_attr is null");
  ASCCOMMON_CHECK_NOTNULL(src_graph_attr, "src_graph_attr is null");
  for (const auto &src_axis : src_graph_attr->axis) {
    std::shared_ptr<Axis> axis(new(std::nothrow) Axis);
    ASCCOMMON_CHECK_NOTNULL(axis, "create axis failed");
    axis->id = src_axis->id;
    axis->name = src_axis->name;
    axis->type = src_axis->type;
    axis->size = src_axis->size;
    dst_graph_attr->axis.push_back(std::move(axis));
  }
  for (const auto &src_size_var : src_graph_attr->size_vars) {
    auto size_var = ComGraphMakeShared<SizeVar>(src_size_var->expr);
    ASCCOMMON_CHECK_NOTNULL(size_var, "create size_var failed");
    dst_graph_attr->size_vars.push_back(std::move(size_var));
  }
  return ASCCOMMON_SUC;
}
bool ScheduleGroupGraphPartitioner::CompareByNodeId(const AscNodePtr &lhs, const AscNodePtr &rhs) {
  return lhs->GetOpDesc()->GetId() < rhs->GetOpDesc()->GetId();
}
}  // namespace optimize
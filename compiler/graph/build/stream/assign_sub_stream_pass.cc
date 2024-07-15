/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "assign_sub_stream_pass.h"
#include "graph/ge_context.h"
#include "graph/debug/ge_attr_define.h"
#include "external/ge/ge_api_types.h"
#include "framework/common/ge_types.h"
#include "stream_utils.h"

#include <algorithm>
#include <set>
#include <queue>

namespace ge {
namespace {
using node_2_inputs = std::pair<NodePtr, std::vector<NodePtr>>;
using Branches = AssignSubStreamPass::Branches;

void SortNodes(std::vector<NodePtr> &nodes) {
  auto compare_func = [](const NodePtr &l_node, const NodePtr &r_node) {
    // node and opdesc must not be null
    return l_node->GetOpDesc()->GetId() > r_node->GetOpDesc()->GetId();
  };
  std::sort(nodes.begin(), nodes.end(), compare_func);
}

std::vector<NodePtr> GetGraphOutputNodes(const ComputeGraphPtr &graph) {
  std::vector<NodePtr> nodes;
  for (const auto &node : graph->GetDirectNode()) {
    if ((node == nullptr) || (node->GetOpDesc() == nullptr)) {
      GELOGE(FAILED, "node must be not null");
      return {};
    }
    if (node->GetOutNodes().empty()) {
      GELOGD("Get graph %s 's out node %s", graph->GetName().c_str(), node->GetName().c_str());
      nodes.push_back(node);
    }
  }
  SortNodes(nodes);
  return nodes;
}

std::vector<NodePtr> GetNodeInputNodes(const NodePtr &node) {
  auto input_nodes = node->GetInDataNodes();
  if (input_nodes.empty()) {
    return {};
  }
  std::set<NodePtr> uniq_input_nodes(input_nodes.begin(), input_nodes.end());
  std::vector<NodePtr> input_nodes_updated(uniq_input_nodes.begin(), uniq_input_nodes.end());
  SortNodes(input_nodes_updated);
  return input_nodes_updated;
}

void CollectBranch(std::queue<node_2_inputs> &branches_to_be_handled, std::set<NodePtr> &visited_nodes,
                   Branches &branches) {
  const auto &branch_to_be_handled = branches_to_be_handled.front();
  const NodePtr &src_point = branch_to_be_handled.first;
  if (src_point != nullptr) {
    GELOGD("Get branch fork src node %s", src_point->GetName().c_str());
  }

  for (auto current_node : branch_to_be_handled.second) {
    std::vector<NodePtr> branch;
    for (;;) {
      if (!visited_nodes.insert(current_node).second) {
        break;  // end point
      }
      branch.push_back(current_node);
      auto input_nodes = GetNodeInputNodes(current_node);
      if (input_nodes.empty()) {
        break;  // end point
      }
      // choose bigger id `input node` add to this branch;
      // means there are more nodes before chosen node,
      // also means branch could be more long
      auto pre_node = input_nodes.front();
      input_nodes.erase(input_nodes.begin());
      if (!input_nodes.empty()) {
        branches_to_be_handled.emplace(current_node, input_nodes);
      }
      current_node = pre_node;
    }
    if (branch.empty()) {
      continue;
    }
    std::reverse(branch.begin(), branch.end());
    branches.push_back(branch);
  }
  branches_to_be_handled.pop();
}

void ShowBranchesInfo(Branches &branches) {
  GELOGD("Total branches size:[%zu].", branches.size());
  size_t branch_index(0U);
  for (const auto &branch : branches) {
    std::stringstream ss1;
    std::stringstream ss2;
    ss1 << "index set: [";
    ss2 << " names set: [";
    for (size_t i = 0U; i < branch.size(); ++i) {
      const auto &node = branch[i];  // must be not null
      if (i != branch.size() - 1U) {
        ss1 << node->GetOpDesc()->GetId() << "->";
        ss2 << node->GetName() << "->";
      } else {
        ss1 << node->GetOpDesc()->GetId();
        ss2 << node->GetName();
      }
    }
    ss1 << "]";
    ss2 << "]";
    GELOGD("    |- branch %zu {size:%zu nodes %s %s}.", branch_index++, branch.size(), ss1.str().c_str(),
           ss2.str().c_str());
  }
}
}  // namespace

Status AssignSubStreamPass::Run(ComputeGraphPtr graph, const vector<SubgraphPtr> &subgraphs,
                                LogicalStreamPass::Context &context) {
  (void)subgraphs;
  (void)context;
  GE_CHECK_NOTNULL(graph);
  if (!StreamUtils::IsFftsPlusGraph(graph)) {
    return SUCCESS;
  }
  GE_CHK_STATUS(GetExecuteModeInnerThread(graph), "graph %s get execute mode failed.", graph->GetName().c_str());
  return SetExecuteInfo(graph);
}

Status AssignSubStreamPass::SetExecuteInfo(const ComputeGraphPtr &graph) {
  switch (execute_mode_) {
    case AssignSubStreamPass::ExecuteMode::kParallel:
      return SUCCESS;
    case AssignSubStreamPass::ExecuteMode::kStrictSerial:
      return SetExecuteInfoByGraph(graph);
    case AssignSubStreamPass::ExecuteMode::kPartialSerial: {
      Branches sub_stream_branches;
      GE_CHK_STATUS(GraphPartitonToBranches(graph, sub_stream_branches),
                    "graph %s split to sub stream branches failed.", graph->GetName().c_str());
      return SetExecuteInfoByBranches(graph, sub_stream_branches);
    }
    case AssignSubStreamPass::ExecuteMode::kInvalidMode:
    default:
      GELOGE(FAILED, "graph %s has invalid execute mode.", graph->GetName().c_str());
      return FAILED;
  }
}

Status AssignSubStreamPass::GetExecuteModeInnerThread(const ComputeGraphPtr &graph) {
  (void)graph;
  std::string memory_optimization_policy;
  ge::GetContext().GetOption(MEMORY_OPTIMIZATION_POLICY, memory_optimization_policy);
  if (kValidValues.count(memory_optimization_policy) == 0U) {
    GELOGE(FAILED, "memory_optimization_policy %s is invalid", memory_optimization_policy.c_str());
    return FAILED;
  }
  if (memory_optimization_policy == kMemoryPriority) {
    execute_mode_ = ExecuteMode::kStrictSerial;
    return SUCCESS;
  }
  execute_mode_ = ExecuteMode::kParallel;
  return SUCCESS;
}

Status AssignSubStreamPass::GraphPartitonToBranches(const ComputeGraphPtr &graph, Branches &branches) {
  std::vector<NodePtr> graph_output_nodes = GetGraphOutputNodes(graph);
  GE_CHECK_SIZE(graph_output_nodes.size());
  std::queue<node_2_inputs> branches_to_be_handled;
  branches_to_be_handled.push({nullptr, graph_output_nodes});
  std::set<NodePtr> visited_nodes;
  while (!branches_to_be_handled.empty()) {
    CollectBranch(branches_to_be_handled, visited_nodes, branches);
  }
  if (IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)) {
    ShowBranchesInfo(branches);
  }
  return SUCCESS;
}

Status AssignSubStreamPass::SetExecuteInfoByBranches(const ComputeGraphPtr &graph, Branches &branches) {
  GELOGI("graph %s start set execute info by branches.", graph->GetName().c_str());
  if (branches.empty()) {
    GELOGE(FAILED, "graph %s has no valid branch.", graph->GetName().c_str());
    return FAILED;
  }
  for (const auto &branch : branches) {
    for (const auto &node : branch) {
      const auto &op_desc = node->GetOpDesc();
      GE_CHK_STATUS(CheckAndSetSubStreamId(op_desc, sub_stream_id_), "op %s set sub stream id failed.",
                    op_desc->GetName().c_str());
    }
    sub_stream_id_++;
  }
  return SUCCESS;
}

Status AssignSubStreamPass::SetExecuteInfoByGraph(const ComputeGraphPtr &graph) const {
  GELOGI("graph %s start set all node to same execute info.", graph->GetName().c_str());
  for (const auto &node : graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    GE_CHK_STATUS(CheckAndSetSubStreamId(op_desc, sub_stream_id_), "op %s set sub stream id failed.",
                  op_desc->GetName().c_str());
  }
  return SUCCESS;
}

Status AssignSubStreamPass::CheckAndSetSubStreamId(const OpDescPtr &op_desc, int64_t sub_stream_id) {
  int64_t old_sub_stream_id;
  if (ge::AttrUtils::GetInt(op_desc, ATTR_NAME_SUB_STREAM_ID, old_sub_stream_id)) {
    GELOGE(FAILED, "op %s already has been set sub stream id to %ld", op_desc->GetName().c_str(), old_sub_stream_id);
    return FAILED;
  }
  GELOGD("op %s start set sub stream id %ld", op_desc->GetName().c_str(), sub_stream_id);
  return ge::AttrUtils::SetInt(op_desc, ATTR_NAME_SUB_STREAM_ID, sub_stream_id) ? SUCCESS : FAILED;
}
}  // namespace ge

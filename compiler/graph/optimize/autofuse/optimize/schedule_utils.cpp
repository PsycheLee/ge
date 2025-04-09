/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "schedule_utils.h"
#include <unordered_map>
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "graph/compute_graph.h"
#include "util/mem_utils.h"

#include <stack>

#include "graph/ascend_ir/utils/asc_graph_utils.h"

namespace optimize {
Status ScheduleUtils::TopologicalSorting(ge::AscGraph &graph) {
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_GRAPH_SUCCESS(compute_graph->TopologicalSorting(ge::TopoSortingMode::kRDFS),
                          "TopologicalSorting failed, graph:[%s].", compute_graph->GetName().c_str());

  return ge::SUCCESS;
}

Status ScheduleUtils::RemoveUnusedAxes(ge::AscGraph &graph) {
  GELOGD("RemoveUnusedAxes start, graph = %s", graph.GetName().c_str());
  const auto graph_attr = ge::AscGraphUtils::GetComputeGraph(graph)->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  auto src_axes = graph_attr->axis; // copy
  std::map<ge::AxisId, ge::AxisId> prev_id_to_new_id;
  for (const auto &node : graph.GetAllNodes()) {
    for (auto &axis_id : node->attr.sched.axis) {
      if (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend()) {
        prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
      }
      axis_id = prev_id_to_new_id[axis_id];
    }
    for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
      for (auto &axis_id : node->outputs[i].attr.axis) {
        if (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend()) {
          prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
        }
        axis_id = prev_id_to_new_id[axis_id];
      }
    }
  }
  std::vector<ge::AxisPtr> new_axes(prev_id_to_new_id.size());
  for (const auto &prev_id_and_new_id : prev_id_to_new_id) {
    const auto &src_axis = src_axes[prev_id_and_new_id.first];
    std::shared_ptr<ge::Axis> axis = ge::MakeShared<ge::Axis>();
    GE_CHECK_NOTNULL(axis, "create axis failed");
    axis->id = prev_id_and_new_id.second;
    axis->name = src_axis->name;
    axis->type = src_axis->type;
    axis->size = src_axis->size;
    new_axes[prev_id_and_new_id.second] = std::move(axis);
  }

  GELOGD("before: axes = %s", AxesToString(graph_attr->axis).c_str());
  graph_attr->axis = std::move(new_axes);
  GELOGD("after: axes = %s", AxesToString(graph_attr->axis).c_str());

  GELOGD("RemoveUnusedAxes success, graph = %s", graph.GetName().c_str());
  return ge::SUCCESS;
}

static void ReplaceAxisId(const std::unordered_map<int64_t, int64_t> &old_id_to_new_id,
                          std::vector<int64_t> &axis_ids) {
  for (int64_t &axis_id : axis_ids) {
    auto it = old_id_to_new_id.find(axis_id);
    if (it != old_id_to_new_id.cend()) {
      axis_id = it->second;
    }
  }
}

void ScheduleUtils::NormalizeAxisIds(const ge::AscGraph &graph) {
  auto all_axis = graph.GetAllAxis();
  std::unordered_map<int64_t, int64_t> origin_id_to_new_id;
  for (int64_t i = 0; i < static_cast<int64_t>(all_axis.size()); ++i) {
    const auto &cur_axis = all_axis[static_cast<size_t>(i)];
    if (cur_axis->id != i) {
      origin_id_to_new_id[cur_axis->id] = i;
      cur_axis->id = i;
    }
  }
  if (origin_id_to_new_id.empty()) {
    return;
  }
  for (const auto &node : graph.GetAllNodes()) {
    if (IsBuffer(node)) {
      continue;
    }
    ReplaceAxisId(origin_id_to_new_id, node->attr.sched.axis);
    for (auto &output : node->outputs()) {
      ReplaceAxisId(origin_id_to_new_id, output->attr.axis);
    }
  }
}

std::string ScheduleUtils::AxesToString(const std::vector<ge::AxisPtr> &axes) {
  std::vector<std::string> axes_strs;
  axes_strs.reserve(axes.size());
  for (const auto &axis : axes) {
    axes_strs.emplace_back(axis == nullptr ? "nullptr" : axis->name);
  }
  return ge::ToString(axes_strs);
}

std::vector<ge::AscNodePtr> GetParentNodes(const ge::AscNodePtr &node) {
  std::vector<ge::AscNodePtr> parentNodes;
  const auto& inNodes = node->GetInNodes();
  for (const auto &parentNode : inNodes) {
    ge::AscNodePtr ascParentNode = std::dynamic_pointer_cast<ge::AscNode>(parentNode);
    if (ascParentNode != nullptr) {
      parentNodes.push_back(ascParentNode);
    }
  }
  return parentNodes;
}

std::vector<ge::AscNodePtr> GetChildNodes(const ge::AscNodePtr &node) {
  std::vector<ge::AscNodePtr> childNodes;
  const auto& outNodes = node->GetOutNodes();
  for (const auto &childNode : outNodes) {
    ge::AscNodePtr ascChildNode = std::dynamic_pointer_cast<ge::AscNode>(childNode);
    if (ascChildNode != nullptr) {
      childNodes.push_back(ascChildNode);
    }
  }
  return childNodes;
}

static bool DfsReduceNodeBetweenBA(const ge::AscNodePtr& current, const ge::AscNodePtr& target, bool hasReduce) {
  if (ScheduleUtils::IsReduce(current)) {
    hasReduce = true;
  }

  if (current == target) {
    return hasReduce;
  }

  const auto parents = GetParentNodes(current);
  for (const auto& parent : parents) {
    if (DfsReduceNodeBetweenBA(parent, target, hasReduce)) {
      return true;
    }
  }

  return false;
}

bool HasReduceNodeOnPath(const ge::AscNodePtr& b, const ge::AscNodePtr& a) {
  return DfsReduceNodeBetweenBA(b, a, false);
}

bool ScheduleUtils::IsNormStruct(const ascir::ImplGraph& implGraph) {
  for (const auto& node : implGraph.GetAllNodes()) {
    auto parents = GetParentNodes(node);
    if (parents.size() <= 1) {
      continue;
    }
    std::unordered_set<ge::AscNodePtr> allAncestors;
    std::vector<std::unordered_set<ge::AscNodePtr>> parentAncestors(parents.size());
    std::unordered_map<ge::AscNodePtr, int> ancestorDistances;
    for (size_t i = 0; i < parents.size(); ++i) {
      auto& ancestors = parentAncestors[i];
      std::stack<std::pair<ge::AscNodePtr, int>> stack;
      stack.push({parents[i], 1});

      while (!stack.empty()) {
        auto [current, distance] = stack.top();
        stack.pop();

        if (ancestors.count(current)) {
          continue;
        }
        ancestors.insert(current);

        if (!ancestorDistances.count(current) || distance < ancestorDistances[current]) {
          ancestorDistances[current] = distance;
        }

        const auto currentParents = GetParentNodes(current);
        for (const auto& currentParent : currentParents) {
          stack.push({currentParent, distance + 1});
        }
      }
      allAncestors.insert(ancestors.begin(), ancestors.end());
    }

    ge::AscNodePtr nearestCommonAncestor = nullptr;
    int32_t minDistance = std::numeric_limits<int>::max();
    for (const auto& potentialAncestor : allAncestors) {
      bool isCommon = true;
      for (const auto& ancestors : parentAncestors) {
        if (!ancestors.count(potentialAncestor)) {
          isCommon = false;
          break;
        }
      }

      if (isCommon) {
        int distance = ancestorDistances[potentialAncestor];
        if (distance < minDistance) {
          minDistance = distance;
          nearestCommonAncestor = potentialAncestor;
        }
      }
    }

    if (nearestCommonAncestor != nullptr) {
      if (IsCompute(nearestCommonAncestor) && !IsStore(nearestCommonAncestor)) {
        if (HasReduceNodeOnPath(node, nearestCommonAncestor)) {
          GELOGD("The node %s is norm struct.", node->GetName().c_str());
          return true;
        }
      }
    }
  }

  return false;
}

bool HasBroadcastDescendantNode(const ge::AscNodePtr& node) {
  const auto& outNodes = node->GetOutNodes();
  for (const auto& childNode : outNodes) {
    ge::AscNodePtr ascChildNode = std::dynamic_pointer_cast<ge::AscNode>(childNode);
    std::stack<ge::AscNodePtr> stack;
    stack.push(ascChildNode);
    while (!stack.empty()) {
      auto current = stack.top();
      stack.pop();
      if (ScheduleUtils::IsBroadcast(current)) {
        return true;
      }

      const auto currentChilds = GetChildNodes(current);
      for (const auto& currentChild : currentChilds) {
        stack.push(currentChild);
      }
    }
  }
  return false;
}

bool ScheduleUtils::IsReduceArFullLoad(const ascir::ImplGraph& implGraph) {
  for (const auto& node : implGraph.GetAllNodes()) {
    if (!ScheduleUtils::IsReduce(node)) {
      continue;
    }

    if (HasBroadcastDescendantNode(node)) {
      GELOGD("There is a broadcast node behind the reduced node %s.", node->GetName().c_str());
      return true;
    }

    auto parents = GetParentNodes(node);
    std::unordered_set<ge::AscNodePtr> allAncestors;
    std::vector<std::unordered_set<ge::AscNodePtr>> parentAncestors(parents.size());
    for (size_t i = 0; i < parents.size(); ++i) {
      auto& ancestors = parentAncestors[i];
      std::stack<std::pair<ge::AscNodePtr, int>> stack;
      stack.push({parents[i], 1});

      while (!stack.empty()) {
        auto [current, distance] = stack.top();
        stack.pop();

        if (ancestors.count(current)) {
          continue;
        }
        ancestors.insert(current);

        const auto currentParents = GetParentNodes(current);
        for (const auto& currentParent : currentParents) {
          stack.push({currentParent, distance + 1});
        }
      }
      allAncestors.insert(ancestors.begin(), ancestors.end());
    }

    for (const auto& potentialAncestor : allAncestors) {
      if (GetChildNodes(potentialAncestor).size() > 1) {
        GELOGD("The reduce node %s is multiref struct.", node->GetName().c_str());
        return true;
      }
    }
  }
  return false;
}
}  // namespace optimize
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

#include "schedule_case_generator.h"
#include <queue>
#include "graph/utils/graph_utils.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "ascir_utils.h"
#include "ascir_ops_utils.h"
#include "ascgen_log.h"
#include "ascir_ops.h"

namespace optimize {
namespace {
constexpr size_t kExpectedConcatNodeNum = 1UL;
}  // namespace

int32_t ConcatFusionCaseGenerator::Generate(ascir::HintGraph &graph,
                                            std::vector<ascir::ImplGraph> &graphs) {
  auto concat_nodes = FindConcatNodes(graph);
  if (concat_nodes.size() != kExpectedConcatNodeNum) {
    LOG_PRINT("Concat node num = %zu, not equal to 1, skip", concat_nodes.size());
    ASCCOMMON_CHK_STATUS_RET(SplitConcatAxis(graph), "Run SplitConcatAxis failed, graph = %s", graph.GetName().c_str());
    return ASCCOMMON_SUC;
  }

  auto concat_node = concat_nodes.front();
  bool is_first_dim = false;
  size_t concat_dim = 0;
  ASCCOMMON_CHK_STATUS_RET(ResolveConcatDim(concat_node, concat_dim, is_first_dim), "ResolveConcatDim failed");

  if (is_first_dim) {
    // gm concat
    ASCCOMMON_CHK_STATUS_RET(ConvertConcatToStores(graph, concat_node, concat_dim), "ConvertConcatToStores failed");
    graphs.emplace_back(graph);
    LOG_PRINT("Concat on first dim, 1 template was generated");
  } else {
    ascir::ImplGraph optimized_graph((graph.GetName() + "_remove_concat").c_str());
    optimized_graph.CopyFrom(graph);
    concat_node = FindConcatNodes(optimized_graph).front();
    ASCCOMMON_CHK_STATUS_RET(ConvertConcatToStores(optimized_graph, concat_node, concat_dim),
                             "ConvertConcatToStores failed");
    ASCCOMMON_CHK_STATUS_RET(SplitConcatAxis(graph), "Run SplitConcatAxis failed, graph = %s", graph.GetName().c_str());
    graphs.emplace_back(graph);
    graphs.emplace_back(optimized_graph);
    LOG_PRINT("Concat on non-first dim, 2 templates generated");
  }
  return ASCCOMMON_SUC;
}

std::vector<ge::AscNodePtr> ConcatFusionCaseGenerator::FindConcatNodes(const ascir::HintGraph &owner_graph) {
  std::vector<ge::AscNodePtr> concat_nodes;
  for (const auto &node : owner_graph.GetAllNodes()) {
    if (ge::ops::IsOps<ge::ascir_op::Concat>(node)) {
      concat_nodes.emplace_back(node);
    }
  }
  return concat_nodes;
}

int32_t ConcatFusionCaseGenerator::ResolveConcatDim(const ge::AscNodePtr &concat_node,
                                                    size_t &concat_dim,
                                                    bool &is_first_dim) {
  const auto &input_repeats = concat_node->inputs[0].attr.repeats;
  const auto &output_repeats = concat_node->outputs[0].attr.repeats;
  if (input_repeats.size() != output_repeats.size()) {
    ERROR_PRINT("input_repeats.size() = %zu, mismatches output_repeats.size() = %zu",
                input_repeats.size(),
                output_repeats.size());
    return ASCCOMMON_ERR;
  }
  size_t non_one_count = 0U;
  for (size_t i = 0U; i < input_repeats.size(); ++i) {
    if (input_repeats[i] != output_repeats[i]) {
      concat_dim = i;
      is_first_dim = (non_one_count == 0);
      break;
    }
    if (input_repeats[i] != ge::ops::One) {
      ++non_one_count;
    }
  }
  LOG_PRINT("node:%s input_shape = %s, output_shape = %s, is_first_dim_concat = %d",
            concat_node->GetName().c_str(), ge::ToString(input_repeats).c_str(),
            ge::ToString(output_repeats).c_str(), is_first_dim);
  return ASCCOMMON_SUC;
}

int32_t ConcatFusionCaseGenerator::ConvertConcatToStores(ascir::HintGraph &owner_graph,
                                                         const ge::AscNodePtr &concat_node,
                                                         size_t concat_dim) {
  ASCCOMMON_CHK_STATUS_RET(Prepare(concat_node, concat_dim), "Prepare failed");
  const auto &all_in_data_anchors = concat_node->GetAllInDataAnchors();
  // 逆序遍历，防止RemoveEdge改变下标
  for (size_t i = 0UL; i < all_in_data_anchors.size(); ++i) {
    const auto in_index = all_in_data_anchors.size() - i - 1UL;
    const auto &concat_in_anchor = all_in_data_anchors.at(in_index);
    ASCCOMMON_CHK_STATUS_RET(ReplaceNodes(owner_graph, concat_node, concat_in_anchor),
                             "ReplaceNodes failed");
  }
  UpdateAxes(owner_graph, new_store_nodes_, concat_dim);
  ASCCOMMON_CHK_STATUS_RET(RemoveUnusedNodes(concat_node), "RemoveUnusedNodes failed");
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(owner_graph);
  ASCCOMMON_ASSERT_NOTNULL(compute_graph);
  ASCCOMMON_CHK_STATUS_RET(compute_graph->TopologicalSorting(), "TopologicalSorting failed");
  ascir::utils::DumpGraph(owner_graph, "AfterConvertConcatToStore");
  return ASCCOMMON_SUC;
}

int32_t ConcatFusionCaseGenerator::Prepare(const ge::AscNodePtr &concat_node, size_t concat_dim) {
  const auto &concat_out_data_nodes = concat_node->GetOutDataNodes();
  ASCCOMMON_ASSERT_TRUE(concat_out_data_nodes.size() == 1UL,
                        "Concat node:%s links to %zu nodes",
                        concat_node->GetNamePtr(),
                        concat_out_data_nodes.size());
  ori_store_node_ = std::dynamic_pointer_cast<ge::AscNode>(concat_out_data_nodes.at(0U));
  ASCCOMMON_CHECK_NOTNULL(ori_store_node_, "ori_store_node is nullptr or not an AscNode");
  ASCCOMMON_ASSERT_TRUE(ori_store_node_->GetType() == ge::ascir_op::Store::Type,
                        "Concat node:%s links to %s:%s, not a Store node",
                        concat_node->GetNamePtr(),
                        ori_store_node_->GetNamePtr(),
                        ori_store_node_->GetTypePtr());
  const auto &store_out_data_nodes = ori_store_node_->GetOutDataNodes();
  ASCCOMMON_ASSERT_TRUE(store_out_data_nodes.size() == 1UL,
                        "Concat node:%s links to %zu nodes",
                        concat_node->GetNamePtr(),
                        store_out_data_nodes.size());
  ori_output_node_ = std::dynamic_pointer_cast<ge::AscNode>(store_out_data_nodes.at(0U));
  ASCCOMMON_CHECK_NOTNULL(ori_output_node_, "ori_output_node is nullptr or not an AscNode");
  ASCCOMMON_ASSERT_TRUE(ori_output_node_->GetType() == ge::ascir_op::Output::Type,
                        "Store node:%s links to %s:%s, not a Output node",
                        ori_store_node_->GetNamePtr(),
                        ori_output_node_->GetNamePtr(),
                        ori_output_node_->GetTypePtr());
  ge::Expression dim_offset = ge::ops::Zero;
  for (const auto &in_anchor : concat_node->GetAllInDataAnchors()) {
    const auto &offset_expr = ori_store_node_->outputs[0].attr.strides[concat_dim] * dim_offset;
    offsets_.emplace_back(offset_expr.Serialize().get());
    dim_offset = dim_offset + concat_node->inputs[static_cast<uint32_t>(in_anchor->GetIdx())].attr.repeats[concat_dim];
  }
  return ASCCOMMON_SUC;
}

int32_t ConcatFusionCaseGenerator::ReplaceNodes(::ascir::ImplGraph &owner_graph,
                                                const ge::AscNodePtr &concat_node,
                                                const ge::InDataAnchorPtr &concat_in_anchor) {
  const auto in_index = concat_in_anchor->GetIdx();
  const auto &peer_out_anchor = concat_in_anchor->GetPeerOutAnchor();
  ASCCOMMON_CHECK_NOTNULL(peer_out_anchor,
                          "peer_out_anchor is null, Concat node = %s, input index = %u",
                          concat_node->GetNamePtr(), in_index);
  ASCCOMMON_CHECK_NOTNULL(peer_out_anchor->GetOwnerNode(),
                          "peer node is nullptr, Concat node = %s, input index = %u",
                          concat_node->GetNamePtr(), in_index);
  ge::ascir_op::Store store_op((ori_store_node_->GetName() + "_" + std::to_string(in_index)).c_str());
  auto store_attr = ori_store_node_->GetOpDesc()->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
  ASCCOMMON_CHECK_NOTNULL(store_attr, "Node attr is null, node = %s", ori_store_node_->GetNamePtr());
  store_op.attr = *store_attr;
  const auto &output_tensor_attr = ori_store_node_->outputs[0];
  store_op.y.dtype = static_cast<ge::DataType>(output_tensor_attr.attr.dtype);
  *store_op.y.axis = output_tensor_attr.attr.axis;
  *store_op.y.strides = output_tensor_attr.attr.strides;
  *store_op.y.repeats = concat_node->inputs[in_index].attr.repeats;
  auto store_node = owner_graph.AddNode(store_op);
  ASCCOMMON_CHECK_NOTNULL(store_node, "Failed to create Store node");
  // no member, safe to cast
  auto &ir_attr = reinterpret_cast<ge::ascir_op::Store::AscStoreIrAttrDef&>(*store_node->attr.ir_attr);
  ASCCOMMON_CHK_STATUS_RET(ir_attr.SetOffset(offsets_[in_index]), "Failed to set offset");
  LOG_PRINT("Store node: %s added, peer_node = %s:%d, offset = %s",
            store_node->GetName().c_str(), peer_out_anchor->GetOwnerNode()->GetName().c_str(),
            peer_out_anchor->GetIdx(), offsets_[in_index].c_str());
  ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(peer_out_anchor, concat_in_anchor), "Failed to RemoveEdge");
  ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::AddEdge(peer_out_anchor, store_node->GetInDataAnchor(0)),
                           "Failed to RemoveEdge");
  auto output_op_name = ori_output_node_->GetName();
  if (in_index > 0) {
    output_op_name += ("_" + std::to_string(in_index));
  }
  ge::ascir_op::Output output_op(output_op_name.c_str());
  output_op.x = store_op.y;
  new_store_nodes_.emplace_back(store_node);
  int64_t index = -1;
  (void) ori_output_node_->attr.ir_attr->GetAttrValue("index", index);
  output_op.ir_attr.SetIndex(index);
  LOG_PRINT("Output node: %s added", output_op_name.c_str());
  return ASCCOMMON_SUC;
}

void ConcatFusionCaseGenerator::UpdateAxes(ascir::HintGraph &owner_graph,
                                           std::vector<ge::AscNodePtr> &store_nodes,
                                           size_t concat_dim) {
  ascir::AxisId concat_axis_id = store_nodes.front()->attr.sched.axis[concat_dim];
  ascir::Axis concat_axis = *(owner_graph.GetAllAxis().at(concat_axis_id));
  std::unordered_map<std::string, ascir::Axis> dim_size_to_axis;
  for (size_t i = 0U; i < store_nodes.size(); ++i) {
    const auto &store_node = store_nodes[i];
    const auto &dim_size = store_node->outputs[0].attr.repeats[concat_dim];
    const auto &it = dim_size_to_axis.find(dim_size.Str().get());
    ascir::Axis new_axis;
    if (it != dim_size_to_axis.cend()) {
      new_axis = it->second;
    } else {
      new_axis =
          owner_graph.CreateAxis(concat_axis.name + "_s_" + std::to_string(i),
                                 ascir::Axis::kAxisTypeOriginal,
                                 dim_size,
                                 {concat_axis.id}, ge::kIdNone);
    }
    std::set<ge::Node *> unused_visited_nodes;
    UpdateAxisByPath(owner_graph, store_node, unused_visited_nodes, concat_axis, new_axis);
  }
}

int32_t ConcatFusionCaseGenerator::RemoveUnusedNodes(const ge::AscNodePtr &concat_node) const {
  auto owner_compute_graph = concat_node->GetOwnerComputeGraph();
  ASCCOMMON_CHK_STATUS_RET(owner_compute_graph->RemoveNode(concat_node),
                           "Failed to remote node: %s",
                           concat_node->GetNamePtr());
  ASCCOMMON_CHK_STATUS_RET(owner_compute_graph->RemoveNode(ori_store_node_),
                           "Failed to remote node: %s",
                           ori_store_node_->GetNamePtr());
  ASCCOMMON_CHK_STATUS_RET(owner_compute_graph->RemoveNode(ori_output_node_),
                           "Failed to remote node: %s",
                           ori_output_node_->GetNamePtr());
  return ASCCOMMON_SUC;
}

int32_t ConcatFusionCaseGenerator::SplitConcatAxis(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (node->attr.api.compute_type != ge::ComputeType::kComputeConcat) {
      continue;
    }
    const auto &input_repeats = node->inputs[0].attr.repeats;
    const auto &output_repeats = node->outputs[0].attr.repeats;
    if (input_repeats.size() != output_repeats.size()) {
      ERROR_PRINT("Node [%s]'s output size mismatch with input, please check if graph is valid.", node->GetNamePtr());
      return ASCCOMMON_ERR;
    }
    uint32_t concat_dim{0U};
    for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
      if (input_repeats[i] != output_repeats[i]) {
        concat_dim = i;
        break;
      }
    }

    // concat 的输出不需要刷
    std::set<ge::Node *> visited_nodes;
    std::queue<ge::NodePtr> output_path_nodes;
    output_path_nodes.emplace(node);
    while (!output_path_nodes.empty()) {
      auto &top = output_path_nodes.front();
      visited_nodes.emplace(top.get());
      for (const auto &out_node : top->GetOutDataNodes()) {
        output_path_nodes.emplace(out_node);
      }
      output_path_nodes.pop();
    }
    ascir::AxisId concat_axis_id = node->attr.sched.axis[concat_dim];
    ascir::Axis concat_axis = *(owner_graph.GetAllAxis().at(concat_axis_id));
    for (size_t i = 0UL; i < node->GetInDataNodesSize(); ++i) {
      ascir::Axis new_axis =
          owner_graph.CreateAxis(concat_axis.name + "_s_" + std::to_string(i),
                                 node->inputs[i].attr.repeats[concat_dim]);
      auto input_node = node->GetInDataNodes().at(i);
      ASCCOMMON_CHECK_NOTNULL(input_node);
      UpdateAxisByPath(owner_graph, input_node, visited_nodes, concat_axis, new_axis);
    }
  }
  return ASCCOMMON_SUC;
}

void ConcatFusionCaseGenerator::UpdateAxisByPath(::ascir::ImplGraph &owner_graph,
                                                 const ge::NodePtr &input_node,
                                                 std::set<ge::Node *> &visited_nodes,
                                                 const ge::Axis &concat_axis,
                                                 const ge::Axis &new_axis) {
  std::queue<ge::NodePtr> path_nodes;
  path_nodes.emplace(input_node);
  while (!path_nodes.empty()) {
    auto top = path_nodes.front();
    path_nodes.pop();
    visited_nodes.emplace(top.get());
    ::ascir::NodeView input_view = std::dynamic_pointer_cast<ge::AscNode>(top);
    if (!owner_graph.TryApplyAxisReplace(input_view, concat_axis, new_axis)) {
      continue;
    }
    // 向上遍历
    for (size_t idx = 0UL; idx < top->GetInDataNodesSize(); ++idx) {
      if (visited_nodes.count(top->GetInDataNodes().at(idx).get()) == 0UL) {
        path_nodes.push(top->GetInDataNodes().at(idx));
      }
    }
    // 向下遍历
    for (auto &out_node : top->GetOutDataNodes()) {
      if (visited_nodes.count(out_node.get()) == 0UL) {
        path_nodes.emplace(out_node);
      }
    }
  }
}
}  // namespace optimize
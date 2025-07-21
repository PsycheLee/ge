/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "concat_schedule_case_generator.h"
#include <queue>
#include "graph/utils/graph_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "ascir_utils.h"
#include "ascir_ops_utils.h"
#include "ascir_ops.h"
#include "schedule_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace optimize {
namespace {
constexpr uint32_t kMaxInputNum = 48U;
constexpr int32_t kAlignment = 32;
constexpr int32_t kMinSizeForSmallTail = kAlignment * 2;
}  // namespace

Status ConcatFusionCaseGenerator::Generate(ascir::HintGraph &graph,
                                           std::vector<ascir::ImplGraph> &graphs,
                                           std::vector<std::string> &score_functions) {
  auto concat_nodes = FindConcatNodes(graph);
  if (concat_nodes.empty()) {
    return ge::SUCCESS;
  }
  auto concat_node = concat_nodes.front();
  bool is_first_dim = false;
  size_t concat_dim = 0;
  GE_CHK_STATUS_RET(ResolveConcatDim(concat_node, concat_dim, is_first_dim), "ResolveConcatDim failed");
  GE_ASSERT_SUCCESS(SplitDataForDifferentConcatDim(graph, concat_dim), "Failed to split data for graph:[%s].",
                    graph.GetName().c_str());
  // case1. 首轴concat，转store
  if (is_first_dim) {
    // gm concat
    GE_CHK_STATUS_RET(ConvertConcatToStores(graph, concat_node, concat_dim), "ConvertConcatToStores failed");
    graphs.emplace_back(graph);
    GELOGI("concat_first_dim = %d, num_inputs = %u, 1 template was generated",
           static_cast<int32_t>(is_first_dim), concat_node->inputs.Size());
    return ge::SUCCESS;
  }

  // 如果匹配小尾轴, UB能全载，则不需要生成case3模板
  if (ascir::utils::UseSmallTailConcatApi(*concat_node)) {
    graphs.emplace_back(graph);
    GELOGI("match small tail pattern, 1 template was generated");
    return ge::SUCCESS;
  }

  // 改轴之前，备份图用于ub不全载case
  ascir::ImplGraph optimized_graph((graph.GetName() + "_group_concat").c_str());
  optimized_graph.CopyFrom(graph);

  // case2. 生成ub内concat的case
  if (concat_node->inputs.Size() <= kMaxInputNum) {
    graphs.emplace_back(graph);
  }

  // case3. 在ub不全载的case的图中, 对concat进行分组
  concat_node = FindConcatNodes(optimized_graph).front();
  bool split = false;
  GE_CHK_STATUS_RET(SplitConcats(optimized_graph, concat_node, concat_dim, split), "SplitConcats failed");
  if (!split) {
    GE_CHK_STATUS_RET(ConvertConcatToStores(optimized_graph, concat_node, concat_dim), "ConvertConcatToStores failed");
  }
  graphs.emplace_back(optimized_graph);
  GELOGI("Concat on non-first dim, split concat into groups templates generated, split = %d",
         static_cast<int32_t>(split));
  GE_ASSERT_TRUE(!graphs.empty(), "No template was generated");
  // 多模板, 为ub concat模板提供打分函数
  if (graphs.size() > 1U) {
    concat_node = FindConcatNodes(graphs[0]).front();
    score_functions.resize(2U); // ub_concat + concat_2_store
    GE_CHK_STATUS_RET(GenerateScoreFuncForUbConcat(graph, concat_node, concat_dim, score_functions[0]),
                      "Failed to generate score func");
  }
  return ge::SUCCESS;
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

Status ConcatFusionCaseGenerator::ResolveConcatDim(const ge::AscNodePtr &concat_node, size_t &concat_dim,
                                                   bool &is_first_dim) {
  const auto &input_repeats = concat_node->inputs[0].attr.repeats;
  const auto &output_repeats = concat_node->outputs[0].attr.repeats;
  GE_ASSERT_TRUE(input_repeats.size() == output_repeats.size(),
                 "input_repeats.size() = %zu, mismatches output_repeats.size() = %zu", input_repeats.size(),
                 output_repeats.size());
  size_t non_one_count = 0U;
  for (size_t i = 0U; i < input_repeats.size(); ++i) {
    if (ge::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != ge::TriBool::kTrue) {
      concat_dim = i;
      is_first_dim = (non_one_count == 0);
      break;
    }
    if (input_repeats[i] != ge::ops::One) {
      ++non_one_count;
    }
  }
  is_first_dim = (is_first_dim || (concat_dim == 0UL)); // 单输入时，当成首轴转store处理
  GELOGI("node:%s input_shape = %s, output_shape = %s, is_first_dim_concat = %d", concat_node->GetName().c_str(),
         ge::ToString(input_repeats).c_str(), ge::ToString(output_repeats).c_str(), is_first_dim);
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::ConvertConcatToStores(ascir::HintGraph &owner_graph,
                                                        const ge::AscNodePtr &concat_node, size_t concat_dim) {
  GE_CHK_STATUS_RET(Prepare(concat_node, concat_dim), "Prepare failed");
  const auto &all_in_data_anchors = concat_node->GetAllInDataAnchors();
  // 逆序遍历，防止RemoveEdge改变下标
  for (size_t i = 0UL; i < all_in_data_anchors.size(); ++i) {
    const auto in_index = all_in_data_anchors.size() - i - 1UL;
    const auto &concat_in_anchor = all_in_data_anchors.at(in_index);
    GE_CHK_STATUS_RET(ReplaceWithStore(owner_graph, concat_node, concat_in_anchor), "ReplaceWithStore failed");
  }
  GE_CHK_STATUS_RET(RemoveUnusedNodes(concat_node), "RemoveUnusedNodes failed");
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(owner_graph));
  ascir::utils::DumpGraph(owner_graph, "AfterConvertConcatToStore");
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::SplitConcats(ascir::HintGraph &owner_graph,
                                               const ge::AscNodePtr &concat_node,
                                               size_t concat_dim,
                                               bool &split) {
  GE_CHK_STATUS_RET(Prepare(concat_node, concat_dim), "Prepare failed");
  std::vector<ConcatGroupPartitioner::ConcatGroup> groups;
  ConcatGroupPartitioner partitioner(concat_node, concat_dim);
  GE_ASSERT_SUCCESS(partitioner.PartitionGroups(groups));
  if (groups.size() <= 1U) {
    return ge::SUCCESS;
  }
  const auto &all_in_data_anchors = concat_node->GetAllInDataAnchors();
  std::vector<ge::OutDataAnchorPtr> out_data_anchors;
  for (size_t i = 0U; i < groups.size(); ++i) {
    const auto &group = groups[i];
    GELOGI("group[%zu] start = %ld, end = %ld", i, group.start, group.end);
  }
  for (size_t i = 0U; i < groups.size(); ++i) {
    const auto &group = groups[groups.size() - i - 1];
    if (group.end - group.start == 1) {
      // load -> store
      const auto in_index = group.start;
      const auto &concat_in_anchor = all_in_data_anchors.at(in_index);
      GE_CHK_STATUS_RET(ReplaceWithStore(owner_graph, concat_node, concat_in_anchor), "ReplaceWithStore failed");
    } else {
      // loads -> concat -> store
      GE_CHK_STATUS_RET(ReplaceWithConcat(owner_graph, concat_node, concat_dim, group.start, group.end));
    }
  }
  for (auto node : owner_graph.GetAllNodes()) {
    const auto it = concat_node_to_start_index_.find(node);
    if (it != concat_node_to_start_index_.cend()) {
      GE_ASSERT_SUCCESS(UpdateConcatAxis(owner_graph, node, concat_dim, it->second));
    }
  }
  GE_CHK_STATUS_RET(RemoveUnusedNodes(concat_node), "RemoveUnusedNodes failed");
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(owner_graph));
  ascir::utils::DumpGraph(owner_graph, "AfterSplitConcat");
  split = true;
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::Prepare(const ge::AscNodePtr &concat_node, size_t concat_dim) {
  const auto &concat_out_data_nodes = concat_node->GetOutDataNodes();
  GE_ASSERT_TRUE(concat_out_data_nodes.size() == 1UL, "Concat node:%s links to %zu nodes", concat_node->GetNamePtr(),
                 concat_out_data_nodes.size());
  ori_store_node_ = std::dynamic_pointer_cast<ge::AscNode>(concat_out_data_nodes.at(0U));
  GE_CHECK_NOTNULL(ori_store_node_, "ori_store_node is nullptr or not an AscNode");
  GE_ASSERT_TRUE(ori_store_node_->GetType() == ge::ascir_op::Store::Type,
                 "Concat node:%s links to %s:%s, not a Store node", concat_node->GetNamePtr(),
                 ori_store_node_->GetNamePtr(), ori_store_node_->GetTypePtr());
  const auto &store_out_data_nodes = ori_store_node_->GetOutDataNodes();
  GE_ASSERT_TRUE(store_out_data_nodes.size() == 1UL, "Concat node:%s links to %zu nodes", concat_node->GetNamePtr(),
                 store_out_data_nodes.size());
  ori_output_node_ = std::dynamic_pointer_cast<ge::AscNode>(store_out_data_nodes.at(0U));
  GE_CHECK_NOTNULL(ori_output_node_, "ori_output_node is nullptr or not an AscNode");
  GE_ASSERT_TRUE(ori_output_node_->GetType() == ge::ascir_op::Output::Type,
                 "Store node:%s links to %s:%s, not a Output node", ori_store_node_->GetNamePtr(),
                 ori_output_node_->GetNamePtr(), ori_output_node_->GetTypePtr());
  ge::Expression dim_offset = ge::ops::Zero;
  for (const auto &in_anchor : concat_node->GetAllInDataAnchorsPtr()) {
    GE_ASSERT_NOTNULL(in_anchor);
    const auto &offset_expr = ori_store_node_->outputs[0].attr.strides[concat_dim] * dim_offset;
    offsets_.emplace_back(offset_expr);
    dim_offset = dim_offset + concat_node->inputs[static_cast<uint32_t>(in_anchor->GetIdx())].attr.repeats[concat_dim];
  }
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::ReplaceWithStore(::ascir::ImplGraph &owner_graph, const ge::AscNodePtr &concat_node,
                                                   const ge::InDataAnchorPtr &concat_in_anchor) {
  const auto in_index = concat_in_anchor->GetIdx();
  const auto &peer_out_anchor = concat_in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor, "peer_out_anchor is null, Concat node = %s, input index = %u",
                   concat_node->GetNamePtr(), in_index);
  auto peer_in_node = dynamic_cast<ge::AscNode *>(peer_out_anchor->GetOwnerNodeBarePtr());
  GE_CHECK_NOTNULL(peer_in_node, "peer node is nullptr, Concat node = %s, input index = %u", concat_node->GetNamePtr(),
                   in_index);

  ge::ascir_op::Store store_op((ori_store_node_->GetName() + "_" + std::to_string(in_index)).c_str());
  auto store_attr = ori_store_node_->GetOpDesc()->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
  GE_CHECK_NOTNULL(store_attr, "Node attr is null, node = %s", ori_store_node_->GetNamePtr());
  store_op.attr = *store_attr;
  store_op.attr.sched.axis = peer_in_node->attr.sched.axis;
  const auto &output_tensor_attr = ori_store_node_->outputs[0];
  store_op.y.dtype = static_cast<ge::DataType>(output_tensor_attr.attr.dtype);
  *store_op.y.axis = peer_in_node->attr.sched.axis;
  *store_op.y.strides = output_tensor_attr.attr.strides;
  *store_op.y.repeats = concat_node->inputs[in_index].attr.repeats;
  auto store_node = owner_graph.AddNode(store_op);
  GE_CHECK_NOTNULL(store_node, "Failed to create Store node");
  // no member, safe to cast
  auto ir_attr = store_node->attr.ir_attr->DownCastTo<ge::ascir_op::Store::AscStoreIrAttrDef>();
  GE_ASSERT_NOTNULL(ir_attr);
  GE_CHK_STATUS_RET(ir_attr->SetOffset(offsets_[in_index]), "Failed to set offset");
  GELOGI("Store node: %s added, peer_node = %s:%d, offset = %s", store_node->GetName().c_str(),
         peer_out_anchor->GetOwnerNode()->GetName().c_str(), peer_out_anchor->GetIdx(),
         offsets_[in_index].Serialize().get());
  GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(peer_out_anchor, concat_in_anchor), "Failed to RemoveEdge");
  GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(peer_out_anchor, store_node->GetInDataAnchor(0)), "Failed to RemoveEdge");
  auto output_op_name = ori_output_node_->GetName();
  if (in_index > 0) {
    output_op_name += ("_" + std::to_string(in_index));
  }
  ge::ascir_op::Output output_op(output_op_name.c_str());
  output_op.x = store_op.y;
  int64_t index = -1;
  (void) ori_output_node_->attr.ir_attr->GetAttrValue("index", index);
  output_op.ir_attr.SetIndex(index);
  GELOGI("Output node: %s added", output_op_name.c_str());
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::ReplaceWithConcat(ascir::ImplGraph &owner_graph,
                                                    const ge::AscNodePtr &concat_node,
                                                    size_t concat_dim,
                                                    size_t start,
                                                    size_t end) {
  auto suffix = "_" + std::to_string(start) + "_" + std::to_string(end);
  ge::ascir_op::Concat concat_op((concat_node->GetName() + suffix).c_str());
  SetConcatOpAttr(concat_op, concat_node, concat_dim, start, end);
  auto new_concat_node = owner_graph.AddNode(concat_op);
  GE_ASSERT_NOTNULL(new_concat_node);
  for (size_t i = end; i > start; --i) {
    auto concat_in_anchor = concat_node->GetInDataAnchor(static_cast<int32_t>(i) - 1);
    GE_CHECK_NOTNULL(concat_in_anchor);
    auto peer_out_anchor = concat_in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(peer_out_anchor, concat_in_anchor), "Failed to RemoveEdge");
    GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(peer_out_anchor, new_concat_node->GetInDataAnchor(i - start - 1)),
                      "Failed to AddEdge");
  }

  const auto store_op_name = ori_store_node_->GetName() + suffix;
  ge::ascir_op::Store store_op(store_op_name.c_str());
  GE_CHK_STATUS_RET(SetStoreOpAttr(store_op, concat_op, start), "Failed to set attr to %s", store_op_name.c_str());
  GELOGI("Store node: %s added, offset = %s", store_op_name.c_str(), offsets_[start].Serialize().get());
  auto output_op_name = ori_output_node_->GetName();
  if (start > 0UL) {
    output_op_name += suffix;
  }
  ge::ascir_op::Output output_op(output_op_name.c_str());
  output_op.x = store_op.y;
  int64_t index = -1;
  (void) ori_output_node_->attr.ir_attr->GetAttrValue("index", index);
  output_op.ir_attr.SetIndex(index);
  GELOGI("Output node: %s added", output_op_name.c_str());
  concat_node_to_start_index_[std::dynamic_pointer_cast<ge::AscNode>(new_concat_node)] = start;
  return ge::SUCCESS;
}

ge::Status ConcatFusionCaseGenerator::SetConcatOpAttr(ge::ascir_op::Concat &concat_op,
                                                      const ge::AscNodePtr &concat_node,
                                                      size_t concat_dim,
                                                      size_t start,
                                                      size_t end) {
  GE_ASSERT_TRUE(end <= concat_node->inputs.Size());
  auto repeats = concat_node->inputs[start].attr.repeats;
  for (size_t i = start + 1U; i < end; ++i) {
    repeats[concat_dim] = repeats[concat_dim] + concat_node->inputs[i].attr.repeats[concat_dim];
  }
  ge::Expression stride = ge::sym::kSymbolOne;
  std::vector<ge::Expression> strides(repeats.size(), ge::sym::kSymbolOne);
  for (auto i = static_cast<int32_t>(repeats.size() - 1); i >= 0; --i) {
    strides[i] = stride;
    stride = (stride * repeats[i]);
  }
  const auto &concat_output_tensor_attr = concat_node->outputs[0].attr;
  concat_op.attr = concat_node->attr;
  concat_op.y.dtype = concat_output_tensor_attr.dtype;
  *concat_op.y.repeats = repeats;
  *concat_op.y.strides = strides;
  *concat_op.y.axis = concat_output_tensor_attr.axis;
  concat_op.DynamicInputRegister("x", end - start);
  return ge::SUCCESS;
}

ge::Status ConcatFusionCaseGenerator::SetStoreOpAttr(ge::ascir_op::Store &store_op,
                                                     const ge::ascir_op::Concat &concat_op,
                                                     size_t start_index) const {
  auto store_attr = ori_store_node_->GetOpDesc()->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
  GE_CHECK_NOTNULL(store_attr, "Node attr is null, node = %s", ori_store_node_->GetNamePtr());
  store_op.x = concat_op.y;
  store_op.attr = *store_attr;
  const auto &output_tensor_attr = ori_store_node_->outputs[0];
  store_op.y.dtype = static_cast<ge::DataType>(output_tensor_attr.attr.dtype);
  *store_op.y.axis = output_tensor_attr.attr.axis;
  *store_op.y.strides = output_tensor_attr.attr.strides;
  *store_op.y.repeats = *concat_op.y.repeats;
  // no member, safe to cast
  auto ir_attr = store_op.attr.ir_attr->DownCastTo<ge::ascir_op::Store::AscStoreIrAttrDef>();
  GE_ASSERT_NOTNULL(ir_attr);
  GE_ASSERT_TRUE(start_index < offsets_.size());
  GE_CHK_STATUS_RET(ir_attr->SetOffset(offsets_[start_index]), "Failed to set offset");
  return ge::SUCCESS;
}


Status ConcatFusionCaseGenerator::RemoveUnusedNodes(const ge::AscNodePtr &concat_node) const {
  auto owner_compute_graph = concat_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_compute_graph);
  GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(concat_node), "Failed to remote node: %s",
                    concat_node->GetNamePtr());
  GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(ori_store_node_), "Failed to remote node: %s",
                    ori_store_node_->GetNamePtr());
  GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(ori_output_node_), "Failed to remote node: %s",
                    ori_output_node_->GetNamePtr());
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::UpdateConcatAxis(ascir::ImplGraph &owner_graph,
                                                   ge::AscNodePtr &node,
                                                   uint32_t concat_dim,
                                                   size_t start_index) {
  const auto &output_repeats = node->outputs[0].attr.repeats;
  ascir::AxisId concat_axis_id = node->attr.sched.axis[concat_dim];
  ascir::Axis concat_axis = *(owner_graph.GetAllAxis().at(concat_axis_id));
  GELOGI("concat_axis = %s, output_repeats[concat_dim] = %s",
         ge::SymbolicUtils::ToString(concat_axis.size).c_str(),
         ge::SymbolicUtils::ToString(output_repeats[concat_dim]).c_str());
  auto new_concat_axis = owner_graph.CreateAxis(concat_axis.name + "_ss_" + std::to_string(start_index),
                                                output_repeats[concat_dim]);
  GELOGI("new axis, name = %s, size = %s",
         new_concat_axis.name.c_str(), ge::SymbolicUtils::ToString(new_concat_axis.size).c_str());
  std::set<ge::Node *> visited_nodes;
  std::queue<ge::NodePtr> output_path_nodes;
  output_path_nodes.emplace(node);
  while (!output_path_nodes.empty()) {
    auto &top = output_path_nodes.front();
    visited_nodes.emplace(top.get());
    ::ascir::NodeView input_view = std::dynamic_pointer_cast<ge::AscNode>(top);
    if (!ScheduleUtils::IsBuffer(input_view)) {
      owner_graph.TryApplyAxisReplace(input_view, concat_axis, new_concat_axis);
    }
    for (const auto &out_node : top->GetOutDataNodes()) {
      output_path_nodes.emplace(out_node);
    }
    output_path_nodes.pop();
  }
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::GenerateScoreFuncForUbConcat(const ascir::HintGraph &graph,
                                                               const ge::AscNodePtr &concat_node,
                                                               size_t concat_dim,
                                                               std::string &score_func) {
  return ConcatScoreFunctionGenerator(graph, concat_node, concat_dim).Generate(score_func);
}

Status ConcatFusionCaseGenerator::SplitDataForDifferentConcatDim(ascir::ImplGraph &owner_graph, size_t concat_dim) {
  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!ge::ops::IsOps<ge::ascir_op::Data>(node)) {
      continue;
    }
    auto output_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(output_anchor);
    auto peer_in_anchors = output_anchor->GetPeerInDataAnchors();
    std::unordered_map<ge::AxisId, std::vector<ge::InDataAnchorPtr>> same_axis_to_peer_in_anchors;
    for (size_t i = 0UL; i < peer_in_anchors.size(); ++i) {
      const auto &peer_in_anchor = peer_in_anchors.at(i);
      GE_ASSERT_NOTNULL(peer_in_anchor);
      auto load_node = dynamic_cast<ge::AscNode *>(peer_in_anchor->GetOwnerNodeBarePtr());
      GE_ASSERT_NOTNULL(load_node);
      GE_ASSERT_TRUE(concat_dim < load_node->attr.sched.axis.size());
      same_axis_to_peer_in_anchors[load_node->attr.sched.axis[concat_dim]].push_back(peer_in_anchor);
    }

    if (same_axis_to_peer_in_anchors.size() <= 1UL) {
      continue;
    }

    // 从第二组开始拆data
    auto it = std::next(same_axis_to_peer_in_anchors.begin());
    size_t idx = 0UL;
    for (; it != same_axis_to_peer_in_anchors.end(); ++it) {
      std::string node_name = node->GetName() + std::string("_") + std::to_string(idx++);
      ge::ascir_op::Data data(node_name.c_str());
      auto data_node = owner_graph.AddNode(data);
      GE_ASSERT_NOTNULL(data_node);
      data_node->attr = node->attr;
      data_node->outputs[0].attr = node->outputs[0].attr;
      auto new_out_anchor = data_node->GetOutDataAnchor(0);
      GE_ASSERT_NOTNULL(new_out_anchor);
      for (auto &peer_in_anchor : it->second) {
        GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(output_anchor, peer_in_anchor));
        GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(new_out_anchor, peer_in_anchor));
      }
    }
  }
  return ge::SUCCESS;
}

ConcatScoreFunctionGenerator::ConcatScoreFunctionGenerator(const ascir::HintGraph &graph,
                                                           ge::AscNodePtr concat_node,
                                                           uint32_t concat_dim)
    : graph_(&graph), concat_node_(std::move(concat_node)), concat_dim_(concat_dim) {}

ge::Status ConcatScoreFunctionGenerator::ParseStride() {
  num_inputs_ = concat_node_->inputs.Size();
  GE_ASSERT_TRUE(num_inputs_ > 0U);
  const auto &input_attr = concat_node_->inputs[0].attr;
  auto dtype_size = ge::GetSizeByDataType(input_attr.dtype);
  const auto num_dims = static_cast<int32_t>(input_attr.repeats.size());
  stride_ = ge::Symbol(dtype_size);
  ge::Expression const_part_stride = stride_;
  for (int32_t i = num_dims - 1; i > static_cast<int32_t>(concat_dim_); --i) {
    const auto dim_expr = input_attr.repeats[i];
    stride_ = stride_ * dim_expr;
    if (dim_expr.IsConstExpr()) {
      const_part_stride = const_part_stride * dim_expr;
    }
  }
  GE_ASSERT_TRUE(const_part_stride.GetConstValue(const_part_stride_),
                 "Failed to get int value, expr = %s",
                 const_part_stride.Str().get());
  return ge::SUCCESS;
}

Status ConcatScoreFunctionGenerator::Generate(std::string &score_func) {
  ss_ << "int32_t CalcScore(const AutofuseTilingData &tiling_data) {" << std::endl;
  if (::ascir::utils::UseSmallTailConcatApi(*concat_node_)) {
    GenerateReturnValue(1);
    score_func = ss_.str();
    return ASCCOMMON_SUC;
  }
  GE_CHK_STATUS_RET(ParseStride());
  if (const_part_stride_ % kAlignment_ == 0U) {
    GenerateReturnValue(1);
    score_func = ss_.str();
    return ASCCOMMON_SUC;
  }

  int32_t score = 0;
  GE_CHK_STATUS_RET(TryGetScoreByConstExpr(score));
  if (score != 0) {
    GenerateReturnValue(score);
    score_func = ss_.str();
    return ASCCOMMON_SUC;
  }
  GE_CHK_STATUS_RET(GenerateForUnaligned());
  score_func = ss_.str();
  return ASCCOMMON_SUC;
}

void ConcatScoreFunctionGenerator::GenerateReturnValue(int32_t score) {
  ss_ << "  return " << score << ";" << std::endl;
  ss_ << "}" << std::endl;
}

Status ConcatScoreFunctionGenerator::TryGetScoreByConstExpr(int32_t &score) {
  auto &output_concat_dim = concat_node_->outputs[0].attr.repeats[concat_dim_];
  if (!output_concat_dim.IsConstExpr()) {
    GELOGI("output concat dim is non-const, cannot resolve score at compile time");
    return ge::SUCCESS;
  }
  int64_t concat_dim_size = -1;
  GE_ASSERT_TRUE(output_concat_dim.GetConstValue(concat_dim_size),
                 "Failed to get int value, expr = %s",
                 output_concat_dim.Str().get());
  int64_t num_aligned = 0U;
  auto align_threshold =
      static_cast<int64_t>(std::ceil(static_cast<double>(concat_dim_size) * (1.0 - kMaxUnalignedRate)));
  for (size_t i = 0U; i < num_inputs_; ++i) {
    const auto &input = concat_node_->inputs[i];
    GE_WARN_ASSERT(input.attr.repeats[concat_dim_].IsConstExpr(), "concat dim of input[%zu] is non-const", i);
    int64_t dim = -1;
    GE_ASSERT_TRUE(input.attr.repeats[concat_dim_].GetConstValue(dim),
                   "Failed to get int value, expr = %s",
                   input.attr.repeats[concat_dim_].Str().get());
    if ((dim * const_part_stride_) % kAlignment_ == 0) {
      GELOGD("input[%zu] is aligned, dim_size = %ld", i, dim);
      num_aligned += dim;
    } else {
      break;
    }
  }
  if (num_aligned >= align_threshold) {
    score = 1;
    GELOGI("aligned = %u/%u, reaches aligned threshold", num_aligned, concat_dim_size);
    return ASCCOMMON_SUC;
  }
  // concat dim之后的dim全为const, 不满足对齐率则为不对齐
  if (stride_.IsConstExpr()) {
    score = -1;
    GELOGI("aligned = %u/%u, did not reach aligned threshold", num_aligned, concat_dim_size);
    return ASCCOMMON_SUC;
  }

  // concat dim之后的dim不全为const, 无法确定是否对齐
  score = 0;
  GELOGI("Cannot resolve score at compile time");
  return ASCCOMMON_SUC;
}

Status ConcatScoreFunctionGenerator::GenerateForUnaligned() {
  // 该模板必然为第0个result的第0个group
  const auto &tiling_data = "tiling_data.graph0_result0_g0_tiling_data";
  std::vector<std::pair<ge::Expression, ge::Expression>> replacements;
  for (const auto &size_var : graph_->GetAllSizeVar()) {
    if (!size_var->expr.IsConstExpr()) {
      replacements.emplace_back(size_var->expr, ge::Symbol((std::string("t.") + size_var->expr.Str().get()).c_str()));
    }
  }
  auto &output_concat_dim = concat_node_->outputs[0].attr.repeats[concat_dim_];
  ss_ << "  const auto &t = " << tiling_data << ";" << std::endl;
  ss_ << "  auto stride = static_cast<int64_t>(" << stride_.Replace(replacements).Str().get() << ");" << std::endl;
  ss_ << "  if (stride % 32 == 0) { return 1; }" << std::endl;
  ss_ << "  std::vector<int64_t> concat_dims;" << std::endl;
  ss_ << "  concat_dims.reserve(" << num_inputs_ << ");" << std::endl;
  for (size_t i = 0U; i < num_inputs_; ++i) {
    ss_ << "  concat_dims.emplace_back(static_cast<int64_t>("
        << concat_node_->inputs[i].attr.repeats[concat_dim_].Replace(replacements).Str().get()
        << "));" << std::endl;
  }
  ss_ << "  size_t num_unaligned = 0U;" << std::endl;
  ss_ << "  size_t max_unaligned = static_cast<int64_t>(std::ceil(static_cast<double>(";
  ss_ << output_concat_dim.Replace(replacements).Str().get() << ") * " << kMaxUnalignedRate << "));" << std::endl;
  ss_ << "  bool already_unaligned = false;" << std::endl;
  ss_ << "  for (int32_t i = 0; i < " << num_inputs_ << "; ++i) {" << std::endl;
  ss_ << "    if (already_unaligned || (stride * concat_dims[i] % 32) != 0) {" << std::endl;
  ss_ << "      num_unaligned += concat_dims[i];" << std::endl;
  ss_ << "      already_unaligned = true;" << std::endl;
  ss_ << "      if (num_unaligned >= max_unaligned) { return -1; }" << std::endl;
  ss_ << "    }" << std::endl;
  ss_ << "  }" << std::endl;
  ss_ << "  return 1;" << std::endl;
  ss_ << "}" << std::endl;
  GELOGI("code generated: %s", ss_.str().c_str());
  return ASCCOMMON_SUC;
}

ConcatGroupPartitioner::ConcatGroupPartitioner(ge::AscNodePtr concat_node, size_t concat_dim)
    : concat_node_(std::move(concat_node)), concat_dim_(concat_dim) {
}

Status ConcatGroupPartitioner::Initialize() {
  constexpr uint32_t kLargeInputNum = 512;
  // 防止group过小
  GE_ASSERT_SUCCESS(IndexIo());
  const auto &output_attr = concat_node_->outputs[0].attr;
  dtype_size_ = ge::GetSizeByDataType(output_attr.dtype);
  GE_ASSERT_TRUE(dtype_size_ > 0,
                 "unsupported dtype: %d, size = %ld",
                 static_cast<int32_t>(output_attr.dtype),
                 dtype_size_);
  const auto is_tail_concat = (concat_dim_ == output_attr.repeats.size() - 1UL);
  can_use_small_tail = is_tail_concat && (dtype_size_ == sizeof(uint16_t) || dtype_size_ == sizeof(uint32_t));
  group_type_to_limit_[kGroupTypeDefault] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeAligned] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeSmallTail] = kMaxBlockSizeForSmallTail;
  const uint32_t num_inputs = concat_node_->inputs.Size();
  const uint32_t alignment = kAlignment / static_cast<uint32_t>(dtype_size_);
  max_input_num_per_group_ = (num_inputs / 2U + alignment - 1U) / alignment * alignment;
  const uint32_t max_input_num = num_inputs >= kLargeInputNum ? kMaxInputNum : 32U;
  const uint32_t min_input_num = alignment;  // 防止group过小
  max_input_num_per_group_ = std::max(std::min(max_input_num_per_group_, max_input_num), min_input_num);
  GELOGI("input_num = %u, max_input_num_per_group = %u", num_inputs, max_input_num_per_group_);
  return ge::SUCCESS;
}

Status ConcatGroupPartitioner::PartitionGroups(std::vector<ConcatGroup> &groups) {
  GE_ASSERT_SUCCESS(Initialize());
  const auto &output_attr = concat_node_->outputs[0].attr;
  for (size_t i = concat_dim_ + 1; i < output_attr.repeats.size(); ++i) {
    const auto &expr = output_attr.repeats[i];
    GE_CHK_BOOL_RET_SPECIAL_STATUS(!expr.IsConstExpr(), ge::SUCCESS, "contains non-static dim after concat dim");
    int64_t value = -1;
    GE_ASSERT_TRUE(expr.GetConstValue(value));
    GE_ASSERT_TRUE(value >= 0);
    stride_ *= value;
  }
  GELOGD("stride = %ld", stride_);
  const auto &all_in_data_anchors = concat_node_->GetAllInDataAnchorsPtr();
  for (size_t i = 0UL; i < all_in_data_anchors.size(); ++i) {
    const auto &repeats = concat_node_->inputs[i].attr.repeats;
    const auto &expr = repeats[concat_dim_];
    int64_t size = -1;
    if (expr.IsConstExpr()) {
      GE_ASSERT_TRUE(expr.GetConstValue(size));
      GE_ASSERT_TRUE(size >= 0);
      size *= stride_;
    }
    // 需要单独一组的case: 动态, 或存在输出多引用, 或大小超过阈值
    if (!expr.IsConstExpr() || (multi_ref_input_indices_.count(i) > 0)
        || ((size * dtype_size_) > kGroupEltSizeThreshold)) {
      if (index_start_ != -1) {
        GroupEnd(i, kGroupTypeNone);
      }
      groups_.emplace_back(ConcatGroup{i, i + 1, kGroupTypeNone, -1});
      continue;
    }
    auto new_group_type = GetGroupType(size);
    if (index_start_ == -1) {
      GroupStart(static_cast<int64_t>(i), new_group_type, size);
      continue;
    }
    if (NeedSubmit(i, size, new_group_type)) {
      GroupEnd(i, new_group_type);
      if (index_start_ == -1) {
        GroupStart(static_cast<int64_t>(i), new_group_type, size);
        continue;
      }
    }
    UpdateStatus(i, size);
  }
  if (index_start_ != -1) {
    GroupEnd(all_in_data_anchors.size(), kGroupTypeNone);
  }
  MergeSmallGroups(groups);
  return ge::SUCCESS;
}

bool ConcatGroupPartitioner::NeedSubmit(size_t i, int64_t size, int32_t new_group_type) const {
  // 以下场景需要提交当前group: 1. group_type不同；2. 超过size上限, 3. 超过数量上限
  return (group_type_ != new_group_type) ||
      ((cur_size_ + size) > GetSizeLimitByGroupType(group_type_)) ||
      (i - index_start_ >= max_input_num_per_group_);
}

void ConcatGroupPartitioner::UpdateStatus(size_t index, int64_t size) {
  cur_size_ += size;
  auto total_size = cur_size_ * dtype_size_;
  if ((group_type_ == kGroupTypeSmallTail) && (total_size % kAlignment == 0) && (total_size >= kMinSizeForSmallTail)) {
    last_aligned_index_ = index;
    last_aligned_size_ = cur_size_;
  }
}

void ConcatGroupPartitioner::GroupStart(int64_t index_start, int32_t group_type, int64_t size) {
  index_start_ = index_start;
  group_type_ = group_type;
  cur_size_ = size;
}

void ConcatGroupPartitioner::GroupEnd(size_t index_end, int32_t new_group_type) {
  if (group_type_ != kGroupTypeSmallTail) {
    groups_.emplace_back(ConcatGroup{static_cast<size_t>(index_start_), index_end, group_type_, cur_size_});
    index_start_ = -1;
    return;
  }

  // 小尾轴时，因为输出需要跳写且暂时不支持pad, 所以如果ub不对齐，只能退化到默认的Concat实现
  // 所以此处尽量对齐到32
  if (last_aligned_index_ > 0) {
    // 有足够多的输入组成对齐的小尾轴concat
    ConcatGroup group{static_cast<size_t>(index_start_), last_aligned_index_ + 1, group_type_, last_aligned_size_};
    groups_.emplace_back(group);
    cur_size_ -= last_aligned_size_;
    if (last_aligned_index_ + 1 != index_end) {
      index_start_ = static_cast<int64_t>(last_aligned_index_) + 1;
      // 如果对齐边界后还有剩下的，且group type切换，则转为Default
      if (new_group_type != group_type_) {
        group_type_ = kGroupTypeDefault;
      }
    } else {
      index_start_ = -1;
    }
  } else {
    // 没有足够多的输入组成对齐的小尾轴concat，则将该group进行拆分
    if ((!groups_.empty()) && (groups_.back().group_type == kGroupTypeDefault)) {
      // 可以与前一个group合并
      if (index_end - groups_.back().start < max_input_num_per_group_) {
        // 如果将当前小尾轴的inputs作为default加入到前一个group中后input未达到max, 则pop出来，继续累积
        index_start_ = static_cast<int64_t>(groups_.back().start);
        groups_.pop_back();
      } else {
        groups_.back().end = groups_.back().start + max_input_num_per_group_;
        index_start_ = static_cast<int64_t>(groups_.back().end);
      }
    }
    group_type_ = kGroupTypeDefault;
  }
  last_aligned_index_ = 0;
  last_aligned_size_ = -1;

  if ((index_start_ != -1) && (group_type_ != new_group_type)) {
    groups_.emplace_back(ConcatGroup{static_cast<size_t>(index_start_), index_end, group_type_, cur_size_});
    index_start_ = -1;
  }
}

ge::Status ConcatGroupPartitioner::IndexIo() {
  // 防止后续拆出同一个图有多个Concat，先简单处理，都转为Store
  for (const auto &in_data_anchor : concat_node_->GetAllInDataAnchorsPtr()) {
    GE_CHECK_NOTNULL(in_data_anchor);
    // 遍历到Load为止
    auto peer_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_anchor);
    auto peer_node = peer_anchor->GetOwnerNodeBarePtr();
    GE_CHECK_NOTNULL(peer_node);
    auto root_nodes = FindRootNodes(peer_node);
    for (const auto &root_node : root_nodes) {
      root_to_in_[root_node->GetName()].emplace(in_data_anchor->GetIdx());
    }
  }
  for (const auto &root_and_in : root_to_in_) {
    if (root_and_in.second.size() > 1U) {
      for (auto index : root_and_in.second) {
        multi_ref_input_indices_.emplace(index);
      }
    }
  }
  return ge::SUCCESS;
}

std::vector<const ge::Node *> ConcatGroupPartitioner::FindRootNodes(const ge::Node *node) {
  std::vector<const ge::Node *> root_nodes;
  std::set<const ge::Node *> visited;
  std::vector<const ge::Node *> nodes{node};
  while (!nodes.empty()) {
    auto cur_node = nodes.back();
    nodes.pop_back();
    // 向上，到Load为止
    const auto &in_data_nodes = cur_node->GetInDataNodes();
    if ((!in_data_nodes.empty()) &&
        (ge::ops::IsOps<ge::ascir_op::Data>(in_data_nodes.at(0)) ||
            ge::ops::IsOps<ge::ascir_op::Scalar>(in_data_nodes.at(0)))) {
      root_nodes.emplace_back(cur_node);
      continue;
    }
    (void)visited.emplace(cur_node).second;
    for (const auto &in_data_node : cur_node->GetInDataNodes()) {
      if (in_data_node != nullptr && visited.find(in_data_node.get()) == visited.cend()) {
        nodes.emplace_back(in_data_node.get());
      }
    }
  }
  return root_nodes;
}

int64_t ConcatGroupPartitioner::GetSizeLimitByGroupType(int32_t group_type) const {
  return group_type_to_limit_.at(group_type);
}

int32_t ConcatGroupPartitioner::GetGroupType(int64_t size) const {
  if (((size * dtype_size_) % kAlignment) == 0) {
    return kGroupTypeAligned;
  }
  if (can_use_small_tail && (size <= kSmallTailLimit)) {
    return kGroupTypeSmallTail;
  }
  return kGroupTypeDefault;
}

void ConcatGroupPartitioner::MergeSmallGroups(std::vector<ConcatGroup> &groups) {
  // 将过小的group转为default, 供后续合并
  ConvertToDefaultIfTooSmall();
  for (size_t index = 0UL; index < groups_.size() - 1UL; ++index) {
    auto &lhs_group = groups_[index];
    auto &rhs_group = groups_[index + 1];
    if (CanMerge(lhs_group, rhs_group)) {
      // align + default -> default
      // default + default -> default
      if (((lhs_group.group_type == kGroupTypeAligned) || (lhs_group.group_type == kGroupTypeDefault)) &&
          (rhs_group.group_type == kGroupTypeDefault)) {
        rhs_group.start = lhs_group.start;
        rhs_group.size += lhs_group.size;
        lhs_group.size = 0;
        lhs_group.end = lhs_group.start;
      }
    }
  }
  for (const auto &group : groups_) {
    if (group.start != group.end) {
      groups.emplace_back(group);
    }
  }
}

bool ConcatGroupPartitioner::CanMerge(const ConcatGroupPartitioner::ConcatGroup &lhs,
                                      const ConcatGroupPartitioner::ConcatGroup &rhs) const {
  auto total_num = (lhs.end - lhs.start) + (rhs.end - rhs.start);
  return (total_num <= max_input_num_per_group_) && ((lhs.size + rhs.size) <= kMaxBlockSize);
}

void ConcatGroupPartitioner::ConvertToDefaultIfTooSmall() {
  for (auto &group : groups_) {
    if ((group.group_type == kGroupTypeSmallTail) && (group.end - group.start == 1)) {
      group.group_type = kGroupTypeDefault;
    }
  }
}

}  // namespace optimize

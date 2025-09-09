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

#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "graph/utils/graph_utils.h"

#include "ascir/meta/ascir_utils.h"
#include "ascir/meta/ascir_ops_utils.h"
#include "optimize/schedule_utils.h"
#include "optimize/task_generator/concat_group_partitioner.h"
#include "optimize/task_generator/concat_score_function_generator.h"
#include "platform/platform_factory.h"

namespace optimize {
namespace {
constexpr uint32_t kMaxInputNum = 48U;
constexpr int32_t kAlignment = 32;
constexpr size_t kTemplateSizeAll = 3UL;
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
  GE_ASSERT_SUCCESS(SplitDataForDifferentConcatDim(graph, concat_dim, is_first_dim),
                    "Failed to split data for graph:[%s].", graph.GetName().c_str());
  // case1. 首轴concat，转store
  if (is_first_dim) {
    // gm concat
    GE_CHK_STATUS_RET(ConvertConcatToStores(graph, concat_node, concat_dim), "ConvertConcatToStores failed");
    graphs.emplace_back(graph);
    GELOGI("concat on first dim, num_inputs = %u, 1 template was generated", concat_node->inputs.Size());
    return ge::SUCCESS;
  }

  auto platform = PlatformFactory::GetInstance().GetPlatform();
  GE_ASSERT_NOTNULL(platform);
  support_small_tail_ = platform->IsConcatSupportSmallTailKernel();
  // case2. 生成ub内concat的case
  if (concat_node->inputs.Size() <= kMaxInputNum) {
    graphs.emplace_back(graph);
    // 如果匹配小尾轴, UB能全载，则不需要生成case3模板
    if (support_small_tail_ && ascir::utils::UseSmallTailConcatApi(*concat_node)) {
      GELOGI("match small tail pattern, 1 template was generated");
      return ge::SUCCESS;
    }
  }

  // case3. 在ub不全载的case的图中, 对concat进行分组
  GE_ASSERT_SUCCESS(AddTemplateForSplitConcat(graph, concat_dim, graphs));

  // 如果是动态shape, 添加small tail模板，运行时通过score func选择
  if (NeedDynSmallTailTemplate(concat_node, concat_dim)) {
    GE_ASSERT_SUCCESS(AddTemplateForSmallTail(graph, graphs));
  }

  // 多模板, 为ub concat模板提供打分函数
  GE_ASSERT_SUCCESS(GenerateScoreFunctions(graphs, concat_dim, score_functions));
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::AddTemplateForSplitConcat(const ascir::HintGraph &graph, size_t concat_dim, std::vector<ascir::ImplGraph> &graphs) {
  ascir::ImplGraph optimized_graph((graph.GetName() + "_group_concat").c_str());
  optimized_graph.CopyFrom(graph);
  auto concat_node = FindConcatNodes(optimized_graph).front();
  bool split = false;
  GE_CHK_STATUS_RET(SplitConcats(optimized_graph, concat_node, concat_dim, split), "SplitConcats failed");
  GELOGI("Concat on non-first dim, split concat into groups templates generated, split = %d",
         static_cast<int32_t>(split));
  if (split) {
    if (concat_node->outputs[0].attr.repeats[concat_dim].IsConstExpr()) {
      // 经过split的性能更好, 防止ATT选错, 删除非Split的
      graphs.clear();
    }
  } else {
    GE_CHK_STATUS_RET(ConvertConcatToStores(optimized_graph, concat_node, concat_dim), "ConvertConcatToStores failed");
  }
  graphs.emplace_back(optimized_graph);
  return ge::SUCCESS;
}

bool ConcatFusionCaseGenerator::NeedDynSmallTailTemplate(const ge::AscNodePtr &concat_node, size_t concat_dim) const {
  const auto dtype_size = GetSizeByDataType(concat_node->outputs[0].attr.dtype);
  GE_WARN_ASSERT(dtype_size > 0);
  return support_small_tail_ &&
      ((dtype_size == sizeof(uint16_t)) || (dtype_size == sizeof(uint32_t))) &&
      (concat_node->inputs.Size() <= kMaxInputNum) &&
      (!concat_node->outputs[0].attr.strides[concat_dim - 1].IsConstExpr());
}

Status ConcatFusionCaseGenerator::AddTemplateForSmallTail(const ascir::HintGraph &graph,
                                                          std::vector<ascir::ImplGraph> &graphs) {
  GELOGI("exits dynamic dim after concat_dim, generate force small tail template");
  ascir::ImplGraph force_small_tail_graph((graph.GetName() + "_force_small_tail").c_str());
  force_small_tail_graph.CopyFrom(graph);
  auto force_small_tail_node = FindConcatNodes(force_small_tail_graph).front();
  GE_ASSERT_TRUE(ge::AttrUtils::SetBool(force_small_tail_node->GetOpDesc(), "_concat_small_tail", true));
  graphs.emplace_back(force_small_tail_graph);
  return ge::SUCCESS;
}

Status ConcatFusionCaseGenerator::GenerateScoreFunctions(const std::vector<ascir::ImplGraph> &graphs,
                                                         size_t concat_dim,
                                                         std::vector<std::string> &score_functions) const {
  if (support_small_tail_ && (graphs.size() > 1U)) {
    score_functions.resize(graphs.size());
    auto concat_node = FindConcatNodes(graphs.front()).front();
    GE_CHK_STATUS_RET(ConcatScoreFunctionGenerator(graphs.back(), concat_node, concat_dim)
                          .Generate(score_functions.front()),
                      "Failed to generate score func for ub_concat");
    if (graphs.size() == kTemplateSizeAll) {
      GE_CHK_STATUS_RET(ConcatScoreFunctionGenerator(graphs.back(), concat_node, concat_dim)
                            .GenerateForCheckSmallTail(score_functions.back()),
                        "Failed to generate score func for small_tail_concat");
    }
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
    if (ge::SymbolicUtils::StaticCheckEq(input_repeats[i], ge::ops::One) != ge::TriBool::kTrue ) {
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
  if ((groups.size() <= 1U) || (groups.size() == concat_node->inputs.Size())) {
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

Status ConcatFusionCaseGenerator::SplitDataForDifferentConcatDim(ascir::ImplGraph &owner_graph,
                                                                 size_t concat_dim,
                                                                 bool is_first_dim_concat) {
  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!ge::ops::IsOps<ge::ascir_op::Data>(node)) {
      continue;
    }
    auto output_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(output_anchor);
    std::map<ge::AxisId, size_t> axis_id_to_index;
    std::map<size_t, std::vector<ge::InDataAnchorPtr>> index_to_peer_in_anchors;
    size_t idx_gen = 0UL;
    for (const auto &peer_in_anchor : output_anchor->GetPeerInDataAnchors()) {
      GE_ASSERT_NOTNULL(peer_in_anchor);
      auto load_node = dynamic_cast<ge::AscNode *>(peer_in_anchor->GetOwnerNodeBarePtr());
      GE_ASSERT_NOTNULL(load_node);
      size_t index;
      if (is_first_dim_concat) {
        GE_ASSERT_TRUE(concat_dim < load_node->attr.sched.axis.size());
        const auto &axis_id = load_node->attr.sched.axis[concat_dim];
        if (axis_id_to_index.find(axis_id) == axis_id_to_index.cend()) {
          axis_id_to_index[axis_id] = idx_gen++;
        }
        index = axis_id_to_index[axis_id];
      } else {
        index = idx_gen++;
      }
      index_to_peer_in_anchors[index].push_back(peer_in_anchor);
    }

    if (index_to_peer_in_anchors.size() <= 1UL) {
      continue;
    }

    // 从第二组开始拆data
    auto it = std::next(index_to_peer_in_anchors.begin());
    for (; it != index_to_peer_in_anchors.end(); ++it) {
      std::string node_name = node->GetName() + std::string("_") + std::to_string(it->first);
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
}  // namespace optimize

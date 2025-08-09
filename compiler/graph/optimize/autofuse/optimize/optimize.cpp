/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "optimize.h"
#include <queue>
#include "attr_utils.h"

#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascir_utils.h"
#include "autoschedule/autoschedule.h"
#include "fused_graph/fused_graph_unfolder.h"
#include "fused_graph/fused_graph_modifier.h"
#include "graph_utils.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "task_generator/schedule_task_generator.h"
#include "autofuse/utils/autofuse_attrs.h"
#include "buf_que_allocator.h"
#include "ascgraph_info_complete.h"
#include "schedule_utils.h"
#include "common_utils.h"
#include "node_utils.h"
#include "util/mem_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

using namespace ascir;
using namespace optimize;
using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
const char *const kAttrAscGraph = "ascgraph";
constexpr int64_t kInvalidNodeId = -1;
struct ExpressionStaticCheckEq {
  // cooncat子图表达式可能不一致, 依赖guard
  bool operator()(const ge::Expression &lhs, const ge::Expression &rhs) const {
    return ge::SymbolicUtils::StaticCheckEq(lhs, rhs) == ge::TriBool::kTrue;
  }
};
using ConcatDimAxisMap = std::unordered_map<ge::Expression, ge::AxisId, ge::ExpressionHash, ExpressionStaticCheckEq>;

struct ScalarInputSupportInfo {
  std::vector<int32_t> ir_indices;   // ir定义中支持scalar输入的索引
  std::vector<int32_t> api_indices;  // api定义中实际支持scalar输入的索引
  // 如果ir定义中支持的scalar输入不在实际支持的范围中，是否支持与第2个输入交换顺序，针对add/mul/max/min/eq/ne，其他场景暂不支持调换
  bool swap_with_2nd_input = false;
};
const std::map<std::string, ScalarInputSupportInfo> kApiScalarInputSupportMap = {
    {Add::Type, {{0, 1}, {1}, true}},         // API只支持索引1是scalar，调换两个输入不影响结果
    {Mul::Type, {{0, 1}, {1}, true}},         // API只支持索引1是scalar，调换两个输入不影响结果
    {Maximum::Type, {{0, 1}, {1}, true}},     // API只支持索引1是scalar，调换两个输入不影响结果
    {Minimum::Type, {{0, 1}, {1}, true}},     // API只支持索引1是scalar，调换两个输入不影响结果
    {Ge::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Eq::Type, {{0, 1}, {1}, true}},          // API只支持索引1是scalar，调换两个输入不影响结果
    {Ne::Type, {{0, 1}, {1}, true}},          // API只支持索引1是scalar，调换两个输入不影响结果
    {Gt::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Le::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Lt::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Sub::Type, {{0, 1}, {0, 1}, false}},     // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Div::Type, {{0, 1}, {0, 1}, false}},     // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {TrueDiv::Type, {{0, 1}, {0, 1}, false}}, // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {LogicalAnd::Type, {{0, 1}, {1}, true}},  // API只支持索引1是scalar，调换两个输入不影响结果
    {LogicalOr::Type, {{0, 1}, {1}, true}},   // API只支持索引1是scalar，调换两个输入不影响结果
    {ClipByValue::Type, {{0, 1, 2}, {0, 1, 2}, false}},
    {Pow::Type, {{0, 1}, {0, 1}, false}},     // API同时支持索引0和1是scalar，不支持调换顺序
    {Where::Type, {{1, 2}, {1, 2}, false}},   // API同时支持索引1和2是scalar，不支持调换顺序
    {Select::Type, {{1, 2}, {1, 2}, false}},  // API同时支持索引1和2是scalar，不支持调换顺序
};

bool IsAxisContinuous(const ge::AscGraph &graph, const int64_t pre_id_idx, const int64_t post_id_idx) {
  for (auto node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    auto pre_id = node->attr.sched.axis[pre_id_idx];
    auto post_id = node->attr.sched.axis[post_id_idx];
    for (auto &out_tensor : node->outputs()) {
      auto pre_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), pre_id);
      auto post_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), post_id);
      if ((pre_iter == out_tensor->attr.axis.end()) || (post_iter == out_tensor->attr.axis.end())) {
        return false;
      }
      auto pre_idx = std::distance(out_tensor->attr.axis.begin(), pre_iter);
      auto post_idx = std::distance(out_tensor->attr.axis.begin(), post_iter);
      auto post_stride = out_tensor->attr.strides[post_idx] * out_tensor->attr.repeats[post_idx];
      if ((pre_idx + 1 != post_idx) ||
          (ge::SymbolicUtils::StaticCheckEq(out_tensor->attr.strides[pre_idx], post_stride) != ge::TriBool::kTrue)) {
        return false;
      }
    }
  }
  return true;
}

std::vector<std::vector<int64_t>> MergeContinuousPairs(const std::vector<std::pair<int64_t, int64_t>> &potential_axis) {
  std::vector<std::vector<int64_t>> continuous_ids;
  if (potential_axis.empty()) {
    return continuous_ids;
  }

  std::vector<int64_t> current_chain;
  current_chain.push_back(potential_axis[0].first);
  current_chain.push_back(potential_axis[0].second);

  for (size_t i = 1UL; i < potential_axis.size(); ++i) {
    const auto &cur_pair = potential_axis[i];
    if (current_chain.back() == cur_pair.first) {
      current_chain.push_back(cur_pair.second);
    } else {
      continuous_ids.push_back(current_chain);
      current_chain.clear();
      current_chain.push_back(cur_pair.first);
      current_chain.push_back(cur_pair.second);
    }
  }
  continuous_ids.push_back(current_chain);

  return continuous_ids;
}

Status StoreLoadCancellation(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Store>(node)) {
      continue;
    }
    GE_ASSERT_TRUE(node->GetOutDataNodesSize() == 1U, "There shouldn't be multiple outputs for the node [%s].",
                   node->GetNamePtr());
    auto store_out = node->GetOutDataNodes().at(0UL);
    GE_CHECK_NOTNULL(store_out);
    if (!IsOps<Load>(store_out)) {
      continue;
    }
    auto in_anchor = node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(in_anchor);
    auto src_anchor = in_anchor->GetPeerOutAnchor();
    GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_anchor, in_anchor));
    auto store_out_anchor = store_out->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(store_out_anchor);
    for (auto &dst_anchor : store_out_anchor->GetPeerInDataAnchors()) {
      GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(store_out_anchor, dst_anchor),
                        "Failed to remove edge between load and load's output node");
      GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(src_anchor, dst_anchor),
                        "Failed to add edge between store's input node and load's output node.");
    }
    auto owner_compute_graph = node->GetOwnerComputeGraph();
    GE_ASSERT_NOTNULL(owner_compute_graph);
    GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(node), "Failed to remove node [%s] from graph [%s].",
                      node->GetNamePtr(), owner_compute_graph->GetName().c_str());
    GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(store_out), "Failed to remove node [%s] from graph [%s].",
                      store_out->GetNamePtr(), owner_compute_graph->GetName().c_str());
  }
  return ge::SUCCESS;
}

Status BroadcastConstToStore(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Store>(node) || !ge::ascir::AscTensorUtils::IsConstTensor(node->inputs[0])) {
      continue;
    }
    const auto const_node = ge::ascir::AscTensorUtils::GetOwner(node->inputs[0]);
    if (const_node == nullptr) {
      continue;
    }
    const std::string node_name = "scalar_broadcast_" + node->GetName();
    Broadcast scalar_broadcast(node_name.c_str());

    ge::AscNodePtr broadcast_node = owner_graph.AddNode(scalar_broadcast);
    GE_ASSERT_NOTNULL(broadcast_node);
    ge::GraphUtils::RemoveEdge(const_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(broadcast_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), broadcast_node->GetInDataAnchor(0));
    scalar_broadcast.attr.sched = node->attr.sched;
    scalar_broadcast.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
    scalar_broadcast.attr.api.type = ge::ApiType::kAPITypeCompute;
    scalar_broadcast.y.dtype = static_cast<ge::DataType>(node->inputs[0].attr.dtype);
    *scalar_broadcast.y.axis = node->outputs[0].attr.axis;
    *scalar_broadcast.y.repeats = node->outputs[0].attr.repeats;
    *scalar_broadcast.y.strides = node->outputs[0].attr.strides;
  }
  return ge::SUCCESS;
}

Status ScalarTo1DTensor(ascir::ImplGraph &owner_graph) {
  bool need_trans{false};
  for (auto node : owner_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node) && node->attr.sched.axis.empty()) {
      need_trans = true;
      break;
    }
  }
  if (!need_trans) {
    return ge::SUCCESS;
  }

  auto const_axis = owner_graph.CreateAxis("axis_1d", ge::ops::One);
  for (auto node : owner_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node) && node->attr.sched.axis.empty()) {
      node->attr.sched.axis = {const_axis.id};
      for (auto output_attr : node->outputs()) {
        if (output_attr->attr.axis.empty()) {
          output_attr->attr.axis = {const_axis.id};
          output_attr->attr.repeats = {ge::ops::One};
          output_attr->attr.strides = {ge::ops::One};
        }
      }
    }
  }
  return ge::SUCCESS;
}

Status SetAxisInfoForScalar(ascir::ImplGraph &owner_graph) {
  auto all_axis = owner_graph.GetAllAxis();
  std::vector<int64_t> axis_ids;
  axis_ids.reserve(all_axis.size());
  for (auto &axis : all_axis) {
    axis_ids.emplace_back(axis->id);
  }
  std::vector<ge::Expression> repeat_stride(all_axis.size(), ge::sym::kSymbolOne);
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Scalar>(node)) {
      continue;
    }
    node->attr.sched.axis = axis_ids;
    for (auto output_attr : node->outputs()) {
      output_attr->attr.axis = axis_ids;
      output_attr->attr.repeats = repeat_stride;
      output_attr->attr.strides = repeat_stride;
    }
  }
  return ge::SUCCESS;
}

bool FindContinuesBroadcastNode(const ascir::NodeView &node, std::vector<ge::AscNodePtr> &continues_brc_nodes) {
  auto brc_node = node;
  continues_brc_nodes.push_back(node);
  while (brc_node != nullptr) {
    ge::AscNodePtr next_brc_node;
    GE_ASSERT_TRUE(brc_node->GetInDataNodesSize() == 1UL, "Brc[%s] input size != 1", brc_node->GetNamePtr());
    GE_ASSERT_TRUE(brc_node->GetOutDataNodesSize() > 0UL, "Brc[%s] has not output.", brc_node->GetNamePtr());
    GE_ASSERT_NOTNULL(brc_node->GetOutDataNodes().at(0UL));
    next_brc_node = std::dynamic_pointer_cast<ge::AscNode>(brc_node->GetOutDataNodes().at(0UL));
    GE_ASSERT_NOTNULL(next_brc_node);
    // 如果下一个节点是brc，则本节点输出引用只能是1个；否则，本节点可以接多个引用。
    if (!IsOps<Broadcast>(next_brc_node) || brc_node->GetOutDataNodesSize() != 1UL) {
      GELOGD("Next node of Broadcast is %s[%s], stop find.", next_brc_node->GetTypePtr(), next_brc_node->GetNamePtr());
      break;
    }
    continues_brc_nodes.push_back(next_brc_node);
    brc_node = next_brc_node;
  }
  return true;
}

Status IsNextNodeSupportScalarInput(const ascir::NodeView &brc_node, bool &is_supported) {
  is_supported = false;
  if (!IsOps<Broadcast>(brc_node)) {
    return ge::SUCCESS;
  }

  for (const auto &out_anchor : brc_node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    for (const auto &next_in_anchor : out_anchor->GetPeerInDataAnchorsPtr()) {
      GE_CHECK_NOTNULL(next_in_anchor);
      const auto &next_node = std::dynamic_pointer_cast<ge::AscNode>(next_in_anchor->GetOwnerNode());
      GE_CHECK_NOTNULL(next_node);
      // step1: 判断节点在IR定义的时候是否支持scalar输入
      const auto it = kApiScalarInputSupportMap.find(next_node->GetType());
      if (it == kApiScalarInputSupportMap.end()) {
        GELOGD("Next node %s[%s] is not support scalar input.", next_node->GetTypePtr(), next_node->GetNamePtr());
        return ge::SUCCESS;
      }
      // 2025-06-11 针对Gt+Int32场景，拦截Scalar支持，因为在B4上性能劣化，待后续通用优化后再放开。
      // 后续优化逻辑点：codegen支持广义broadcast inline，将scalar广播成1个block的动作提到api外部，可以减少计算，优化流水。
      if (IsOps<Gt>(next_node) && next_node->inputs[0].attr.dtype == ge::DT_INT32) {
        GELOGD("Next node is Gt[%s]+int32, not support scalar input.", next_node->GetNamePtr());
        return ge::SUCCESS;
      }
      // step2: 判断在IR定义中，该node当前输入是否支持scalar
      const auto &suppt_info = it->second;
      const auto idx = next_in_anchor->GetIdx();
      if (std::find(suppt_info.ir_indices.begin(), suppt_info.ir_indices.end(), idx) == suppt_info.ir_indices.end()) {
        GELOGD("The input index %d of %s[%s] is not support scalar.", idx, next_node->GetTypePtr(),
               next_node->GetNamePtr());
        return ge::SUCCESS;
      }
      // step3: 判断后端api的当前输入是否支持scalar，如果不支持，跳转step4
      if (std::find(suppt_info.api_indices.begin(), suppt_info.api_indices.end(), idx) !=
          suppt_info.api_indices.end()) {
        continue;
      }
      // step4: 如果可以交换顺序，并且要交换的输入是scalar，也不可以支持
      constexpr int32_t swap_input_index = 1;
      if (suppt_info.swap_with_2nd_input && next_node->inputs.Size() > swap_input_index &&
          ScheduleUtils::IsScalarInput(next_node->inputs[swap_input_index].attr.repeats)) {
        GELOGD("The input index 1 of %s[%s] is already scalar, not support swap with %d.", next_node->GetTypePtr(),
               next_node->GetNamePtr(), idx);
        return ge::SUCCESS;
      }
      // step5: 如果可以交换顺序，且api只支持1个scalar输入，则不允许所有输入中存在相同节点的情况。
      if (suppt_info.swap_with_2nd_input && suppt_info.api_indices.size() == 1UL &&
          ScheduleUtils::HasSameInput(next_node)) {
        GELOGD("Node %s(%s) has same input, not support.", next_node->GetTypePtr(), next_node->GetNamePtr());
        return ge::SUCCESS;
      }
      // step6: 交换两个输入
      GE_ASSERT_SUCCESS(ScheduleUtils::SwapInputIndex(next_node, idx, swap_input_index));
    }
  }
  // 所有输入都支持scalar输入，才算支持
  is_supported = true;
  return ge::SUCCESS;
}

Status ScalarBroadcastOptimization(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GELOGD("Check node : %s %s, out size: %d, in size: %d", node->GetTypePtr(), node->GetNamePtr(),
           node->GetOutDataNodesSize(), node->GetInDataNodesSize());
    if (!IsOps<Broadcast>(node) || !ScheduleUtils::IsScalarBroadcastNode(node)) {
      continue;
    }
    GELOGD("Find scalar Broadcast node [%s], start to check", node->GetNamePtr());

    // Find more continuous Broadcast nodes.
    std::vector<ge::AscNodePtr> continues_brc_nodes;
    if (!FindContinuesBroadcastNode(node, continues_brc_nodes) || continues_brc_nodes.empty()) {
      continues_brc_nodes.clear();
      continue;
    }
    const auto &last_brc_node = continues_brc_nodes[continues_brc_nodes.size() - 1UL];

    // Determine whether the next node supports scalar input ?
    bool is_next_node_supported_scalar = false;
    GE_ASSERT_SUCCESS(IsNextNodeSupportScalarInput(last_brc_node, is_next_node_supported_scalar));
    if (!is_next_node_supported_scalar) {
      continues_brc_nodes.clear();
      continue;
    }

    // Relink first Broadcast input to last Broadcast input
    GE_CHECK_NOTNULL(node->GetInDataAnchor(0));
    auto pre_node_out_anchor = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(pre_node_out_anchor);
    for (const auto &out_anchor : last_brc_node->GetAllOutDataAnchors()) {
      GE_CHECK_NOTNULL(out_anchor);
      for (const auto &next_in_anchor : out_anchor->GetPeerInDataAnchors()) {
        GE_CHECK_NOTNULL(next_in_anchor);
        GE_CHECK_NOTNULL(next_in_anchor->GetOwnerNode());
        const auto &next_node = std::dynamic_pointer_cast<ge::AscNode>(next_in_anchor->GetOwnerNode());
        next_node->inputs[next_in_anchor->GetIdx()].attr = node->inputs[0].attr;
        GE_ASSERT_SUCCESS(ge::GraphUtils::ReplaceEdgeSrc(out_anchor, next_in_anchor, pre_node_out_anchor));
      }
    }

    // Remove all broadcast nodes.
    for (const auto &continues_brc_node : continues_brc_nodes) {
      GELOGD("Scalar Broadcast node [%s] can be optimized, remove it.", continues_brc_node->GetNamePtr());
      ge::NodeUtils::UnlinkAll(*continues_brc_node);
      GE_CHECK_NOTNULL(continues_brc_node->GetOwnerComputeGraph());
      ge::GraphUtils::RemoveNodeWithoutRelink(continues_brc_node->GetOwnerComputeGraph(), continues_brc_node);
    }
  }
  return ge::SUCCESS;
}

bool IsNodeNeedAxis(const ge::AscNode &node) {
  const static std::set<ge::ComputeType> no_axis_types{ ge::ComputeType::kComputeInvalid };
  return no_axis_types.count(node.attr.api.compute_type) == 0;
}

bool IsAllReduce(ge::AscNode &node) {
  std::vector<ascir::AxisId> axes;
  GE_CHK_STATUS_RET(ScheduleUtils::GetLoopAxis(node, axes), "Get loop axis failed.");
  std::vector<ascir::SizeExpr> src_strides;
  std::vector<ascir::SizeExpr> dst_strides = node.outputs[0].attr.strides;
  GE_CHK_STATUS_RET(ScheduleUtils::GetReduceInputStrides(node, src_strides), "Get loop strides failed.");
  GE_ASSERT_TRUE((src_strides.size() == node.outputs[0].attr.strides.size()),
                 "The output dim cnt [%zu] of reduce mismatch with input dim cnt [%zu].", dst_strides.size(),
                 src_strides.size());
  GE_ASSERT_TRUE((src_strides.size() == axes.size()),
                 "The input dim cnt [%zu] of reduce mismatch with input dim cnt [%zu].", src_strides.size(),
                 axes.size());
  std::vector<ascir::AxisId> reduce_axes;
  for (size_t i = 0; i < src_strides.size(); ++i) {
    if (ge::SymbolicUtils::StaticCheckEq( src_strides[i], dst_strides[i]) != ge::TriBool::kTrue &&
        ge::SymbolicUtils::StaticCheckEq(dst_strides[i], ge::sym::kSymbolZero) == ge::TriBool::kTrue) {
      reduce_axes.push_back(axes[i]);
    }
  }
  return reduce_axes.size() == axes.size();
}

Status ExpandDimsAtFirst(ascir::ImplGraph &owner_graph, const std::string &name, const ge::Expression &size) {
  const auto graph_attr = ge::AscGraphUtils::GetComputeGraph(owner_graph)->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  GELOGD("before: axes = %s", ScheduleUtils::AxesToString(graph_attr->axis).c_str());
  const auto src_axes = graph_attr->axis; // copy
  std::vector<ge::AxisPtr> new_axes;
  std::shared_ptr<ge::Axis> const_axis = ge::MakeShared<ge::Axis>();
  GE_CHECK_NOTNULL(const_axis, "create axis failed");
  const_axis->id = 0;
  const_axis->name = name;
  const_axis->type = ge::Axis::kAxisTypeOriginal;
  const_axis->size = size;
  new_axes.push_back(std::move(const_axis));
  for (const auto& src_axis : src_axes) {
    std::shared_ptr<ge::Axis> new_axis = ge::MakeShared<ge::Axis>();
    GE_CHECK_NOTNULL(new_axis, "create axis failed");
    new_axis->id = src_axis->id + 1;
    new_axis->name = src_axis->name;
    new_axis->type = src_axis->type;
    new_axis->size = src_axis->size;
    new_axes.push_back(std::move(new_axis));
  }
  graph_attr->axis = std::move(new_axes);
  GELOGD("after: axes = %s", ScheduleUtils::AxesToString(graph_attr->axis).c_str());
  return ge::SUCCESS;
}

Status ExpandDimsForAllReduce(ascir::ImplGraph &owner_graph) {
  std::vector<ascir::AxisId> old_axis_ids;
  std::vector<ascir::AxisId> new_axis_ids;
  for (auto node : owner_graph.GetAllNodes()) {
    if (node->attr.api.compute_type == ge::ComputeType::kComputeReduce) {
      if (!IsAllReduce(*node)) {
        continue;
      }
      GE_CHK_STATUS_RET(ExpandDimsAtFirst(owner_graph, "axis_1d", ge::ops::One), "Expand dims at first failed");
      old_axis_ids = node->attr.sched.axis;
      new_axis_ids.insert(new_axis_ids.end(), old_axis_ids.begin(), old_axis_ids.end());
      new_axis_ids.push_back(static_cast<int64_t>(new_axis_ids.size()));
      break;
    }
  }
  if (new_axis_ids.empty()) {
    return ge::SUCCESS;
  }
  GELOGD("Expand dims for all reduce graph:%s", owner_graph.GetName().c_str());
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsNodeNeedAxis(*node)) {
      continue;
    }
    auto cur_axis_ids = node->attr.sched.axis;
    GE_ASSERT_TRUE(!cur_axis_ids.empty() && cur_axis_ids == old_axis_ids,
      "Expand dims for all reduce failed node:%s, Axis id mismatches with reduce, cannot be modified.",
      node->GetName().c_str());
    node->attr.sched.axis = new_axis_ids;
    for (const auto output_attr : node->outputs()) {
      output_attr->attr.axis = new_axis_ids;
      GE_ASSERT_TRUE(output_attr->attr.strides.size() == old_axis_ids.size(),
        "Expand dims for all reduce failed node:%s, Strides mismatches with reduce, cannot be modified.",
        node->GetName().c_str());
      GE_ASSERT_TRUE(output_attr->attr.repeats.size() == old_axis_ids.size(),
        "Expand dims for all reduce failed node:%s, Repeats mismatches with reduce, cannot be modified.",
        node->GetName().c_str());
      if (ge::SymbolicUtils::StaticCheckEq(output_attr->attr.strides[0UL], ge::sym::kSymbolZero) == ge::TriBool::kTrue) {
        output_attr->attr.strides.insert(output_attr->attr.strides.begin(), ge::ops::One);
      }
      else {
        output_attr->attr.strides.insert(output_attr->attr.strides.begin(),
          ge::sym::Mul(output_attr->attr.repeats[0UL], output_attr->attr.strides[0UL]));
      }
      output_attr->attr.repeats.insert(output_attr->attr.repeats.begin(), ge::ops::One);
    }
  }
  return ge::SUCCESS;
}

std::unordered_set<size_t> IdentifyZeroStrideAxisIndices(const ascir::ImplGraph &owner_graph) {
  std::vector<bool> is_zero_stride_axis;
  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!ScheduleUtils::IsBuffer(node)) {
      is_zero_stride_axis.resize(node->attr.sched.axis.size(), true);
      break;
    }
  }

  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }

    const auto &loop_axes = node->attr.sched.axis;
    for (size_t loop_idx = 0UL; loop_idx < loop_axes.size(); ++loop_idx) {
      bool has_non_zero_stride = false;
      for (const auto &output : node->outputs()) {
        auto iter = std::find(output->attr.axis.begin(), output->attr.axis.end(), loop_axes[loop_idx]);
        GE_ASSERT_TRUE(iter != output->attr.axis.end());

        auto axis_index = static_cast<size_t>(std::distance(output->attr.axis.begin(), iter));
        GE_ASSERT_TRUE(axis_index < output->attr.strides.size(), "axis index [%zu] is out of range, max_size:[%zu].",
                       axis_index, output->attr.strides.size());

        if (ge::SymbolicUtils::StaticCheckEq(output->attr.strides[axis_index], ge::sym::kSymbolZero) !=
            ge::TriBool::kTrue ) {
          has_non_zero_stride = true;
          break;
        }
      }

      if (has_non_zero_stride) {
        is_zero_stride_axis[loop_idx] = false;
      }
    }
  }

  std::unordered_set<size_t> zero_stride_axis_indices;
  for (size_t i = 0UL; i < is_zero_stride_axis.size(); ++i) {
    if (is_zero_stride_axis[i]) {
      zero_stride_axis_indices.emplace(i);
    }
  }
  // 全0场景,不需要删除
  if (zero_stride_axis_indices.size() == is_zero_stride_axis.size()) {
    return {};
  }

  return zero_stride_axis_indices;
}

using PassFunc = std::function<int32_t(ascir::ImplGraph &owner_graph)>;

template <typename func = PassFunc, typename... PassFuncs>
Status RunPassImpl(ascir::ImplGraph &optimize_graph, PassFunc pass_func, PassFuncs... rest_func) {
  GE_CHK_STATUS_RET(pass_func(optimize_graph));
  if constexpr (sizeof...(rest_func) > 0) {
    return RunPassImpl(optimize_graph, rest_func...);
  }
  return ge::SUCCESS;
}

template <typename... PassFuncs>
Status RunPass(ascir::ImplGraph &optimize_graph, PassFuncs... funcs) {
  return RunPassImpl(optimize_graph, funcs...);
}

static void FindNotLoopAxis(const ascir::NodeView &node, ascir::ImplGraph &impl_graph,
                            std::vector<int64_t> &not_loop_axis, bool has_reduce, bool is_reduce_first_stage) {
  for (auto output : node->outputs()) {
    not_loop_axis.insert(not_loop_axis.end(), output->attr.vectorized_axis.begin(),
                         output->attr.vectorized_axis.end());
  }
  if (!has_reduce) {
    return;
  }
  ge::AxisPtr block_axis = nullptr;
  for (auto axis : impl_graph.GetAllAxis()) {
    if (axis != nullptr && axis->type == ascir::Axis::Type::kAxisTypeBlockOuter) {
      block_axis = axis;
      break;
    }
  }

  // find reduce axis of input
  for (auto input : node->inputs()) {
    for (size_t i = 0; i < input->attr.repeats.size(); i++) {
      if ((ge::SymbolicUtils::StaticCheckEq(input->attr.repeats[i], ge::sym::kSymbolOne) != ge::TriBool::kTrue) ||
          (ge::SymbolicUtils::StaticCheckEq(input->attr.strides[i], ge::sym::kSymbolZero) != ge::TriBool::kTrue)) {
        continue;
      }
      auto r = impl_graph.FindAxis(input->attr.axis[i]);
      if (r == nullptr) {
        continue;
      }
      if (is_reduce_first_stage) {
        if (block_axis != nullptr &&
            std::find(block_axis->from.begin(), block_axis->from.end(), r->id) != block_axis->from.end()) {
          continue;
        }
      } else {
        if (r->type == ascir::Axis::Type::kAxisTypeBlockOuter || r->type == ascir::Axis::Type::kAxisTypeBlockInner) {
          continue;
        }
      }
      not_loop_axis.push_back(input->attr.axis[i]);
    }
  }
}

static bool IsNotLoopAxis(ascir::ImplGraph& impl_graph, int64_t axis, std::vector<int64_t>& not_loop_axis) {
  if (std::find(not_loop_axis.begin(), not_loop_axis.end(), axis) != not_loop_axis.end()) {
    return true;
  }
  auto r = impl_graph.FindAxis(axis);
  if (r == nullptr) {
    return false;
  }
  if (r->from.empty()) {
    return false;
  }
  for (auto c : r->from) {
    if (!IsNotLoopAxis(impl_graph, c, not_loop_axis)) {
      return false;
    }
  }
  return true;
}

Status GetDirectFatherNode(const ge::AscGraph &impl_graph, std::map<int64_t, int64_t> &dir_father_nodes) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    for (const auto &out_node : node->GetOutAllNodes()) {
      GE_CHECK_NOTNULL(out_node);
      GE_CHECK_NOTNULL(out_node->GetOpDesc());
      // 若输出节点为store或output，则认为其父节点即自己，否则所有节点的公共父节点都会搜索到store->output节点，保证并查集能够搜索到两个节点的公共计算节点。
      if (ge::ops::IsOps<Store>(out_node) || ge::ops::IsOps<Output>(out_node)) {
        dir_father_nodes.insert(std::make_pair(node->GetOpDesc()->GetId(), node->GetOpDesc()->GetId()));
        continue;
      }
      dir_father_nodes.insert(std::make_pair(node->GetOpDesc()->GetId(), out_node->GetOpDesc()->GetId()));
    }
  }
  return ge::SUCCESS;
}

int64_t FindRoot(std::map<int64_t, int64_t> &dir_father_nodes, const int64_t node_id) {
  if (node_id == dir_father_nodes[node_id]) {
    return node_id;
  }
  return dir_father_nodes[node_id] = FindRoot(dir_father_nodes, dir_father_nodes[node_id]);
}

bool HasSameComputeNode(std::map<int64_t, int64_t> &dir_father_nodes, int64_t node0_id, int64_t node1_id) {
  node0_id = FindRoot(dir_father_nodes, node0_id);
  node1_id = FindRoot(dir_father_nodes, node1_id);
  return node0_id == node1_id;
}

Status GetMapFromQueId2LoadId(const ge::AscGraph &impl_graph,
                              std::map<int64_t, vector<int64_t>> &loads_with_same_queid) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (!ge::ops::IsOps<Load>(node)) {
      continue;
    }
    if (loads_with_same_queid.find(node->outputs[0].attr.que.id) != loads_with_same_queid.end()) {
      loads_with_same_queid[node->outputs[0].attr.que.id].emplace_back(node->GetOpDesc()->GetId());
      continue;
    }
    vector<int64_t> temp_load_ids = {node->GetOpDesc()->GetId()};
    loads_with_same_queid.insert(std::make_pair(node->outputs[0].attr.que.id, temp_load_ids));
  }
  return ge::SUCCESS;
}

Status SearchNodesNeedForward(const ge::AscGraph &impl_graph, std::map<int64_t, int64_t> &need_forward_nodes_id,
  int64_t &first_load_id) {
  std::map<int64_t, int64_t> dir_father_nodes; // 以节点id形式存储所有节点的直接父节点
  GE_ASSERT_SUCCESS(GetDirectFatherNode(impl_graph, dir_father_nodes));
  constexpr size_t load_thresh = 2UL; // 能够参与调序的load节点个数阈值
  size_t num_of_load_need_adjust = 0UL; // 用于记录需要调序的load节点个数，判断是否达到阈值
  size_t index_data_and_load = 0UL;
  std::map<int64_t, vector<int64_t>> loads_with_same_queid; // 获取TQue的共复用情况
  GE_ASSERT_SUCCESS(GetMapFromQueId2LoadId(impl_graph, loads_with_same_queid));
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (num_of_load_need_adjust >= load_thresh) {
      GELOGD("The num of loads need to be brought forward is %zu, which reaches threshold %zu.",
             num_of_load_need_adjust, load_thresh);
      break;
    }
    if (first_load_id == kInvalidNodeId && ge::ops::IsOps<Load>(node)) {
      first_load_id = node->GetOpDesc()->GetId();
      num_of_load_need_adjust++;
      continue;
    }
    // 记录需要调序的data和load节点：1. 非首load 2. 未被共复用 3. 和首load有公共计算节点
    if (first_load_id != kInvalidNodeId && ge::ops::IsOps<Load>(node) && node->GetOpDesc()->GetId() > first_load_id &&
        loads_with_same_queid[node->outputs[0].attr.que.id].size() == 1UL &&
        HasSameComputeNode(dir_father_nodes, node->GetOpDesc()->GetId(), first_load_id)) {
      for (const auto &in_node : node->GetInAllNodes()) {
        GE_CHECK_NOTNULL(in_node);
        GE_CHECK_NOTNULL(in_node->GetOpDesc());
        if (ge::ops::IsOps<Data>(in_node) && in_node->GetOpDesc()->GetId() > first_load_id) {
          GELOGD("Data node %s is after first load, needs to be advanced.", in_node->GetNamePtr());
          need_forward_nodes_id.insert(std::make_pair(in_node->GetOpDesc()->GetId(), index_data_and_load++));
        }
      }
      GELOGD("Node %s needs to be advanced.", node->GetNamePtr());
      need_forward_nodes_id.insert(std::make_pair(node->GetOpDesc()->GetId(), index_data_and_load++));
      num_of_load_need_adjust++;
    }
  }
  return ge::SUCCESS;
}

Status DoSeqAdjustment(const ge::AscGraph &impl_graph, const std::map<int64_t, int64_t> &need_forward_nodes_id,
  const int64_t &first_load_id) {
  const size_t need_forward_nodes_num = need_forward_nodes_id.size();
  if (need_forward_nodes_num <= 0UL || first_load_id == kInvalidNodeId) {
    return ge::SUCCESS;
  }
  int64_t start_index_other_nodes = first_load_id + static_cast<int64_t>(need_forward_nodes_num) + 1;
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (node->GetOpDesc()->GetId() <= first_load_id) {
      continue;
    }
    if (node->GetOpDesc()->GetId() > need_forward_nodes_id.rbegin()->first) {
      GELOGD("No need to adjust node after node %" PRId64 ".", need_forward_nodes_id.rbegin()->first);
      break;
    }
    if (need_forward_nodes_id.find(node->GetOpDesc()->GetId()) != need_forward_nodes_id.end()) {
      GELOGD("Move node with id %" PRId64 " and name %s forward.", node->GetOpDesc()->GetId(),
        node->GetNamePtr());
      node->GetOpDesc()->SetId(first_load_id + need_forward_nodes_id.at(node->GetOpDesc()->GetId()) + 1);
      continue;
    }
    node->GetOpDesc()->SetId(start_index_other_nodes++);
  }
  return ge::SUCCESS;
}
}  // namespace

Optimizer::Optimizer(const OptimizerOptions &options) : options_(options) {}

Status Optimizer::Optimize(const ge::ComputeGraphPtr &fused_graph,
                           ascir::FusedScheduledResult &fused_scheduled_result) {
  GELOGI("Fused graph optimize in, graph_name:[%s].", fused_graph->GetName().c_str());
  ascir::utils::DumpComputeGraph(fused_graph, "BaseFusedGraph");
  if (options_.graph_type == GraphType::kFusedAscBackend) {
    return OptimizeFusedAscBackend(fused_graph, fused_scheduled_result);
  }
  // deserialize ascgraph on ascgraph node
  std::map<ge::Node *, ge::AscGraph> asc_backend_to_ascgraph;
  SizeVarSet original_var_set;
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    GE_ASSERT_NOTNULL(node);
    if (node->GetType() == kAscGraphNodeType) {
      const std::string *serialized_ascgraph = ge::AttrUtils::GetStr(node->GetOpDescBarePtr(), kAttrAscGraph);
      GE_ASSERT_NOTNULL(serialized_ascgraph, "Failed to get serialized ascgraph attr from node:[%s].",
                        node->GetNamePtr());
      std::string graph_name = node->GetName() + "_ascgraph";
      ge::AscGraph ascgraph(graph_name.c_str());
      GE_CHK_STATUS_RET(ge::AscGraphUtils::DeserializeFromReadable(*serialized_ascgraph, ascgraph),
                        "DeserializeFromBinary failed, graph:[%s].", fused_graph->GetName().c_str());
      ScheduleUtils::SetAscGraphType(ascgraph, ge::AscGraphType::kImplGraph);
      GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(ascgraph), "CompleteApiInfo failed");
      AscGraphInfoComplete::AppendOriginalSizeVar(ascgraph, original_var_set);
      ascir::utils::DumpGraph(ascgraph, "AfterDeserialize");
      asc_backend_to_ascgraph.emplace(node, ascgraph);
    }
  }
  GE_ASSERT_TRUE(!asc_backend_to_ascgraph.empty(), "The fused graph [%s] is invalid, which has none AscBackend node.",
                 fused_graph->GetName().c_str());

  // If there is more than one Ascend backend on the fused graph, it is necessary to determine whether partial sub -
  // graphs can be merged based on the supported scenarios. If there are still more than one Ascend nodes after the
  // merging, it should be converted into multiple schedule groups.
  ge::AscGraph hint_graph(fused_graph->GetName().c_str());
  if (asc_backend_to_ascgraph.size() > 1UL) {
    GE_CHK_STATUS_RET(FusedGraphUnfolder::UnfoldFusedGraph(fused_graph, asc_backend_to_ascgraph, hint_graph),
                      "Failed to unfold graph[%s].", fused_graph->GetName().c_str());
  } else {
    hint_graph = asc_backend_to_ascgraph.begin()->second;
    // 单个concat子图需要特殊处理
    GE_ASSERT_SUCCESS(AdapterForSingleConcatGraph(hint_graph), "Modify single_concat graph failed.");
  }

  auto owner_graph = ge::AscGraphUtils::GetComputeGraph(hint_graph);
  GE_ASSERT_NOTNULL(owner_graph);
  owner_graph->SetName(ascgen_utils::GenValidName(fused_graph->GetName()));

  // 仅针对GE前端补充sizevar 后续改为通过scheduleresult传递，会删除该代码
  for (const auto &exp : original_var_set) {
    GE_ASSERT_GRAPH_SUCCESS(hint_graph.CreateSizeVar(exp));
  }
  GE_ASSERT_SUCCESS(Optimize(hint_graph, fused_scheduled_result), "optimize failed, graph:[%s].",
                    hint_graph.GetName().c_str());
  // modify origin var and fused_graph
  fused_scheduled_result.fused_graph_name = fused_graph->GetName().c_str();
  fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  return ge::SUCCESS;
}

Status Optimizer::OptimizeFusedAscBackend(const ge::ComputeGraphPtr &fused_graph,
                                          ascir::FusedScheduledResult &fused_scheduled_result) const {
  std::map<ge::Node *, ge::AscGraph> asc_backend_to_ascgraph;
  SizeVarSet original_var_set;
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    GE_ASSERT_NOTNULL(node);
    if (node->GetType() == kAscBackendType) {
      const auto fuse_attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      GE_ASSERT_NOTNULL(fuse_attr, "Node %s has no AutoFuseAttrs", node->GetName().c_str());
      auto fuse_asc_graph = fuse_attr->GetAscGraph();
      GE_ASSERT_NOTNULL(fuse_asc_graph, "Cannot get ascgraph from ascbc node:[%s].", node->GetNamePtr());
      ::ascir::utils::DumpGraph(*fuse_asc_graph, "BeforeOptimize");
      AscGraphInfoComplete::AppendOriginalSizeVar(*fuse_asc_graph, original_var_set);
      asc_backend_to_ascgraph.emplace(node, *fuse_asc_graph);
    }
  }
  GE_ASSERT_TRUE(!asc_backend_to_ascgraph.empty(), "The fused graph [%s] is invalid, which has none AscBackend node.",
                 fused_graph->GetName().c_str());

  GE_ASSERT_SUCCESS(FusedGraphModifier::SubgraphConnectionsToWorkspace(fused_graph, asc_backend_to_ascgraph),
                    "Failed to add workspace between ascgraphs.");
  fused_scheduled_result.fused_graph_name = fused_graph->GetName().c_str();

  for (auto &node : fused_graph->GetDirectNodePtr()) {
    if (node->GetType() == kAscBackendType) {
      auto it = asc_backend_to_ascgraph.find(node);
      GE_ASSERT_TRUE(it != asc_backend_to_ascgraph.end());
      std::vector<::ascir::ScheduledResult> sub_results;
      GE_ASSERT_SUCCESS(OptimizeForHintGraph(it->second, sub_results), "optimize failed, graph:[%s].",
                        it->second.GetName().c_str());
      fused_scheduled_result.node_idx_to_scheduled_results.emplace_back(std::move(sub_results));
    }
  }
  fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  GE_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(fused_scheduled_result));
  GELOGI("AllocBufQue end");
  for (auto &scheduled_results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (auto &result : scheduled_results) {
      GE_ASSERT_SUCCESS(FusedGraphModifier::ChangeStartingOutputToWorkspace(result.schedule_groups),
                        "Change starting output to workspace failed.");
    }
  }
  ascir::utils::DumpScheduleResult(fused_scheduled_result, "AfterOptimize");
  return ge::SUCCESS;
}

Status Optimizer::SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs,
                                 bool is_reduce_first_stage) const {
  (void)graph;
  for (auto &impl_graph : impl_graphs) {
    bool has_reduce = false;
    for (auto node : impl_graph.GetAllNodes()) {
      GE_ASSERT_NOTNULL(node);
      node->attr.sched.loop_axis = ge::kIdNone;
      if (node->attr.api.type != ge::ApiType::kAPITypeCompute) {
        continue;
      }
      if (ScheduleUtils::IsReduce(node)) {
        has_reduce = true;
      }
      auto axis = node->attr.sched.axis;
      std::vector<int64_t> not_loop_axis;
      FindNotLoopAxis(node, impl_graph, not_loop_axis, has_reduce, is_reduce_first_stage);
      for (auto& s : axis) {
        if (IsNotLoopAxis(impl_graph, s, not_loop_axis)) {
          s = ge::kIdNone;
          continue;
        }
      }

      auto it = std::find_if(axis.rbegin(), axis.rend(), [](const auto &val) { return val != ge::kIdNone; });
      if (it != axis.rend()) {
        node->attr.sched.loop_axis = *it;
      }
      GE_ASSERT_TRUE((node->attr.sched.loop_axis != ge::kIdNone), "Can not find loop axis for node: [%s].",
                     node->GetNamePtr());
    }
  }

  return ge::SUCCESS;
}

Status Optimizer::BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph) const {
  (void)graph;
  FusedScheduledResult fused_scheduled_result;
  fused_scheduled_result.node_idx_to_scheduled_results.resize(1UL);
  fused_scheduled_result.node_idx_to_scheduled_results[0UL].resize(1UL);
  fused_scheduled_result.node_idx_to_scheduled_results[0UL][0UL].schedule_groups.resize(1UL);
  fused_scheduled_result.node_idx_to_scheduled_results[0UL][0UL].schedule_groups[0].impl_graphs.emplace_back(
      impl_graph);
  GE_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(fused_scheduled_result), "AllocBufQue failed");
  return ge::SUCCESS;
}

Status Optimizer::BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const {
  for (auto &impl_graph : impl_graphs) {
    GE_CHK_STATUS_RET(this->BufQueAlloc(graph, impl_graph), "AllocBufQue failed");
  }
  return ge::SUCCESS;
}

Status Optimizer::GraphPass(ascir::ImplGraph &impl_graph) const {
  return RunPass(impl_graph, StoreLoadCancellation, BroadcastConstToStore, ScalarTo1DTensor, SetAxisInfoForScalar,
                 ScalarBroadcastOptimization, ExpandDimsForAllReduce);
}

Status Optimizer::GetNonContinuousAxisPairBySpecialRule(ascir::ImplGraph &impl_graph,
                                                        std::set<std::pair<int64_t, int64_t>> &non_continuous_pair) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsConcat(node)) {
      const std::vector<ge::Expression> &input_repeats = node->inputs[0].attr.repeats;
      const std::vector<ge::Expression> &output_repeats = node->outputs[0].attr.repeats;
      GE_ASSERT_TRUE((input_repeats.size() == output_repeats.size()),
                     "The output dim cnt [%zu] of concat mismatch with input dim cnt [%zu].", output_repeats.size(),
                     input_repeats.size());

      ge::Expression pre_size = ge::sym::kSymbolOne;
      uint32_t concat_dim{0U};
      for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
        if (ge::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != ge::TriBool::kTrue) {
          concat_dim = i;
          break;
        }
        pre_size = pre_size * input_repeats[i];
      }

      if ((concat_dim > 0U) &&
          (ge::SymbolicUtils::StaticCheckEq(pre_size, ge::sym::kSymbolOne) != ge::TriBool::kTrue )) {
        non_continuous_pair.emplace(concat_dim - 1, concat_dim);
      }
      continue;
    }

    if (ScheduleUtils::IsLoad(node)) {
      auto strides = node->outputs[0U].attr.strides;
      for (int64_t i = static_cast<int64_t>(strides.size() - 1); i >= 0; --i) {
        if (ge::SymbolicUtils::StaticCheckEq(strides[i], ge::sym::kSymbolZero) == ge::TriBool::kTrue) {
          continue;
        }
        if (ge::SymbolicUtils::StaticCheckEq(strides[i], ge::sym::kSymbolOne) == ge::TriBool::kTrue ) {
          break;
        } else {
          GELOGD("Node [%s] is last axis load, axis:[%ld].", node->GetNamePtr(), i);
          non_continuous_pair.emplace(i - 1, i);
          break;
        }
      }
      continue;
    }

    if (ScheduleUtils::IsGather(node)) {
      int64_t attr_axis = -1;
      ScheduleUtils::GetNodeIrAttrValue(node, "axis", attr_axis);
      // scalar == input[0].repeat.size() - 1 --> gather尾轴场景
      if (static_cast<size_t>(attr_axis) == node->inputs[0].attr.repeats.size() - 1 && attr_axis != 0) {
        non_continuous_pair.emplace(attr_axis - 1, attr_axis);
      }
      // scalar != input[0].repeat.size() - 1 --> gather非尾轴场景
      if (static_cast<size_t>(attr_axis) != node->inputs[0].attr.repeats.size() - 1) {
        auto indices = node->inputs[1].attr.repeats;
        attr_axis = attr_axis + indices.size() - 1;
        non_continuous_pair.emplace(attr_axis, attr_axis + 1);
      }
    }
  }
  return ge::SUCCESS;
}

Status Optimizer::RemoveAllZeroStrideLoopAxis(ascir::ImplGraph &owner_graph) {
  if (ScheduleUtils::HasComputeType(owner_graph, ge::ComputeType::kComputeGather)) {
    return ge::SUCCESS;
  }
  std::unordered_set<size_t> zero_stride_axis_indices = IdentifyZeroStrideAxisIndices(owner_graph);
  if (zero_stride_axis_indices.empty()) {
    return ge::SUCCESS;
  }

  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }

    std::vector<int64_t> valid_axis_ids;
    const auto &original_axis_ids = node->attr.sched.axis;
    for (size_t i = 0UL; i < original_axis_ids.size(); ++i) {
      if (zero_stride_axis_indices.count(i) == 0UL) {
        valid_axis_ids.push_back(original_axis_ids[i]);
      }
    }
    node->attr.sched.axis = valid_axis_ids;

    for (const auto &output : node->outputs()) {
      std::vector<int64_t> new_axis_ids;
      std::vector<ge::Expression> new_repeats;
      std::vector<ge::Expression> new_strides;

      for (size_t i = 0UL; i < output->attr.axis.size(); ++i) {
        auto axis_id = output->attr.axis[i];
        if (std::find(valid_axis_ids.begin(), valid_axis_ids.end(), axis_id) != valid_axis_ids.end()) {
          new_axis_ids.push_back(axis_id);
          GE_ASSERT_TRUE(i < output->attr.strides.size());
          GE_ASSERT_TRUE(i < output->attr.repeats.size());
          new_strides.push_back(output->attr.strides[i]);
          new_repeats.push_back(output->attr.repeats[i]);
        }
      }

      output->attr.axis = new_axis_ids;
      output->attr.strides = new_strides;
      output->attr.repeats = new_repeats;
    }
  }

  return ge::SUCCESS;
}

Status Optimizer::MergeContinuousAxis(ascir::ImplGraph &impl_graph) const {
  auto all_axis = impl_graph.GetAllAxis();
  if (all_axis.size() <= 1UL) {
    return ge::SUCCESS;
  }
  // concat等场景,会有多套轴, 只能先用循环轴的index来生成潜在连续组, 后续根据连续组会找到多个连续轴
  std::vector<std::pair<int64_t, int64_t>> potential_axis_idx;
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node)) {
      auto axis_ids = node->attr.sched.axis;
      potential_axis_idx.reserve(axis_ids.size() - 1);
      for (size_t i = 0UL; i < axis_ids.size() - 1; ++i) {
        potential_axis_idx.emplace_back(i, i + 1);
      }
      break;
    }
  }

  // 剔除根据规则产生的不连续轴(后续reduce和brc考虑放规则里, 减少全局判断耗时
  std::set<std::pair<int64_t, int64_t>> non_continuous_pair;
  GE_ASSERT_SUCCESS(GetNonContinuousAxisPairBySpecialRule(impl_graph, non_continuous_pair));
  potential_axis_idx.erase(
      std::remove_if(potential_axis_idx.begin(), potential_axis_idx.end(),
                     [&non_continuous_pair](const auto &pair) { return non_continuous_pair.count(pair) > 0; }),
      potential_axis_idx.end());

  // 剩下的根据全图repeat/stride判断是否连续
  for (auto it = potential_axis_idx.rbegin(); it != potential_axis_idx.rend();) {
    if (!IsAxisContinuous(impl_graph, it->first, it->second)) {
      auto normal_it = it.base();
      ++it;
      potential_axis_idx.erase(normal_it - 1);
    } else {
      ++it;
    }
  }
  // 现根据id合并pair
  std::vector<std::vector<int64_t>> merged_axis_indexes = MergeContinuousPairs(potential_axis_idx);
  std::map<std::vector<ge::AxisId>, ge::AxisId> from_id_to_merged_id;
  std::vector<ge::AxisPtr> new_merged_axes;
  // Do merge
  for (auto node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    std::vector<ge::AxisId> node_merged_id;
    for (const auto &from_idx : merged_axis_indexes) {
      std::vector<ge::AxisId> from_ids;
      for (const int64_t index : from_idx) {
        from_ids.emplace_back(node->attr.sched.axis[index]);
      }
      auto iter = from_id_to_merged_id.find(from_ids);
      if (iter == from_id_to_merged_id.end()) {
        auto merged_axis = impl_graph.MergeAxis(from_ids);
        new_merged_axes.push_back(merged_axis);
        node_merged_id.push_back(merged_axis->id);
        from_id_to_merged_id[from_ids] = merged_axis->id;
      } else {
        node_merged_id.push_back(iter->second);
      }
    }
    for (auto axis_id : node_merged_id) {
      GELOGD("Apply merged axis id [%ld] to node:[%s].", axis_id, node->GetNamePtr());
      GE_ASSERT_TRUE(impl_graph.ApplyMerge(node, axis_id), "Failed to apply merged axis id %ld to node:[%s].", axis_id,
                     node->GetNamePtr());
    }
  }

  // TTODO 需要考虑删轴等操作,后续优化
  int64_t attr_axis = -1;
  int64_t param_size = -1;
  bool has_gather = ScheduleUtils::GetGatherParams(impl_graph, attr_axis, param_size);
  if (!has_gather) {
    // 此处合轴后的轴可以认为是original的
    for (const auto &axis : new_merged_axes) {
      axis->type = ge::Axis::Type::kAxisTypeOriginal;
      axis->from.clear();
    }
    GE_ASSERT_SUCCESS(ScheduleUtils::RemoveUnusedAxes(impl_graph), "Failed to remove unused axes");
  }

  return ge::SUCCESS;
}

Status Optimizer::AdapterForSingleConcatGraph(ascir::ImplGraph &impl_graph) const {
  ConcatDimAxisMap repeat_to_axis_id;
  size_t concat_dim = 0UL;

  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!ge::ops::IsOps<ge::ascir_op::Concat>(node)) {
      continue;
    }
    auto loop_axis = impl_graph.GetAllAxis();
    GE_ASSERT_SUCCESS(ScheduleUtils::GetConcatDim(node, concat_dim));
    repeat_to_axis_id[node->outputs[0].attr.repeats[concat_dim]] = node->outputs[0].attr.axis[concat_dim];
    for (size_t i = 0UL; i < node->GetAllInDataAnchorsSize(); ++i) {
      auto load_node = std::dynamic_pointer_cast<ge::AscNode>(node->GetInDataNodes().at(i));
      GE_CHECK_NOTNULL(load_node);
      auto cur_repeat = load_node->outputs[0].attr.repeats[concat_dim];
      if (repeat_to_axis_id.find(cur_repeat) == repeat_to_axis_id.end()) {
        auto new_axis = impl_graph.CreateAxis(loop_axis[concat_dim]->name + "_" + std::to_string(i), cur_repeat);
        repeat_to_axis_id[cur_repeat] = new_axis.id;
        GELOGD("Create axis [%s, %ld] for input repeat=[%s].", new_axis.name.c_str(), new_axis.id,
               ge::SymbolicUtils::ToString(cur_repeat).c_str());
      }
      load_node->attr.sched.axis[concat_dim] = repeat_to_axis_id[cur_repeat];
      load_node->outputs[0].attr.axis[concat_dim] = repeat_to_axis_id[cur_repeat];
    }
    break;
  }
  return ge::SUCCESS;
}

Status Optimizer::OptimizeForHintGraph(ge::AscGraph &hint_graph,
                                       std::vector<ascir::ScheduledResult> &scheduled_results) const {
  ScheduleUtils::NormalizeAxisIds(hint_graph);
  ScheduleUtils::SetAscGraphType(hint_graph, ge::AscGraphType::kImplGraph);
  ascir::utils::DumpPyCode(hint_graph);
  // 对dtype和stride的推导要放在原图上
  // 这样原图自身才是dtype和stride连续的
  // 这一步本身不是优化而是图的完整性准备。
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(hint_graph), "CompleteApiInfo failed");
  ascir::ImplGraph optimize_graph(hint_graph.GetName().c_str());
  GE_ASSERT_TRUE(optimize_graph.CopyFrom(hint_graph));
  GE_CHK_STATUS_RET(GraphPass(optimize_graph), "Run graph passes failed");
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(optimize_graph), "CompleteApiInfo failed");
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(optimize_graph));
  utils::DumpGraph(optimize_graph, "AfterGraphPass");
  // 这里concat已经打破了一套轴的约束
  GE_ASSERT_SUCCESS(RemoveAllZeroStrideLoopAxis(optimize_graph), "Remove All zero stride axis failed.");
  GE_ASSERT_SUCCESS(MergeContinuousAxis(optimize_graph), "Merge continuous axes failed.");
  ascir::utils::DumpGraph(optimize_graph, "AfterMergeAxis");

  std::vector<ScheduleTask> schedule_tasks;
  GE_CHK_STATUS_RET(ScheduleTaskGenerator::GenerateTasks(optimize_graph, schedule_tasks, options_),
                    "Generate tasks failed");
  for (size_t i = 0U; i < schedule_tasks.size(); ++i) {
    GE_CHK_STATUS_RET(AutoScheduler(hint_graph, schedule_tasks[i], scheduled_results), "AutoScheduler task[%zu] failed",
                      i);
    GELOGI("AutoScheduler task[%zu] end", i);
  }
  return ge::SUCCESS;
}

/**
 * 用于调整load执行顺序，具体步骤如下：
 * 1. 获取节点之间的连边关系
 * 2. 按序遍历所有节点，从第二个load开始，先判断其是否存在内存共复用，若存在则跳过；
 *    若不存在则采用并查集判定其与首load是否具有公共计算节点，若有则前移；若无则不作处理；
 *    直到达到最大可调序load个数或遍历结束即退出
 * 3. 对load前移后的图进行reorder
 * @param impl_graph
 * @return
 */
Status Optimizer::LoadOpSeqAdjust(const ge::AscGraph &impl_graph) {
  std::map<int64_t, int64_t> need_forward_nodes_id;
  int64_t first_load_id = kInvalidNodeId;
  GE_ASSERT_SUCCESS(SearchNodesNeedForward(impl_graph, need_forward_nodes_id, first_load_id));
  GE_ASSERT_SUCCESS(DoSeqAdjustment(impl_graph, need_forward_nodes_id, first_load_id));
  const auto &compute_graph = ge::AscGraphUtils::GetComputeGraph(impl_graph);
  GE_ASSERT_NOTNULL(compute_graph);
  compute_graph->ReorderByNodeId();
  return ge::SUCCESS;
}

Status Optimizer::Optimize(ge::AscGraph &hint_graph, FusedScheduledResult &fused_scheduled_result) {
  ascir::utils::DumpGraph(hint_graph, "BeforeOptimize");
  fused_scheduled_result.node_idx_to_scheduled_results.resize(1UL);
  GE_ASSERT_SUCCESS(OptimizeForHintGraph(hint_graph, fused_scheduled_result.node_idx_to_scheduled_results[0UL]),
                    "Failed to optimize for graph:[%s].", hint_graph.GetName().c_str());
  SizeVarSet original_var_set;
  AscGraphInfoComplete::AppendOriginalSizeVar(hint_graph, original_var_set);
  // 内存分配
  GE_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(fused_scheduled_result));
  if (options_.graph_type == GraphType::kAscGraph) {
    fused_scheduled_result.fused_graph_name = hint_graph.GetName().c_str();
    fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  }
  GELOGI("AllocBufQue end");
  TryEnableGroupParallel(fused_scheduled_result);
  ExecSeqAdvancedOfLoad(fused_scheduled_result);
  ascir::utils::DumpScheduleResult(fused_scheduled_result, "AfterOptimize");
  return ge::SUCCESS;
}

// Reduce 多核切R轴场景，是否第一阶段
bool Optimizer::IsReduceFirstStage(size_t index, ScheduleTask &schedule_task) const {
  if (schedule_task.reduce_type != ReduceTemplateType::kRCore) {
    return false;
  }
  auto iter = schedule_task.groups_relations_in.find(index);
  if (iter != schedule_task.groups_relations_in.end()) {
    return true;
  }
  return false;
}

void Optimizer::RefreshGroupRelation(size_t index, std::map<std::string, ge::Expression> &var_relations,
                                     ScheduleTask &schedule_task, ScheduledResult &schedule_result) const {
  auto iter = schedule_task.groups_relations_in.find(index);
  if (iter == schedule_task.groups_relations_in.end()) {
    return;
  }
  for (auto dst : iter->second) {
    schedule_result.var_relations[dst][index] = var_relations;
  }
}

Status Optimizer::AutoScheduler(HintGraph &hint_graph, ScheduleTask &schedule_task,
                                std::vector<ascir::ScheduledResult> &scheduled_results) const {
  size_t index = 0;
  std::vector<ascir::ScheduledResult> scheduled_results_cur;
  ::ascir::ScheduledResult schedule_result;
  schedule_result.score_func = schedule_task.score_func.c_str();
  schedule_result.is_reduce_mem_reuse = schedule_task.reduce_type == ReduceTemplateType::kAllLoad;
  scheduled_results_cur.emplace_back(schedule_result);
  for (auto &grouped_graph : schedule_task.grouped_graphs) {
    GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(grouped_graph), "CompleteApiInfo failed");
    ascir::utils::DumpGraph(grouped_graph, "BeforeAutoSchedule");
    GELOGI("AutoScheduler start: %s", grouped_graph.GetName().c_str());
    bool is_reduce_first_stage = IsReduceFirstStage(index, schedule_task);
    std::vector<ge::AscGraph> impl_graphs;
    auto scheduler = autoschedule::AutoSchedule(grouped_graph, impl_graphs, is_reduce_first_stage, schedule_task.reduce_type);
    GE_CHK_STATUS_RET(scheduler.DoAutoSchedule(), "Failed to do schedule, graph:[%s].",
                      grouped_graph.GetName().c_str());
    GELOGI("AutoScheduler end: %s, number of tiling cases = %zu", grouped_graph.GetName().c_str(),
           impl_graphs.size());
    GE_CHK_STATUS_RET(SelectLoopAxis(hint_graph, impl_graphs, is_reduce_first_stage));
    GELOGI("SelectLoopAxis end: %s", grouped_graph.GetName().c_str());
    if (is_reduce_first_stage) {
      std::vector<ascir::ScheduledResult> scheduled_results_tmp;
      for (size_t i = 0; i < impl_graphs.size(); i++) {
        ScheduleGroup schedule_group{{impl_graphs[i]}};
        for (auto &d : scheduled_results_cur) {
          d.schedule_groups.emplace_back(schedule_group);
          RefreshGroupRelation(index, scheduler.var_relations_[i], schedule_task, d);
          scheduled_results_tmp.emplace_back(d);
          d.schedule_groups.pop_back();
        }
      }
      scheduled_results_tmp.swap(scheduled_results_cur);
    } else {
      ScheduleGroup schedule_group{impl_graphs};
      std::for_each(scheduled_results_cur.begin(), scheduled_results_cur.end(),
          [&schedule_group](ascir::ScheduledResult &res) { res.schedule_groups.emplace_back(schedule_group); });
    }
    index++;
  }
  scheduled_results.insert(scheduled_results.end(), scheduled_results_cur.begin(), scheduled_results_cur.end());
  return ge::SUCCESS;
}

void Optimizer::TryEnableGroupParallel(FusedScheduledResult &fused_scheduled_result) {
  if (fused_scheduled_result.node_idx_to_scheduled_results.size() == 1UL) {
    for (auto &schedule_result : fused_scheduled_result.node_idx_to_scheduled_results.front()) {
      schedule_result.enable_group_parallel =
          schedule_result.schedule_groups.size() > 1UL && schedule_result.var_relations.empty();
    }
  }
}

void Optimizer::ExecSeqAdvancedOfLoad(const FusedScheduledResult &fused_scheduled_result) {
  for (auto &scheduled_results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (auto &schedule_result : scheduled_results) {
      for (auto &schedule_group : schedule_result.schedule_groups) {
        for (auto &impl_graph : schedule_group.impl_graphs) {
          LoadOpSeqAdjust(impl_graph);
        }
      }
    }
  }
}
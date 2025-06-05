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
#include <optional>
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

using namespace ascir;
using namespace optimize;
using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
const char *const kAttrAscGraph = "ascgraph";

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
    {Sub::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Div::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {TrueDiv::Type, {{1}, {1}, false}},            // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {LogicalAnd::Type, {{0, 1}, {1}, true}},       // API只支持索引1是scalar，调换两个输入不影响结果
    {LogicalOr::Type, {{0, 1}, {1}, true}},        // API只支持索引1是scalar，调换两个输入不影响结果
    {ClipByValue::Type, {{0, 1, 2}, {0, 1, 2}, false}},
    {Pow::Type, {{1, 2}, {1, 2}, false}},     // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Where::Type, {{1, 2}, {1, 2}, false}},   // API同时支持索引1和2是scalar
    {Select::Type, {{1, 2}, {1, 2}, false}},  // API同时支持索引1和2是scalar
};

bool IsAxisContinuous(const ge::AscGraph &graph, const int64_t pre_id, const int64_t post_id) {
  for (auto node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto &out_tensor : node->outputs()) {
      auto pre_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), pre_id);
      auto post_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), post_id);
      if ((pre_iter == out_tensor->attr.axis.end()) || (post_iter == out_tensor->attr.axis.end())) {
        return false;
      }
      auto pre_idx = std::distance(out_tensor->attr.axis.begin(), pre_iter);
      auto post_idx = std::distance(out_tensor->attr.axis.begin(), post_iter);
      if ((pre_idx + 1 != post_idx) || (out_tensor->attr.strides[pre_idx] !=
                                        out_tensor->attr.strides[post_idx] * out_tensor->attr.repeats[post_idx])) {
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

Status SplitMultiOutputsData(ascir::ImplGraph &owner_graph) {
  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!IsOps<Data>(node) || node->GetOutDataNodesSize() <= 1UL) {
      continue;
    }
    auto output_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(output_anchor);
    auto peer_in_anchors = output_anchor->GetPeerInDataAnchors();
    for (size_t i = 1UL; i < peer_in_anchors.size(); ++i) {
      const auto &peer_in_anchor = peer_in_anchors.at(i);
      GE_ASSERT_NOTNULL(peer_in_anchor);
      std::string node_name = node->GetName() + std::string("_") + std::to_string(i);
      ge::ascir_op::Data data(node_name.c_str());
      auto data_node = owner_graph.AddNode(data);
      GE_ASSERT_NOTNULL(data_node);
      data_node->attr = node->attr;
      data_node->outputs[0].attr = node->outputs[0].attr;
      auto new_out_anchor = data_node->GetOutDataAnchor(0);
      GE_ASSERT_NOTNULL(new_out_anchor);
      GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(output_anchor, peer_in_anchor));
      GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(new_out_anchor, peer_in_anchor));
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

/**
 *  brc_node(Broadcast)   input.repeats=(1,1,1), output.repeats=(1,1,3)
 *    |
 *  next_brc_node(Broadcast)  input.repeats=(1,1,3), output.repeats=(1,2,3)
 *
 *  brc_node_input_repeats = brc_node.input.repeats=(1,1,1)
 *  next_node_output_repeats = next_brc_node.output.repeats=(1,2,3)
 *
 *  The index of 1 and 2 are broadcast axes, this is continuous.
 */
Status IsContinuousBroadcastNode(const ge::AscNodePtr &brc_node, bool &is_find, ge::AscNodePtr &next_brc_node) {
  is_find = false;
  if (brc_node->GetOutDataNodesSize() != 1U || brc_node->GetInDataNodesSize() != 1UL) {
    GELOGD("Broadcast [%s] optimize only support 1 input and output, actually [%zu] and [%zu].", brc_node->GetNamePtr(),
           brc_node->GetInNodesSize(), brc_node->GetOutNodesSize());
    return ge::SUCCESS;
  }
  auto &brc_node_input_repeats = brc_node->inputs[0].attr.repeats;
  auto out_node = brc_node->GetOutDataNodes().at(0UL);
  GE_ASSERT_NOTNULL(out_node);
  if (!IsOps<Broadcast>(out_node) || brc_node_input_repeats.empty()) {
    GELOGD("The repeats size of Broadcast's input is %zu, next node is %s[%s]", brc_node_input_repeats.size(),
           out_node->GetTypePtr(), out_node->GetNamePtr());
    return ge::SUCCESS;
  }
  next_brc_node = std::dynamic_pointer_cast<ge::AscNode>(out_node);
  GE_ASSERT_NOTNULL(next_brc_node);
  GE_ASSERT_TRUE(next_brc_node->GetOutDataNodesSize() >= 1U,
                 "The output size of Broadcast node [%s] is 0, should >= 1.", next_brc_node->GetNamePtr());

  auto next_node_output_repeats = next_brc_node->outputs[0].attr.repeats;
  is_find = ScheduleUtils::IsContinuesBroadcast(brc_node_input_repeats, next_node_output_repeats);
  if (is_find) {
    GELOGD("Nodes [%s] and [%s] have continuous broadcast axes.", brc_node->GetNamePtr(), next_brc_node->GetNamePtr());
  }
  return ge::SUCCESS;
}

Status FindContinuesBroadcastNode(const ascir::NodeView &node, std::vector<ge::AscNodePtr> &continues_brc_nodes) {
  auto brc_node = node;
  continues_brc_nodes.push_back(node);
  while (brc_node != nullptr) {
    ge::AscNodePtr next_brc_node;
    bool is_find = false;
    GE_ASSERT_SUCCESS(IsContinuousBroadcastNode(brc_node, is_find, next_brc_node));
    if (!is_find || !IsOps<Broadcast>(next_brc_node)) {
      break;
    }
    continues_brc_nodes.push_back(next_brc_node);
    brc_node = next_brc_node;
  }
  return ge::SUCCESS;
}

Status IsNextNodeSupportScalarInput(const ascir::NodeView &brc_node, bool &is_supported) {
  is_supported = false;
  if (!IsOps<Broadcast>(brc_node)) {
    return ge::SUCCESS;
  }

  for (const auto &out_anchor : brc_node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    for (const auto &next_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      GE_CHECK_NOTNULL(next_in_anchor);
      GE_CHECK_NOTNULL(next_in_anchor->GetOwnerNode());
      const auto &next_node = std::dynamic_pointer_cast<ge::AscNode>(next_in_anchor->GetOwnerNode());
      // step1: 判断节点在IR定义的时候是否支持scalar输入
      const auto it = kApiScalarInputSupportMap.find(next_node->GetType());
      if (it == kApiScalarInputSupportMap.end()) {
        GELOGD("Next node %s[%s] is not support scalar input.", next_node->GetTypePtr(), next_node->GetNamePtr());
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
      // step5: 交换两个输入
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
    GE_ASSERT_SUCCESS(FindContinuesBroadcastNode(node, continues_brc_nodes));
    if (continues_brc_nodes.empty()) {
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
    for (size_t i = 0UL; i < continues_brc_nodes.size(); i++) {
      GELOGD("Scalar Broadcast node [%s] can be optimized, remove it.", continues_brc_nodes[i]->GetNamePtr());
      ge::NodeUtils::UnlinkAll(*continues_brc_nodes[i]);
      GE_CHECK_NOTNULL(continues_brc_nodes[i]->GetOwnerComputeGraph());
      ge::GraphUtils::RemoveNodeWithoutRelink(continues_brc_nodes[i]->GetOwnerComputeGraph(), continues_brc_nodes[i]);
    }
  }
  utils::DumpGraph(owner_graph, "AfterOptimizeScalarBroadcast");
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
    if (src_strides[i] != dst_strides[i] && dst_strides[i] == 0) {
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
      if (output_attr->attr.strides[0UL] == 0) {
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

}  // namespace

Optimizer::Optimizer(const OptimizerOptions &options) : options_(options) {}

Status Optimizer::Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                           std::vector<::ascir::ScheduleResult> &schedule_results) {
  GELOGI("Fused graph optimize in, graph_name:[%s].", fused_graph->GetName().c_str());
  ascir::utils::DumpComputeGraph(fused_graph, "BaseFusedGraph");
  // deserialize ascgraph on ascgraph node
  std::map<ge::Node *, ge::AscGraph> asc_backend_to_ascgraph;
  SizeVarSet original_var_set;
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    if (node->GetType() == kAscGraphNodeType) {
      std::string serialized_ascgraph;
      (void)ge::AttrUtils::GetStr(node->GetOpDescBarePtr(), kAttrAscGraph, serialized_ascgraph);
      std::string graph_name = node->GetName() + "_ascgraph";
      ge::AscGraph ascgraph(graph_name.c_str());
      GE_CHK_STATUS_RET(ge::AscGraphUtils::DeserializeFromReadable(serialized_ascgraph, ascgraph),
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
  if (asc_backend_to_ascgraph.size() > 1UL) {
    GE_CHK_STATUS_RET(FusedGraphUnfolder::UnfoldFusedGraph(fused_graph, asc_backend_to_ascgraph, hint_graph),
                      "Failed to unfold graph[%s].", fused_graph->GetName().c_str());
  } else {
    hint_graph = asc_backend_to_ascgraph.begin()->second;
  }

  auto owner_graph = ge::AscGraphUtils::GetComputeGraph(hint_graph);
  GE_ASSERT_NOTNULL(owner_graph);
  owner_graph->SetName(ascgen_utils::GenValidName(fused_graph->GetName()));
  // 仅针对GE前端补充sizevar 后续改为通过scheduleresult传递，会删除该代码
  for (const auto &exp : original_var_set) {
    hint_graph.CreateSizeVar(exp);
  }

  GE_ASSERT_SUCCESS(Optimize(hint_graph, schedule_results), "optimize failed, graph:[%s].", hint_graph.GetName());
  // modify origin var and fused_graph
  for (auto &result : schedule_results) {
    result.fused_graph_name = fused_graph->GetName().c_str();
    result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  }

  return ge::SUCCESS;
}

Status Optimizer::Optimize(const ge::ComputeGraphPtr &fused_graph,
                           std::vector<::ascir::ScheduleResult> &fused_scheduled_results) {
  FusedScheduledResult fused_scheduled_result;
  GE_ASSERT_SUCCESS(Optimize(fused_graph, fused_scheduled_result));
  fused_scheduled_results.resize(1UL);
  fused_scheduled_results[0UL].fused_graph_name = fused_scheduled_result.fused_graph_name;
  fused_scheduled_results[0UL].input_nodes.assign(fused_scheduled_result.input_nodes.begin(),
                                                  fused_scheduled_result.input_nodes.end());
  fused_scheduled_results[0UL].output_nodes.assign(fused_scheduled_result.output_nodes.begin(),
                                                   fused_scheduled_result.output_nodes.end());
  fused_scheduled_results[0UL].origin_vars.assign(fused_scheduled_result.origin_vars.begin(),
                                                  fused_scheduled_result.origin_vars.end());
  fused_scheduled_results[0UL].workspace_nodes.assign(fused_scheduled_result.workspace_nodes.begin(),
                                                      fused_scheduled_result.workspace_nodes.end());

  for (const auto &results : fused_scheduled_result.node_idx_to_scheduled_results) {
    GE_ASSERT_TRUE(results.size() == 1UL, "Currently only support one schedule result.");
    fused_scheduled_results[0UL].score_func = results[0UL].score_func;
    fused_scheduled_results[0UL].schedule_groups.insert(fused_scheduled_results[0UL].schedule_groups.end(),
                                                        results[0UL].schedule_groups.begin(),
                                                        results[0UL].schedule_groups.end());
  }
  return ge::SUCCESS;
}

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
    if (node->GetType() == kAscGraphNodeType) {
      std::string serialized_ascgraph;
      (void)ge::AttrUtils::GetStr(node->GetOpDescBarePtr(), kAttrAscGraph, serialized_ascgraph);
      std::string graph_name = node->GetName() + "_ascgraph";
      ge::AscGraph ascgraph(graph_name.c_str());
      GE_CHK_STATUS_RET(ge::AscGraphUtils::DeserializeFromReadable(serialized_ascgraph, ascgraph),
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
  }

  auto owner_graph = ge::AscGraphUtils::GetComputeGraph(hint_graph);
  GE_ASSERT_NOTNULL(owner_graph);
  owner_graph->SetName(ascgen_utils::GenValidName(fused_graph->GetName()));

  // 仅针对GE前端补充sizevar 后续改为通过scheduleresult传递，会删除该代码
  for (const auto &exp : original_var_set) {
    hint_graph.CreateSizeVar(exp);
  }
  GE_ASSERT_SUCCESS(Optimize(hint_graph, fused_scheduled_result), "optimize failed, graph:[%s].",
                    hint_graph.GetName().c_str());
  // modify origin var and fused_graph
  fused_scheduled_result.fused_graph_name = fused_graph->GetName().c_str();
  fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  return ge::SUCCESS;
}

Status Optimizer::OptimizeFusedAscBackend(const ge::ComputeGraphPtr &fused_graph,
                                          ascir::FusedScheduledResult &fused_scheduled_result) {
  std::map<ge::Node *, ge::AscGraph> asc_backend_to_ascgraph;
  SizeVarSet original_var_set;
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    if (node->GetType() == kAscBackendType) {
      const auto fuse_attr = node->GetOpDesc()->GetAttrsGroup<ge::AutoFuseAttrs>();
      GE_ASSERT_NOTNULL(fuse_attr, "Node %s has no AutoFuseAttrs", node->GetName().c_str());
      auto fuse_asc_graph = fuse_attr->GetAscGraph();
      GE_ASSERT_NOTNULL(fuse_asc_graph, "Cannot get ascgraph from ascbc node:[%s].", node->GetNamePtr());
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
      GE_ASSERT_TRUE(sub_results.size() == 1UL, "Currently, ascbackend only supports generating one schedule result.");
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

void FindNotLoopAxis(const ascir::NodeView& node, ascir::ImplGraph& impl_graph,
                     std::vector<int64_t> &not_loop_axis, bool hasReduce) {
  for (auto output : node->outputs()) {
    not_loop_axis.insert(not_loop_axis.end(), output->attr.vectorized_axis.begin(),
                         output->attr.vectorized_axis.end());
  }
  if (!hasReduce) {
    return;
  }
  // find reduce axis of input
  for (auto input : node->inputs()) {
    for (size_t i = 0; i < input->attr.repeats.size(); i++) {
      if (input->attr.repeats[i] != 1 || input->attr.strides[i] != 0) {
        continue;
      }
      auto r = impl_graph.FindAxis(input->attr.axis[i]);
      if (r != nullptr && (r->type == ascir::Axis::Type::kAxisTypeBlockOuter ||
                           r->type == ascir::Axis::Type::kAxisTypeBlockInner)) {
        continue;
      }
      // if current node is broadcast, ignore
      bool isbrc = false;
      for (auto output : node->outputs()) {
        for (size_t j = 0; j < output->attr.repeats.size(); j++) {
          if (output->attr.axis[j] == input->attr.axis[i] &&
              (output->attr.repeats[j] != 1 || output->attr.strides[j] != 0)) {
            isbrc = true;
            break;
          }
        }
        if (isbrc) {
          break;
        }
      }
      if (!isbrc) {
        not_loop_axis.push_back(input->attr.axis[i]);
      }
    }
  }
}

Status Optimizer::SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const {
  (void)graph;
  for (auto &impl_graph : impl_graphs) {
    bool has_reduce = false;
    for (auto node : impl_graph.GetAllNodes()) {
      node->attr.sched.loop_axis = ge::kIdNone;
      if (node->attr.api.type != ge::ApiType::kAPITypeCompute) {
        continue;
      }
      if (ScheduleUtils::IsReduce(node)) {
        has_reduce = true;
      }
      auto axis = node->attr.sched.axis;
      std::vector<int64_t> not_loop_axis;
      FindNotLoopAxis(node, impl_graph, not_loop_axis, has_reduce);
      for (auto& s : axis) {
        if (auto it = std::find(not_loop_axis.begin(), not_loop_axis.end(), s); it != not_loop_axis.end()) {
          s = ge::kIdNone;
          continue;
        }
        auto r = impl_graph.FindAxis(s);
        if (r != nullptr && r->type == ascir::Axis::Type::kAxisTypeMerged) {
          bool is_no_loop = true;
          for (auto c : r->from) {
            if (auto it = std::find(not_loop_axis.begin(), not_loop_axis.end(), c); it == not_loop_axis.end()) {
              is_no_loop = false;
              break;
            }
          }
          if (is_no_loop) {
            s = ge::kIdNone;
            continue;
          }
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
                 ScalarBroadcastOptimization, ExpandDimsForAllReduce, SplitMultiOutputsData);
}

Status Optimizer::GetNonContinuousAxisPairBySpecialRule(ascir::ImplGraph &impl_graph,
                                                        std::set<std::pair<int64_t, int64_t>> &non_continuous_pair) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsConcat(node)) {
      auto &axis = node->outputs[0].attr.axis;

      const std::vector<ge::Expression> &input_repeats = node->inputs[0].attr.repeats;
      const std::vector<ge::Expression> &output_repeats = node->outputs[0].attr.repeats;
      GE_ASSERT_TRUE((input_repeats.size() == output_repeats.size()),
                     "The output dim cnt [%zu] of concat mismatch with input dim cnt [%zu].", output_repeats.size(),
                     input_repeats.size());

      ge::Expression pre_size = ge::sym::kSymbolOne;
      uint32_t concat_dim{0U};
      for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
        if (input_repeats[i] != output_repeats[i]) {
          concat_dim = i;
          break;
        }
        pre_size = pre_size * input_repeats[i];
      }

      if ((concat_dim > 0U) && (pre_size != ge::sym::kSymbolOne)) {
        non_continuous_pair.emplace(axis[concat_dim - 1], axis[concat_dim]);
      }
    }

    if (ScheduleUtils::IsGather(node)) {
      int64_t attr_axis = -1;
      ScheduleUtils::GetNodeIrAttrValue(node, "axis", attr_axis);
      auto &axis = node->outputs[0].attr.axis;

      // scalar == input[0].repeat.size() - 1 --> gather尾轴场景
      if (static_cast<size_t>(attr_axis) == node->inputs[0].attr.repeats.size() - 1 && attr_axis != 0) {
        non_continuous_pair.emplace(axis[attr_axis - 1], axis[attr_axis]);
      }
      // scalar != input[0].repeat.size() - 1 --> gather非尾轴场景
      if (static_cast<size_t>(attr_axis) != node->inputs[0].attr.repeats.size() - 1) {
        auto indices = node->inputs[1].attr.repeats;
        attr_axis = attr_axis + indices.size() - 1;
        non_continuous_pair.emplace(axis[attr_axis], axis[attr_axis + 1]);
      }
    }
  }
  return ge::SUCCESS;
}

Status Optimizer::MergeContinuousAxis(ascir::ImplGraph &impl_graph) const {
  auto all_axis = impl_graph.GetAllAxis();
  if (all_axis.size() <= 1UL) {
    return ge::SUCCESS;
  }
  std::vector<std::pair<int64_t, int64_t>> potential_axis;
  potential_axis.reserve(all_axis.size() - 1);
  for (size_t i = 0UL; i < all_axis.size() - 1; ++i) {
    potential_axis.emplace_back(all_axis[i]->id, all_axis[i + 1UL]->id);
  }

  // 剔除根据规则产生的不连续轴(后续reduce和brc考虑放规则里, 减少全局判断耗时
  std::set<std::pair<int64_t, int64_t>> non_continuous_pair;
  GE_ASSERT_SUCCESS(GetNonContinuousAxisPairBySpecialRule(impl_graph, non_continuous_pair));
  potential_axis.erase(
      std::remove_if(potential_axis.begin(), potential_axis.end(),
                     [&non_continuous_pair](const auto &pair) { return non_continuous_pair.count(pair) > 0; }),
      potential_axis.end());

  // 剩下的根据全图repeat/stride判断是否连续
  for (auto it = potential_axis.rbegin(); it != potential_axis.rend();) {
    if (!IsAxisContinuous(impl_graph, it->first, it->second)) {
      auto normal_it = it.base();
      ++it;
      potential_axis.erase(normal_it - 1);
    } else {
      ++it;
    }
  }
  // 现根据id合并pair
  std::vector<std::vector<int64_t>> merged_axis_ids = MergeContinuousPairs(potential_axis);
  std::vector<ge::AxisPtr> new_merged_axes;
  new_merged_axes.reserve(merged_axis_ids.size());
  for (const auto &continuous_ids : merged_axis_ids) {
    auto merged_axis = impl_graph.MergeAxis(continuous_ids);
    GE_CHECK_NOTNULL(merged_axis, "Merge axis failed, graph:[%s].", impl_graph.GetName().c_str());
    new_merged_axes.push_back(merged_axis);
  }

  // Do merge
  for (auto node : impl_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node)) {
      for (const auto &axis : new_merged_axes) {
        impl_graph.ApplyMerge(node, axis->id);
      }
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

Status Optimizer::OptimizeForHintGraph(ge::AscGraph &hint_graph,
                                       std::vector<ascir::ScheduledResult> &scheduled_results) {
  ScheduleUtils::NormalizeAxisIds(hint_graph);
  ScheduleUtils::SetAscGraphType(hint_graph, ge::AscGraphType::kImplGraph);
  ascir::utils::DumpPyCode(hint_graph);
  // 对dtype和stride的推导要放在原图上
  // 这样原图自身才是dtype和stride连续的
  // 这一步本身不是优化而是图的完整性准备。
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(hint_graph), "CompleteApiInfo failed");
  ascir::ImplGraph optimize_graph(hint_graph.GetName().c_str());
  optimize_graph.CopyFrom(hint_graph);
  ascir::utils::DumpGraph(optimize_graph, "BeforeOptimize");

  GE_CHK_STATUS_RET(GraphPass(optimize_graph), "Run graph passes failed");
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(optimize_graph), "CompleteApiInfo failed");
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(optimize_graph));

  // Notice!! 在此之前需要保证impl_graph.GetAllAxis一定是循环轴，不允许有打破这一原则的操作;
  // 而合轴之后impl_graph.GetAllAxis不能代表loop顺序
  GE_ASSERT_SUCCESS(MergeContinuousAxis(optimize_graph), "Merge continuous axes failed.");
  ascir::utils::DumpGraph(optimize_graph, "AfterMergeAxis");

  std::vector<ScheduleTask> schedule_tasks;
  GE_CHK_STATUS_RET(ScheduleTaskGenerator::GenerateTasks(optimize_graph, schedule_tasks), "Generate tasks failed");
  for (size_t i = 0U; i < schedule_tasks.size(); ++i) {
    ::ascir::ScheduledResult scheduled_result;
    scheduled_result.score_func = schedule_tasks[i].score_func.c_str();
    GE_CHK_STATUS_RET(AutoScheduler(hint_graph, schedule_tasks[i], scheduled_result), "AutoScheduler task[%zu] failed",
                      i);
    GELOGI("AutoScheduler task[%zu] end", i);
    scheduled_results.emplace_back(scheduled_result);
  }
  return ge::SUCCESS;
}

Status Optimizer::Optimize(ge::AscGraph &hint_graph, std::vector<::ascir::ScheduleResult> &schedule_results) {
  FusedScheduledResult fused_scheduled_result;
  GE_ASSERT_SUCCESS(Optimize(hint_graph, fused_scheduled_result));
  schedule_results.reserve(fused_scheduled_result.node_idx_to_scheduled_results.size());
  for (const auto &results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      ::ascir::ScheduleResult old_result;
      old_result.fused_graph_name = fused_scheduled_result.fused_graph_name;
      old_result.score_func = result.score_func;
      old_result.schedule_groups.assign(result.schedule_groups.begin(), result.schedule_groups.end());
      old_result.input_nodes.assign(fused_scheduled_result.input_nodes.begin(),
                                    fused_scheduled_result.input_nodes.end());
      old_result.output_nodes.assign(fused_scheduled_result.output_nodes.begin(),
                                     fused_scheduled_result.output_nodes.end());
      old_result.origin_vars.assign(fused_scheduled_result.origin_vars.begin(),
                                    fused_scheduled_result.origin_vars.end());
      old_result.workspace_nodes.assign(fused_scheduled_result.workspace_nodes.begin(),
                                        fused_scheduled_result.workspace_nodes.end());
      schedule_results.push_back(old_result);
    }
  }
  return ge::SUCCESS;
}

Status Optimizer::Optimize(ge::AscGraph &hint_graph, FusedScheduledResult &fused_scheduled_result) {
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
  ascir::utils::DumpScheduleResult(fused_scheduled_result, "AfterOptimize");
  return ge::SUCCESS;
}

Status Optimizer::AutoScheduler(HintGraph &hint_graph, ScheduleTask &schedule_task,
                                ScheduledResult &schedule_result) const {
  for (auto &grouped_graph : schedule_task.grouped_graphs) {
    GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(grouped_graph), "CompleteApiInfo failed");
    ascir::utils::DumpGraph(grouped_graph, "BeforeAutoScheduler");
    GELOGI("AutoScheduler start: %s", grouped_graph.GetName().c_str());
    ScheduleGroup schedule_group;
    auto scheduler = autoschedule::AutoSchedule(grouped_graph, schedule_group.impl_graphs);
    GE_CHK_STATUS_RET(scheduler.DoAutoSchedule(), "Failed to do schedule, graph:[%s].",
                      grouped_graph.GetName().c_str());
    GELOGI("AutoScheduler end: %s, number of tiling cases = %zu", grouped_graph.GetName().c_str(),
           schedule_group.impl_graphs.size());
    GE_CHK_STATUS_RET(SelectLoopAxis(hint_graph, schedule_group.impl_graphs));
    GELOGI("SelectLoopAxis end: %s", grouped_graph.GetName().c_str());
    schedule_result.schedule_groups.emplace_back(schedule_group);
  }
  return ge::SUCCESS;
}
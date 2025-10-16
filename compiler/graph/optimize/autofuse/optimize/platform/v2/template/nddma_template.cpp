/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "nddma_template.h"
#include <stack>
#include "ascir_utils.h"
#include "graph_utils.h"

namespace optimize {

std::string NddmaTemplate::GenName(const std::string &general_case_name) {
  return general_case_name + "_nddma";
}

/**
 * 生成NDDMA节点，具体逻辑如下：
 * 1. 将load节点的type改为nddma
 * 2. 将nddma的输出连到brc的输出并删除brc节点
 * 3. 将nddma输出attr中的repeats和向量化轴strides设为brc输出attr中对应的值
 */
Status NddmaTemplate::GenNddmaNode(const ge::AscNodePtr &node_load, const ge::AscNodePtr &node_brc,
                                   ge::AscGraph &new_case) {
  GE_CHECK_NOTNULL(node_load);
  GE_CHECK_NOTNULL(node_load->GetOpDesc());
  GE_CHECK_NOTNULL(node_brc);
  // 继承自Load节点，把Load节点的offset信息和是否brc缓存信息同步继承过来
  node_load->GetOpDesc()->SetType("Nddma");
  node_load->attr.type = "Nddma";
  const auto brc_output_attr = node_brc->outputs[0].attr;
  GE_ASSERT_SUCCESS(ScheduleUtils::RemoveNode(new_case, std::dynamic_pointer_cast<ge::AscNode>(node_brc),
                                              node_load->GetOutDataAnchor(0)));
  node_load->outputs[0].attr.repeats = brc_output_attr.repeats;
  node_load->outputs[0].attr.vectorized_strides = brc_output_attr.vectorized_strides;
  return ge::SUCCESS;
}

Status NddmaTemplate::TransposeToNddmaNode(const ge::AscNodePtr &transpose_node, ge::AscGraph &new_case) {
  const auto &transpose_info = transpose_node->outputs[0].attr;
  std::stack<ge::AscNodePtr> node_stack;
  std::set<ge::AscNodePtr> visited_nodes;

  // 从transpose_node开始向前遍历，由前端保证transpose之上的节点不会有额外向下的分支
  node_stack.push(transpose_node);
  visited_nodes.insert(transpose_node);

  while (!node_stack.empty()) {
    auto current_node = node_stack.top();
    node_stack.pop();

    // 如果当前节点是Load节点，则不再向前遍历
    if (ge::ops::IsOps<ge::ascir_op::Load>(current_node)) {
      // 对于Load节点
      current_node->GetOpDesc()->SetType("Nddma");
      current_node->attr.type = "Nddma";
      current_node->outputs[0].attr.vectorized_axis = transpose_info.vectorized_axis;
      current_node->outputs[0].attr.vectorized_strides = transpose_info.vectorized_strides;
      continue;
    }

    // 更新其他节点的相关属性
    current_node->attr.sched.axis = transpose_node->attr.sched.axis;
    current_node->outputs[0].attr.axis = transpose_info.axis;
    current_node->outputs[0].attr.repeats = transpose_info.repeats;
    current_node->outputs[0].attr.strides = transpose_info.strides;
    current_node->outputs[0].attr.vectorized_axis = transpose_info.vectorized_axis;
    current_node->outputs[0].attr.vectorized_strides = transpose_info.vectorized_strides;

    // 获取当前节点的所有输入节点
    for (const auto &in_data_anchor : current_node->GetAllInDataAnchors()) {
      auto peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
      if (peer_out_anchor == nullptr) {
        continue;
      }

      auto input_node = std::dynamic_pointer_cast<ge::AscNode>(peer_out_anchor->GetOwnerNode());
      if (input_node == nullptr || visited_nodes.find(input_node) != visited_nodes.end()) {
        continue;
      }

      visited_nodes.insert(input_node);
      node_stack.push(input_node);
    }
  }

  // 删除transpose节点，并将Transpsoe前后节点相连
  auto in_node = std::dynamic_pointer_cast<ge::AscNode>(transpose_node->GetInDataNodes().at(0));
  if (in_node != nullptr) {
    GE_ASSERT_SUCCESS(ScheduleUtils::RemoveNode(new_case, transpose_node, in_node->GetOutDataAnchor(0)));
  }
  return ge::SUCCESS;
}

/**
 * load如果是slice的load，并且不满足前面的条件生成NDDMA节点，具体逻辑如下：
 * 1. 将load节点的type改为nddma
 */
Status NddmaTemplate::GenSliceNddmaNode(const ge::AscNodePtr &node_load) {
  GE_CHECK_NOTNULL(node_load);
  GE_CHECK_NOTNULL(node_load->GetOpDesc());
  // 继承自Load节点，把Load节点的offset信息和是否brc缓存信息同步继承过来
  node_load->GetOpDesc()->SetType("Nddma");
  node_load->attr.type = "Nddma";
  return ge::SUCCESS;
}
/**
 * 生成NDDMA模版，具体逻辑如下：
 * 1. 遍历图找到Transpose节点，将load与transpose转为nddma节点
 * 2. 遍历图找到load节点，判断是否为输出多引用，若不是则继续执行步骤3
 * 3. 判断load节点的输出是否为brc节点，若是则将load和brc合并为nddma节点
 */
ge::Status NddmaTemplate::Generate(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                                   ge::AscGraph &new_case) {
  bool is_nddma_generated = false;
  for  (const auto &node : new_case.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (ge::ops::IsOps<ge::ascir_op::Transpose>(node)) {
      GE_ASSERT_SUCCESS(TransposeToNddmaNode(node, new_case));
      is_nddma_generated = true;
    }
  }
  for (const auto &node : new_case.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (!ge::ops::IsOps<ge::ascir_op::Load>(node)) {
      continue;
    }
    if (node->GetOutAllNodes().size() > 1UL) {
      GELOGD("Node %s with single output and multiple refs, do not support nddma.", node->GetNamePtr());
      continue;
    }
    auto load_out_anchor = node->GetOutDataAnchor(0);
    GE_CHECK_NOTNULL(load_out_anchor);
    auto peer_in_anchor = load_out_anchor->GetPeerInDataAnchors().at(0);
    GE_CHECK_NOTNULL(peer_in_anchor);
    const auto &out_node = std::dynamic_pointer_cast<ge::AscNode>(peer_in_anchor->GetOwnerNode());
    GE_CHECK_NOTNULL(out_node);
    if (ge::ops::IsOps<ge::ascir_op::Broadcast>(out_node)) {
      GE_ASSERT_SUCCESS(GenNddmaNode(node, std::dynamic_pointer_cast<ge::AscNode>(out_node), new_case));
      is_nddma_generated = true;
    }
    if (ge::ops::IsOps<ge::ascir_op::Cast>(out_node) &&
        SwapCastBrcAndGenNddma(std::dynamic_pointer_cast<ge::AscNode>(out_node), node, new_case) == ge::SUCCESS) {
      is_nddma_generated = true;
    }
    if ((ScheduleUtils::IsVectorizedAxisContinuousInGM(node->outputs[0].attr) != true)) {
      GE_ASSERT_SUCCESS(GenSliceNddmaNode(node));
      is_nddma_generated = true;
    }
  }
  if (!is_nddma_generated) {
    GELOGD("No nddma template generated.");
    return ge::FAILED;
  }
  GE_ASSERT_SUCCESS(ScheduleUtils::TopologicalSorting(new_case));
  return ge::SUCCESS;
}

ge::Status NddmaTemplate::SwapCastBrcAndGenNddma(const ge::AscNodePtr &node_cast, const ge::AscNodePtr &node_load,
  ge::AscGraph &new_case) {
  // 针对cast输出多引用的场景不做处理
  if (node_cast->GetAllOutDataAnchors().size() != 1UL) {
    GELOGD("Node %s with single output and multiple refs, do not support gen nddma.", node_cast->GetNamePtr());
    return ge::FAILED;
  }
  // 判断是否为load-cast-brc场景
  auto cast_out_anchor = node_cast->GetOutDataAnchor(0);
  GE_CHECK_NOTNULL(cast_out_anchor);
  auto next_in_anchor = cast_out_anchor->GetPeerInDataAnchors().at(0);
  GE_CHECK_NOTNULL(next_in_anchor);
  const auto &next_node = std::dynamic_pointer_cast<ge::AscNode>(next_in_anchor->GetOwnerNode());
  GE_CHECK_NOTNULL(next_node);
  if (!ge::ops::IsOps<ge::ascir_op::Broadcast>(next_node)) {
    GELOGD("The subgraph is not load-cast-brc, do not gen nddma.");
    return ge::FAILED;
  }
  auto load_out_anchor = node_load->GetOutDataAnchor(0);
  GE_CHECK_NOTNULL(load_out_anchor);
  auto cast_in_anchor = load_out_anchor->GetPeerInDataAnchors().at(0);
  GE_CHECK_NOTNULL(cast_in_anchor);
  auto brc_out_anchor = next_node->GetOutDataAnchor(0);
  GE_CHECK_NOTNULL(brc_out_anchor);
  // 将cast-->brc替换为load-->brc
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::ReplaceEdgeSrc(cast_out_anchor, next_in_anchor, load_out_anchor));
  // 将load-->cast替换为brc-->cast
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::ReplaceEdgeSrc(load_out_anchor, cast_in_anchor, brc_out_anchor));
  // 将brc-->others替换为cast-->others
  for (const auto &peer_in_anchor : brc_out_anchor->GetPeerInDataAnchors()) {
    GE_CHECK_NOTNULL(peer_in_anchor);
    // 跳过cast_in_anchor这条边
    if (peer_in_anchor == cast_in_anchor) {
      continue;
    }
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::ReplaceEdgeSrc(brc_out_anchor, peer_in_anchor, cast_out_anchor));
  }
  next_node->outputs[0].attr.dtype = node_load->outputs[0].attr.dtype;
  node_cast->outputs[0].attr.repeats = next_node->outputs[0].attr.repeats;
  node_cast->outputs[0].attr.strides = next_node->outputs[0].attr.strides;
  node_cast->outputs[0].attr.vectorized_axis = next_node->outputs[0].attr.vectorized_axis;
  node_cast->outputs[0].attr.vectorized_strides = next_node->outputs[0].attr.vectorized_strides;
  GE_ASSERT_SUCCESS(GenNddmaNode(node_load, std::dynamic_pointer_cast<ge::AscNode>(next_node), new_case));
  return ge::SUCCESS;
}

bool NddmaTemplate::NeedDropBasedCase(const ge::AscGraph &origin_graph, const ge::AscGraph &based_case,
                                      const ge::AscGraph &new_case) {
  if (ScheduleUtils::HasComputeType(origin_graph, ge::ComputeType::kComputeTranspose)) {
    return  true;
  }
  return false;
}

}  // namespace optimize
/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "scalar_broadcast_optimization.h"
#include "attr_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascgraph_info_complete.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "schedule_utils.h"

using namespace ascir;
using namespace ge::ascir_op;
using namespace ge::ops;

namespace optimize {
struct ScalarInputSupportInfo {
  std::vector<int32_t> ir_indices;   // ir定义中支持scalar输入的索引
  std::vector<int32_t> api_indices;  // api定义中实际支持scalar输入的索引
  // 如果ir定义中支持的scalar输入不在实际支持的范围中，是否支持与第2个输入交换顺序，针对add/mul/max/min/eq/ne，其他场景暂不支持调换
  bool swap_with_2nd_input = false;
};
const static std::map<std::string, ScalarInputSupportInfo> kApiScalarInputSupportMap = {
    {Add::Type, {{0, 1}, {1}, true}},          // API只支持索引1是scalar，调换两个输入不影响结果
    {Mul::Type, {{0, 1}, {1}, true}},          // API只支持索引1是scalar，调换两个输入不影响结果
    {Maximum::Type, {{0, 1}, {1}, true}},      // API只支持索引1是scalar，调换两个输入不影响结果
    {Minimum::Type, {{0, 1}, {1}, true}},      // API只支持索引1是scalar，调换两个输入不影响结果
    {Ge::Type, {{1}, {1}, false}},             // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Eq::Type, {{0, 1}, {1}, true}},           // API只支持索引1是scalar，调换两个输入不影响结果
    {Ne::Type, {{0, 1}, {1}, true}},           // API只支持索引1是scalar，调换两个输入不影响结果
    {Gt::Type, {{1}, {1}, false}},             // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Le::Type, {{1}, {1}, false}},             // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Lt::Type, {{1}, {1}, false}},             // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Sub::Type, {{0, 1}, {0, 1}, false}},      // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {Div::Type, {{0, 1}, {0, 1}, false}},      // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {TrueDiv::Type, {{0, 1}, {0, 1}, false}},  // API只支持索引1是scalar，调换两个输入结果不对，所以不支持调换输入顺序
    {LogicalAnd::Type, {{0, 1}, {1}, true}},   // API只支持索引1是scalar，调换两个输入不影响结果
    {LogicalOr::Type, {{0, 1}, {1}, true}},    // API只支持索引1是scalar，调换两个输入不影响结果
    {ClipByValue::Type, {{0, 1, 2}, {0, 1, 2}, false}},
    {Pow::Type, {{0, 1}, {0, 1}, false}},     // API同时支持索引0和1是scalar，不支持调换顺序
    {Where::Type, {{1, 2}, {1, 2}, false}},   // API同时支持索引1和2是scalar，不支持调换顺序
    {Select::Type, {{1, 2}, {1, 2}, false}},  // API同时支持索引1和2是scalar，不支持调换顺序
};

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
      // 后续优化逻辑点：codegen支持广义broadcast
      // inline，将scalar广播成1个block的动作提到api外部，可以减少计算，优化流水。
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

Status ScalarBroadcastOptimizationPass::RunPass(ge::AscGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GELOGD("Check node : %s %s, out size: %d, in size: %d", node->GetTypePtr(), node->GetNamePtr(),
           node->GetOutDataNodesSize(), node->GetInDataNodesSize());
    if (!IsOps<Broadcast>(node) || !ScheduleUtils::IsScalarBroadcastNode(node)) {
      continue;
    }
    GELOGD("Find scalar Broadcast node [%s], start to check", node->GetNamePtr());

    // Find more continuous Broadcast nodes.
    std::vector<ge::AscNodePtr> continues_brc_nodes;
    if (!ScheduleUtils::FindContinuesBroadcastNode(node, continues_brc_nodes) || continues_brc_nodes.empty()) {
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
}  // namespace optimize

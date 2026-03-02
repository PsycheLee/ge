/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_fusion_strategy.h"
#include "can_fuse/backend/backend_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/auto_fuse_config.h"
#include "utils/not_fuse_reason_code.h"
#include "backend/backend_spec.h"
#include <set>
#include <map>

namespace ge {

bool GatherFusionStrategy::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  const auto attr1 = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr1);
  const auto attr2 = BackendUtils::GetNodeAutoFuseAttr(node2);
  GE_ASSERT_NOTNULL(attr2);

  const auto backend_spec = optimize::BackendSpec::GetInstance();
  GE_CHECK_NOTNULL(backend_spec);
  // 1.gather不能前融合，只处理垂直融合; gather不能和gather融合，不区分垂直融合还是水平融合
  if (attr2->HasFuseType(loop::FuseType::kGather)) {
    if (!IsForwardFuseGather(node1, node2) &&
      CheckGatherWithView(node1, node2, backend_spec->gather_spec.enable_gather_broadcast_fusion)) {
      return true;
    }
    GELOGI("node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Gather can not fuse forward]",
           node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
           ge::NotFuseReasonCode(ge::NotFuseReason::kGatherCanNotFuseForward));
    return false;
  }

  // 2.gather和reduce融合,需要根据平台信息判断
  if (attr1->HasFuseType(loop::FuseType::kGather) && attr2->HasFuseType(loop::FuseType::kReduction)) {
    return CheckGatherReduceFuse(node1, node2, backend_spec->gather_spec.enable_reduce_gather_fusion,
                                 backend_spec->gather_spec.enable_gather_broadcast_fusion);
  }

  // 3.gather和concat融合,需要根据平台信息判断
  if (attr1->HasFuseType(loop::FuseType::kGather) && attr2->HasFuseType(loop::FuseType::kConcat)) {
    return CheckGatherConcatFuse(node1, node2, backend_spec->gather_spec.enable_gather_concat_fusion,
                                 backend_spec->gather_spec.enable_gather_broadcast_fusion);
  }

  // 4.gather只能和elementwise垂直融合
  uint64_t supported_type = (1UL << static_cast<uint64_t>(loop::FuseType::kPointwise));
  if (attr1->HasFuseType(loop::FuseType::kGather) && (attr2->GetAllFuseType() == supported_type)) {
    return CheckGatherElemwiseFuse(node1, node2, backend_spec->gather_spec.enable_gather_broadcast_fusion);
  }

  GELOGI(
      "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Gather can only vertically fuse "
      "with elementwise]", node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
      ge::NotFuseReasonCode(ge::NotFuseReason::kGatherCanOnlyVerticallyFuseWithElementwise));
  return false;
}

bool GatherFusionStrategy::IsForwardFuseGather(const NodePtr &node1, const NodePtr &node2) {
  if (node2->GetType() != kFusedAscBackendType) {
    return true;
  }

  // gather与concat融合时, FusedAscBackend可能fuse type包含gather，但node1不一定连着node2中的Gather
  for (const auto &node_and_anchor : node1->GetOutDataNodesAndAnchors()) {
    if (node_and_anchor.first == node2) {
      int32_t in_anchor_idx;
      auto node = BackendUtils::GetFusedAscBackendInputNode(node2, node_and_anchor.second->GetIdx(), in_anchor_idx);
      const auto attr = BackendUtils::GetNodeAutoFuseAttr(node);
      GE_ASSERT_NOTNULL(attr);
      if (attr->HasFuseType(loop::FuseType::kGather)) {
        return true;
      }
    }
  }
  return false;
}

// gather 向下垂直融合，设置优先级
FusionPriority GatherFusionStrategy::GetFusionPairPriority(const NodePtr &node1, const NodePtr &node2) {
  auto attr = BackendUtils::GetNodeAutoFuseAttr(node1);
  GE_ASSERT_NOTNULL(attr);
  FusionPriority fusion_priority = FusionPriority::DEFAULT;
  // 首轮融合才要处理，只有AscBackend场景
  if (attr->GetFuseType() == loop::FuseType::kGather && BackendUtils::IsVertical(node1, node2)) {
    fusion_priority = FusionPriority::HIGH;
    GELOGD("node1 %s(Gather) --> node2 %s(*) priority:%u.", node1->GetNamePtr(), node2->GetNamePtr(),
           fusion_priority);
  }
  return fusion_priority;
}

// gather 调度轴个数不同不能融合，不区分垂直融合还是水平融合
bool GatherFusionStrategy::CheckGatherFuseAxis(const NodePtr &node1, const NodePtr &node2) {
  ComputeGraphPtr graph1;
  ComputeGraphPtr graph2;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, graph1));
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node2, graph2));
  const auto graph_attr1 = graph1->GetOrCreateAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr1);
  const auto graph_attr2 = graph2->GetOrCreateAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr2);
  // node2暂不支持broadcast
  if (graph_attr1->axis.size() != graph_attr2->axis.size()) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In gather fusion occasion, node1 axis "
        "size(%zu) not equal to node2 axis size(%zu)]", node1->GetNamePtr(), node1->GetType().c_str(),
        node2->GetNamePtr(), node2->GetType().c_str(), ge::NotFuseReasonCode(ge::NotFuseReason::kGatherNodeAxisSizeNotEqual),
        graph_attr1->axis.size(), graph_attr2->axis.size());
    return false;
  }
  return true;
}

bool GatherFusionStrategy::CheckGatherConcatFuse(const NodePtr &node1, const NodePtr &node2,
                                                 const bool enable_gather_concat, const bool enable_gather_broadcast) {
  if (!BackendUtils::IsVertical(node1, node2) || !enable_gather_concat) {
    GELOGI("node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Gather can not fuse with Concat]",
           node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
           ge::NotFuseReasonCode(ge::NotFuseReason::kGatherCanNotFuseWithConcat));
    return false;
  }

  if (!CheckGatherWithView(node1, node2, enable_gather_broadcast)) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In gather fusion occasion, node1 is "
        "Gather, node2 is Concat and node2 input has view op]",
        node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
        ge::NotFuseReasonCode(ge::NotFuseReason::kGatherNextNodeIsConcatAndInputHasViewOp));
    return false;
  }
  return true;
}

bool GatherFusionStrategy::CheckGatherReduceFuse(const NodePtr &node1, const NodePtr &node2,
                                                 const bool enable_gather_reduce, const bool enable_gather_broadcast) {
  if (!enable_gather_reduce) {
    GELOGI(
      "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][Gather can not fuse with Reduce]",
           node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
           ge::NotFuseReasonCode(ge::NotFuseReason::kGatherCanNotFuseWithReduce));
    return false;
  }
  if (!CheckGatherFuseAxis(node1, node2)) {
    return false;
  }
  if (!CheckGatherWithView(node1, node2, enable_gather_broadcast)) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In gather fusion occasion, node1 is "
        "Gather, node2 is Reduce and node2 input has view op]",
        node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
        ge::NotFuseReasonCode(ge::NotFuseReason::kGatherNextNodeIsReduceAndInputHasViewOp));
    return false;
  }
  return true;
}

bool GatherFusionStrategy::CheckGatherElemwiseFuse(const NodePtr &node1, const NodePtr &node2,
                                                 const bool enable_gather_broadcast) {
  if (!BackendUtils::IsVertical(node1, node2)) {
    return false;
  }
  if (!CheckGatherFuseAxis(node1, node2)) {
    return false;
  }
  if (!CheckGatherWithView(node1, node2, enable_gather_broadcast)) {
    GELOGI(
        "node1 %s(%s) and node2 %s(%s) can not fuse, the reason is [%s][In gather fusion occasion, node1 is "
        "Gather, node2 is Pointwise and node2 input has view op]",
        node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str(),
        ge::NotFuseReasonCode(ge::NotFuseReason::kGatherNextNodeIsPointWiseAndInputHasViewOp));
    return false;
  }
  return true;
}

// gather 直连broadcast时不能融合
bool GatherFusionStrategy::CheckGatherWithView(const NodePtr &node1, const NodePtr &node2,
                                               const bool enable_gather_broadcast) {
  // node2中不包含View类算子
  if (BackendUtils::IsNodeAllInputsAreSimplestLoad(node2)) {
    return true;
  }

  if (!enable_gather_broadcast) {
    return false;
  }

  // node2与gather直连路径中不包含View类算子
  NodeFuseInfo node_fuse_info;
  GE_ASSERT_SUCCESS(node_fuse_info.UpdateNodeFuseInfo(node1, node2));

  // 检查是否存在既有水平融合又有垂直融合的复杂场景
  // 1. Gather直连的输出节点集合（垂直融合）
  std::set<NodePtr> gather_direct_outputs;
  for (const auto &out_data : node1->GetOutDataNodes()) {
    gather_direct_outputs.insert(out_data);
  }

  // 2. 找到与Gather共享输入的其他节点
  std::set<NodePtr> shared_input_nodes;
  std::map<NodePtr, std::set<int32_t>> shared_input_to_gather_input_map;

  // 遍历Gather的所有输入
  for (uint32_t i = 0; i < node1->GetAllInDataAnchors().size(); i++) {
    auto in_anchor = node1->GetInDataAnchor(i);
    GE_ASSERT_NOTNULL(in_anchor);
    auto peer_out = in_anchor->GetPeerOutAnchor();
    if (peer_out == nullptr) continue;

    // 找到所有使用这个输入的其他节点（除了Gather本身）
    for (const auto &peer_in : peer_out->GetPeerInDataAnchors()) {
      auto other_node = peer_in->GetOwnerNode();
      if (other_node == nullptr || other_node == node1) continue;

      // 记录共享输入的节点
      shared_input_nodes.insert(other_node);
      shared_input_to_gather_input_map[other_node].insert(i);
    }
  }

  // 3. 检查这些共享输入的节点是否输出到Gather的直连输出节点（形成水平+垂直融合）
  bool has_complex_fusion = false;
  for (const auto &shared_node : shared_input_nodes) {
    // 检查shared_node的输出是否连接到gather的直连输出节点
    for (const auto &shared_out : shared_node->GetOutDataNodes()) {
      if (gather_direct_outputs.find(shared_out) != gather_direct_outputs.end()) {
        // 发现：shared_node既与Gather共享输入（水平），又输出到Gather的输出节点（垂直）
        has_complex_fusion = true;

        // 4. 在这种复杂场景下，检查shared_node（elem）是否有连接broadcast节点
        if (HasBroadcastInInputPath(shared_node)) {
          GELOGI("Gather %s and node %s have both horizontal and vertical fusion (share inputs and output "
                 "to same nodes), but node %s has broadcast in its input path. Reject fusion to prevent "
                 "broadcast from being incorrectly copied to Gather.",
                 node1->GetNamePtr(), shared_node->GetNamePtr(), shared_node->GetNamePtr());
          return false;
        }
      }
    }
  }

  for (const auto &subgraph_link : node_fuse_info.GetNode1ToNode2LinkMap()) {
    std::vector<ViewOpAttrInfo> attr_infos;
    if (!BackendUtils::CurNodeInputIsSimplestLoad(node2, subgraph_link.second, attr_infos)) {
      return false;
    }
  }
  return true;
}

bool GatherFusionStrategy::HasBroadcastInInputPath(const NodePtr &node) {
  if (node == nullptr) {
    return false;
  }

  // 检查节点的每个输入
  for (uint32_t i = 0; i < node->GetAllInDataAnchors().size(); i++) {
    auto in_anchor = node->GetInDataAnchor(i);
    GE_ASSERT_NOTNULL(in_anchor);
    auto peer_out = in_anchor->GetPeerOutAnchor();
    if (peer_out == nullptr) continue;

    auto in_node = peer_out->GetOwnerNode();
    if (in_node == nullptr) continue;

    // 如果输入节点是Broadcast类型，返回true
    if (in_node->GetType() == kBroadcastType) {
      GELOGD("Found broadcast node %s in input path of node %s", in_node->GetNamePtr(), node->GetNamePtr());
      return true;
    }

    // 递归检查输入节点的输入路径
    if (HasBroadcastInInputPath(in_node)) {
      return true;
    }
  }

  return false;
}

REGISTER_FUSION_STRATEGY(GatherFusionStrategy, loop::FuseType::kGather);
}  // namespace ge

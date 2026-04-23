/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pre_process/scalar_broadcast_insert.h"

#include <string>
#include <vector>

#include "ascir_ops.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h"
#include "pre_process/pre_process_utils.h"
#include "ascgen_log.h"

namespace optimize::pre_process {
namespace {
ge::NodePtr BuildBroadcastNode(ge::AscGraph &asc_graph, const ge::NodePtr &scalar_node) {
  ge::OpDescBuilder builder(std::string(scalar_node->GetName()) + "_broadcast",
                            ge::ascir_op::Broadcast::Type);
  builder.AddInput("x");
  builder.AddOutput("y");
  auto op_desc = builder.Build();
  GE_ASSERT_NOTNULL(op_desc);
  op_desc->AppendIrInput("x", ge::kIrInputRequired);
  op_desc->AppendIrOutput("y", ge::kIrOutputRequired);
  auto op = std::make_shared<ge::Operator>(ge::OpDescUtils::CreateOperatorFromOpDesc(op_desc));
  GE_ASSERT_NOTNULL(op);
  return asc_graph.AddNode(*op);
}

bool IsSkipDownstreamType(const ge::NodePtr &node) {
  const auto &type = node->GetType();
  return type == ge::ascir_op::Broadcast::Type || type == ge::ascir_op::Data::Type ||
         type == ge::ascir_op::Output::Type;
}

Status InsertBroadcastAfterScalar(ge::AscGraph &asc_graph, const ge::NodePtr &scalar_node) {
  auto out_anchor = scalar_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_anchor);
  auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
  if (peer_in_anchors.empty()) {
    return ge::SUCCESS;
  }

  // 分离 compute 下游和 skip 下游，只对 compute 下游插 broadcast
  std::vector<ge::InDataAnchorPtr> compute_anchors;
  for (const auto &peer_in_anchor: peer_in_anchors) {
    GE_ASSERT_NOTNULL(peer_in_anchor);
    auto downstream = peer_in_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(downstream);
    if (!IsSkipDownstreamType(downstream)) {
      compute_anchors.push_back(peer_in_anchor);
    }
  }
  if (compute_anchors.empty()) {
    GELOGD("scalar %s all downstreams are skip types, no need to insert broadcast.", scalar_node->GetName().c_str());
    return ge::SUCCESS;
  }

  // 创建 broadcast 节点
  auto b_node = BuildBroadcastNode(asc_graph, scalar_node);
  GE_ASSERT_NOTNULL(b_node);
  GE_ASSERT_SUCCESS(b_node->SetOwnerComputeGraph(ge::AscGraphUtils::GetComputeGraph(asc_graph)));

  // 逐条边操作：只将 scalar->compute 改为 scalar->broadcast->compute
  // skip 类型下游（Broadcast/Data/Output）保持 scalar 直连不变
  auto b_out_anchor = b_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(b_out_anchor);
  for (const auto &compute_anchor: compute_anchors) {
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(out_anchor, compute_anchor));
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(b_out_anchor, compute_anchor));
  }
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(out_anchor, b_node->GetInDataAnchor(0)));

  // 复制 dtype
  const auto scalar_opdesc = scalar_node->GetOpDesc();
  GE_ASSERT_NOTNULL(scalar_opdesc);
  const auto scalar_output_desc = scalar_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(scalar_output_desc);

  const auto b_opdesc = b_node->GetOpDesc();
  GE_ASSERT_NOTNULL(b_opdesc);
  auto b_output_desc = b_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(b_output_desc);
  b_output_desc->SetDataType(scalar_output_desc->GetDataType());

  // 复制 tensor attrs（如果有的话）
  const auto scalar_tensor_attr = scalar_output_desc->GetAttrsGroup<ge::AscTensorAttr>();
  if (scalar_tensor_attr != nullptr) {
    auto b_tensor_attr = b_output_desc->GetOrCreateAttrsGroup<ge::AscTensorAttr>();
    GE_ASSERT_NOTNULL(b_tensor_attr);
    b_tensor_attr->axis = scalar_tensor_attr->axis;
    b_tensor_attr->repeats = scalar_tensor_attr->repeats;
    b_tensor_attr->strides = scalar_tensor_attr->strides;
  }

  // 复制 node attrs（如果有的话）
  const auto scalar_node_attr = scalar_opdesc->GetAttrsGroup<ge::AscNodeAttr>();
  if (scalar_node_attr != nullptr) {
    auto b_node_attr = b_opdesc->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
    GE_ASSERT_NOTNULL(b_node_attr);
    b_node_attr->sched.axis = scalar_node_attr->sched.axis;
  }

  GELOGI("insert broadcast %s after scalar %s in graph %s.", b_node->GetName().c_str(),
         scalar_node->GetName().c_str(), asc_graph.GetName().c_str());
  return ge::SUCCESS;
}
} // namespace

ge::Status InsertBroadcastAfterScalarForAscGraph(ge::AscGraph &asc_graph) {
  // 先收集所有 scalar 节点，避免遍历中修改
  std::vector<ge::NodePtr> scalar_nodes;
  for (const auto &node: asc_graph.GetAllNodes()) {
    if (node->GetType() == ge::ascir_op::Scalar::Type) {
      scalar_nodes.push_back(node);
    }
  }

  for (const auto &scalar_node: scalar_nodes) {
    GE_ASSERT_SUCCESS(InsertBroadcastAfterScalar(asc_graph, scalar_node));
  }

  // 重新拓扑排序
  pre_process::TopologicalSorting(ge::AscGraphUtils::GetComputeGraph(asc_graph));
  return ge::SUCCESS;
}
} // namespace optimize::pre_process

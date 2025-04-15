/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_FALLBACK_SCALAR_H
#define AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_FALLBACK_SCALAR_H

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "post_process/post_process_util.h"
#include "adaption_fallback_load.h"

namespace ge {
namespace asc_adapt {
inline bool IsInScalarFallbackBlackList(const NodePtr &node) {
  if (node->GetType() == kAddType || node->GetType() == kMulType || node->GetType() == kMulsType) {
    return true;
  }
  return false;
}
inline Status FallbackScalar(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  for (const auto &node : asc_graph.GetAllNodes()) {
    if (node->GetType() != kScalarType) {
      continue;
    }
    auto out_nodes = node->GetOutNodes();
    // scalar直接链接store不需要修改类型
    if (out_nodes.size() != 1U) {
      GELOGW("scalar(%s) link mul nodes, don't fallback.", node->GetName().c_str());
      continue;
    }
    auto next_node = out_nodes.at(0);
    // 考虑白名单，比如add/mul这些输入是scalar的不加broadcast，其他的默认加，目前没有想到除了store外后端不支持的场景，先只处理store
    if (IsInScalarFallbackBlackList(next_node)) {
      continue;
    }
    const auto store_node_opdesc = next_node->GetOpDesc();
    GE_ASSERT_NOTNULL(store_node_opdesc);
    const auto store_node_attr = store_node_opdesc->GetAttrsGroup<AscNodeAttr>();
    GE_ASSERT_NOTNULL(store_node_attr);

    const auto store_output_tensor_desc = store_node_opdesc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(store_output_tensor_desc);
    auto store_output_attr = store_output_tensor_desc->GetAttrsGroup<AscTensorAttr>();
    GE_ASSERT_NOTNULL(store_output_attr);

    const auto current_broadcast_axis = store_output_attr->axis;
    auto current_broadcast_repeats = store_output_attr->repeats;
    auto current_broadcast_strides = store_output_attr->strides;

    auto broadcast_info = current_broadcast_axis;
    const auto peer_node_opdesc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(peer_node_opdesc);
    GE_ASSERT_SUCCESS(asc_adapt::UpdateTopoId(asc_graph, node, broadcast_info.size()));
    auto current_topo_id = peer_node_opdesc->GetId() + broadcast_info.size();
    auto store_dtype = store_output_tensor_desc->GetDataType();

    GE_ASSERT_TRUE(broadcast_info.size() > 0U);
    for (auto index = broadcast_info.size(); index > 0U; index--) {
      const auto b_node = asc_adapt::CreateBroadcastNode(asc_graph, node, broadcast_info, index - 1U);
      GE_ASSERT_NOTNULL(b_node);
      GE_ASSERT_SUCCESS(asc_adapt::ConnectBroadcastNodeToStore(next_node, b_node));
      GE_ASSERT_SUCCESS(asc_adapt::UpdateBroadcastNodeAttrs(b_node, current_broadcast_axis, current_broadcast_repeats,
                                                            current_broadcast_strides, broadcast_info[index - 1U]));
      GE_ASSERT_SUCCESS(asc_adapt::UpdateBroadcastNodeSchedInfo(b_node, store_node_attr->sched.axis));
      GE_ASSERT_SUCCESS(asc_adapt::UpdateBroadcastNodeTopoInfo(b_node, current_topo_id));
      GE_ASSERT_SUCCESS(asc_adapt::FromDtypeToOtherDtype(b_node, DT_FLOAT, store_dtype));
      current_topo_id--;
    }
  }
  // 给ascGraph的节点按照topo id排序，补轴以及后端依赖排序后的节点顺序
  asc_adapt::TopologicalSorting(AscGraphUtils::GetComputeGraph(asc_graph));
  return SUCCESS;
}

inline Status FallbackScalarToBroadcast(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, FallbackScalar, "fallback_scalar"));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_FALLBACK_SCALAR_H

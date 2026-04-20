/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/stream/dag_adapter.h"

namespace minidag {

std::shared_ptr<DAGGraph> DAGAdapter::FromGEGraph(const ge::ConstGraphPtr& ge_graph) {
  if (ge_graph == nullptr) {
    return nullptr;
  }

  // 1. 获取图名称
  ge::AscendString name;
  (void)ge_graph->GetName(name);
  auto dag = std::make_shared<DAGGraph>(name.GetString());

  // 2. 转换节点（并设置topo_id）
  ConvertNodes(ge_graph, *dag);

  // 3. 转换边（数据边和控制边）
  ConvertEdges(ge_graph, *dag);

  return dag;
}

void DAGAdapter::ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  auto gnodes = ge_graph->GetAllNodes();  // GE已按拓扑序返回，返回 std::vector<GNode>
  int64_t topo_id = 0;

  for (const auto& gnode : gnodes) {
    ge::AscendString name, type;
    (void)gnode.GetName(name);
    (void)gnode.GetType(type);

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      continue;  // 跳过重复节点
    }

    // 直接使用GE的拓扑序作为topo_id
    dag_node->SetTopoId(topo_id++);
  }
}

void DAGAdapter::ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  for (const auto& gnode : ge_graph->GetAllNodes()) {
    ge::AscendString src_name;
    (void)gnode.GetName(src_name);
    auto src_node = dag.FindNode(src_name.GetString());
    if (src_node == nullptr) {
      continue;
    }

    // 转换数据边
    for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
      auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
      for (const auto& [dst_gnode, dst_port] : dst_pairs) {
        if (dst_gnode == nullptr) {
          continue;
        }
        ge::AscendString dst_name;
        (void)dst_gnode->GetName(dst_name);
        auto dst_node = dag.FindNode(dst_name.GetString());
        if (dst_node == nullptr) {
          continue;
        }

        (void)dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
      }
    }

    // 转换控制边
    for (const auto& dst_gnode : gnode.GetOutControlNodes()) {
      if (dst_gnode == nullptr) {
        continue;
      }
      ge::AscendString dst_name;
      (void)dst_gnode->GetName(dst_name);
      auto dst_node = dag.FindNode(dst_name.GetString());
      if (dst_node == nullptr) {
        continue;
      }

      // 控制边：src_port = -1, dst_port = -1
      (void)dag.AddEdge(src_node, -1, dst_node, -1);
    }
  }
}

ge::graphStatus DAGAdapter::RefreshStreamIdsToGE(
    const DAGGraph& dag,
    const ge::ConstGraphPtr& ge_graph,
    ge::StreamPassContext& context) {

  if (ge_graph == nullptr) {
    return ge::GRAPH_FAILED;
  }

  for (const auto& dag_node : dag.GetAllNodes()) {
    // 通过节点名称查找GE GNode
    ge::AscendString node_name(dag_node->GetName().c_str());
    auto gnode = ge_graph->FindNodeByName(node_name);

    if (gnode == nullptr) {
      continue;  // 节点未找到，可能被优化删除
    }

    int64_t stream_id = dag_node->GetStreamId();
    if (stream_id == INVALID_STREAM_ID) {
      continue;  // 未分配stream
    }

    // 设置到GE
    auto ret = context.SetStreamId(*gnode, stream_id);
    if (ret != ge::GRAPH_SUCCESS) {
      return ret;
    }
  }

  return ge::GRAPH_SUCCESS;
}

}  // namespace minidag
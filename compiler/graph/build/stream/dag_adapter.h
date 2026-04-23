/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_STREAM_DAG_ADAPTER_H_
#define GE_GRAPH_BUILD_STREAM_DAG_ADAPTER_H_

#include <memory>

#include "graph/build/dag/dag_graph.h"
#include "external/register/register_custom_pass.h"

namespace minidag {

class DAGAdapter {
 public:
  // 将 minidag graphStatus 转换为 ge::graphStatus
  static ge::graphStatus ToGEStatus(graphStatus status);

  // 从GE Graph转换到DAGGraph
  // 转换所有节点（按GE拓扑序）和所有边（数据边+控制边）
  static std::shared_ptr<DAGGraph> FromGEGraph(const ge::ConstGraphPtr& ge_graph);

  // 将DAGGraph的stream ID刷新到GE Graph
  // 通过FindNodeByName查找GNode，设置stream ID
  static ge::graphStatus RefreshStreamIdsToGE(
      const DAGGraph& dag,
      const ge::ConstGraphPtr& ge_graph,
      ge::StreamPassContext& context);

  // 禁止实例化
  DAGAdapter() = delete;

 private:
  // 转换节点：提取名称/类型，设置topo_id
  static void ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
  // 转换边：数据边（保留端口）+控制边（port=-1）
  static void ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_STREAM_DAG_ADAPTER_H_
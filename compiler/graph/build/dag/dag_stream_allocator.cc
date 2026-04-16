/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_stream_allocator.h"

namespace minidag {

void DagStreamAllocator::ByTopological(DAGGraph& graph, int32_t max_streams) {
  // GetAllNodes() 已按拓扑序排列（FromGEGraph时按GE拓扑序添加）
  auto all_nodes = graph.GetAllNodes();
  int64_t stream_counter = 0;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      // Data和NetOutput固定分配到stream 0
      node->SetStreamId(0);
    } else {
      // 其他节点循环分配到 1, 2, ..., max_streams
      int64_t stream_id = (stream_counter % static_cast<int64_t>(max_streams)) + 1;
      node->SetStreamId(stream_id);
      stream_counter++;
    }
  }
}

void DagStreamAllocator::Apply(DAGGraph& graph, StreamAllocFunc func) {
  if (func != nullptr) {
    func(graph);
  }
}

bool DagStreamAllocator::IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node) {
  if (node == nullptr) {
    return false;
  }
  auto type = node->GetType();
  return (type == "Data" || type == "NetOutput");
}

}  // namespace minidag
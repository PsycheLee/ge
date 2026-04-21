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

void DagStreamAllocator::ByTopological(DAGGraph& graph, StreamAllocConfig& config) {
  // GetAllNodes() 已按拓扑序排列（FromGEGraph时按GE拓扑序添加）
  auto all_nodes = graph.GetAllNodes();
  int64_t max_allowed = config.max_stream_id;
  int64_t stream_counter = 0;
  int64_t max_used = 0;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      // Data和NetOutput固定分配到stream 0
      node->SetStreamId(0);
    } else {
      int64_t stream_id;
      if (max_allowed < 0) {
        // 无上限：自由分配 1, 2, 3, ...
        stream_id = stream_counter + 1;
      } else {
        // 有上限：收敛到允许范围 0, 1, ..., max_allowed
        stream_id = (stream_counter % (max_allowed + 1));
      }
      node->SetStreamId(stream_id);
      max_used = std::max(max_used, stream_id);
      stream_counter++;
    }
  }
  config.required_streams = max_used + 1;  // stream id 从 0 开始计数
}

void DagStreamAllocator::Apply(DAGGraph& graph,
                                StreamAllocFunc func,
                                StreamAllocConfig& config) {
  if (func != nullptr) {
    func(graph, config);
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
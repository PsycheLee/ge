/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_DAG_STREAM_ALLOCATOR_H_
#define MINIDAG_DAG_STREAM_ALLOCATOR_H_

#include <cstdint>
#include <functional>
#include <memory>

#include "graph/build/dag/dag_graph.h"

namespace minidag {

// 流分配回调类型（用于自定义算法验证）
using StreamAllocFunc = std::function<void(DAGGraph&)>;

class DagStreamAllocator {
 public:
  // 内置策略：拓扑序轮询分配
  // max_streams: 最大流数量（Data/NetOutput固定stream 0，其他节点循环分配1..max_streams）
  static void ByTopological(DAGGraph& graph, int32_t max_streams);

  // 自定义回调：用于新算法验证
  static void Apply(DAGGraph& graph, StreamAllocFunc func);

  // 禁止实例化
  DagStreamAllocator() = delete;

 private:
  // 判断是否为Data或NetOutput节点（固定分配stream 0）
  static bool IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node);
};

}  // namespace minidag

#endif  // MINIDAG_DAG_STREAM_ALLOCATOR_H_
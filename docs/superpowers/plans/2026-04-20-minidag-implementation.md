# MiniDAG 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 实现无GE依赖的DAG数据结构和GE转换Adapter，支持拓扑序流分配策略验证。

**架构：** 分层架构 - 核心层（compiler/graph/build/dag/）无GE依赖，Adapter层（compiler/graph/build/stream/）依赖GE进行双向转换，统一编译到libge_compiler.so。

**技术栈：** C++17, std::shared_ptr/weak_ptr, unordered_map/vector, GoogleTest

---

## 文件结构

### 核心层（无GE依赖）- compiler/graph/build/dag/

| 文件 | 职责 |
|-----|------|
| `dag_types.h` | 类型定义：graphStatus枚举、INVALID_STREAM_ID/INVALID_TOPO_ID常量 |
| `dag_edge.h` | DAGEdge类：边数据结构，存储src/dst节点weak_ptr引用和端口信息 |
| `dag_node.h` | DAGNode类：节点数据结构，存储名称/类型/stream_id/topo_id/边引用 |
| `dag_graph.h` | DAGGraph类：图容器，管理节点（unordered_map）和边（vector）生命周期 |
| `dag_stream_allocator.h` | DagStreamAllocator类：静态流分配算法（ByTopological、Apply） |

### Adapter层（依赖GE）- compiler/graph/build/stream/

| 文件 | 职责 |
|-----|------|
| `dag_adapter.h` | DAGAdapter类：静态方法FromGEGraph（GE→DAG）、RefreshStreamIdsToGE（DAG→GE） |

### 测试文件 - tests/ge/

| 文件 | 职责 |
|-----|------|
| `tests/ge/ut/ge/graph/build/dag/dag_graph_test.cc` | 核心层UT：节点/边添加、连接验证、控制边处理 |
| `tests/ge/ut/ge/graph/build/dag/stream_allocator_test.cc` | 核心层UT：拓扑序分配、自定义回调验证 |

---

## Phase 1: 头文件实现（数据结构）

---

### 任务 1：创建目录结构

**目标：** 创建核心层和测试目录

**文件：**
- 创建目录：`compiler/graph/build/dag/`
- 创建目录：`tests/ge/ut/ge/graph/build/dag/`

- [ ] **步骤 1：创建核心层目录**

```bash
mkdir -p compiler/graph/build/dag
```

- [ ] **步骤 2：创建测试目录**

```bash
mkdir -p tests/ge/ut/ge/graph/build/dag
```

- [ ] **步骤 3：验证目录创建**

```bash
ls -la compiler/graph/build/dag
ls -la tests/ge/ut/ge/graph/build/dag
```

预期：两个目录都已创建

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/dag tests/ge/ut/ge/graph/build/dag
git commit -m "chore: create minidag directory structure"
```

---

### 任务 2：实现 dag_types.h

**目标：** 定义核心类型和常量，完全独立于GE

**文件：**
- 创建：`compiler/graph/build/dag/dag_types.h`

- [ ] **步骤 1：编写 dag_types.h**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_TYPES_H_
#define MINIDAG_TYPES_H_

#include <cstdint>

namespace minidag {

// 状态码（完全独立定义，不使用GE的graphStatus）
enum class graphStatus {
  SUCCESS = 0,
  FAILED = 1,
  INVALID_NODE = 2,
  INVALID_EDGE = 3,
  DUPLICATE_NODE = 4,
  NODE_NOT_FOUND = 5
};

// 常量定义
constexpr int64_t INVALID_STREAM_ID = -1;
constexpr int64_t INVALID_TOPO_ID = -1;

}  // namespace minidag

#endif  // MINIDAG_TYPES_H_
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_types.h
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_types.h
git commit -m "feat(minidag): add dag_types.h with graphStatus and constants"
```

---

### 任务 3：实现 dag_edge.h

**目标：** 定义边数据结构，使用weak_ptr引用节点避免循环引用

**依赖：** dag_types.h, dag_node.h（前置声明）

**文件：**
- 创建：`compiler/graph/build/dag/dag_edge.h`

- [ ] **步骤 1：编写 dag_edge.h**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_DAG_EDGE_H_
#define MINIDAG_DAG_EDGE_H_

#include <cstdint>
#include <memory>
#include <string>

#include "graph/build/dag/dag_types.h"

namespace minidag {

// 前置声明
class DAGNode;

class DAGEdge {
 public:
  DAGEdge(std::shared_ptr<DAGNode> src_node, int32_t src_port,
          std::shared_ptr<DAGNode> dst_node, int32_t dst_port);

  // 获取源节点（通过weak_ptr.lock()）
  std::shared_ptr<DAGNode> GetSrcNode() const;
  // 获取源端口
  int32_t GetSrcPort() const;
  // 获取目标节点
  std::shared_ptr<DAGNode> GetDstNode() const;
  // 获取目标端口
  int32_t GetDstPort() const;

 private:
  std::weak_ptr<DAGNode> src_node_;  // 节点由Graph管理生命周期
  std::weak_ptr<DAGNode> dst_node_;
  int32_t src_port_;
  int32_t dst_port_;
};

}  // namespace minidag

#endif  // MINIDAG_DAG_EDGE_H_
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_edge.h
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_edge.h
git commit -m "feat(minidag): add dag_edge.h with DAGEdge class"
```

---

### 任务 4：实现 dag_node.h

**目标：** 定义节点数据结构，支持stream_id、topo_id、成本信息、边访问

**依赖：** dag_types.h, dag_edge.h

**文件：**
- 创建：`compiler/graph/build/dag/dag_node.h`

- [ ] **步骤 1：编写 dag_node.h**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_DAG_NODE_H_
#define MINIDAG_DAG_NODE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <functional>

#include "graph/build/dag/dag_types.h"
#include "graph/build/dag/dag_edge.h"

namespace minidag {

// 成本信息结构（预留接口，MVP不填充实际数据）
struct NodeCost {
  size_t compute_cycles = 0;
  size_t memory_usage = 0;
  size_t bandwidth_usage = 0;
  float execution_time = 0.0f;
};

class DAGNode : public std::enable_shared_from_this<DAGNode> {
 public:
  explicit DAGNode(const std::string& name, const std::string& type);

  // 基本信息
  std::string GetName() const;
  std::string GetType() const;

  // 流标识
  int64_t GetStreamId() const;
  void SetStreamId(int64_t stream_id);

  // 拓扑序
  int64_t GetTopoId() const;
  void SetTopoId(int64_t topo_id);

  // 边访问（weak_ptr避免循环引用）
  size_t GetInputCount() const;
  size_t GetOutputCount() const;
  std::vector<std::shared_ptr<DAGEdge>> GetInputEdges() const;
  std::vector<std::shared_ptr<DAGEdge>> GetOutputEdges() const;

  // 节点访问（通过边获取）
  std::vector<std::shared_ptr<DAGNode>> GetInputNodes() const;
  std::vector<std::shared_ptr<DAGNode>> GetOutputNodes() const;

  // 成本信息（预留接口）
  const NodeCost& GetCost() const;
  void SetCost(const NodeCost& cost);

 private:
  std::string name_;
  std::string type_;
  int64_t stream_id_ = INVALID_STREAM_ID;
  int64_t topo_id_ = INVALID_TOPO_ID;
  NodeCost cost_;

  std::vector<std::weak_ptr<DAGEdge>> in_edges_;
  std::vector<std::weak_ptr<DAGEdge>> out_edges_;

  friend class DAGGraph;
  void AddInputEdge(const std::shared_ptr<DAGEdge>& edge);
  void AddOutputEdge(const std::shared_ptr<DAGEdge>& edge);
};

}  // namespace minidag

#endif  // MINIDAG_DAG_NODE_H_
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_node.h
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_node.h
git commit -m "feat(minidag): add dag_node.h with DAGNode class"
```

---

### 任务 5：实现 dag_graph.h

**目标：** 定义图容器，管理节点和边生命周期

**依赖：** dag_types.h, dag_node.h, dag_edge.h

**文件：**
- 创建：`compiler/graph/build/dag/dag_graph.h`

- [ ] **步骤 1：编写 dag_graph.h**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_DAG_GRAPH_H_
#define MINIDAG_DAG_GRAPH_H_

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "graph/build/dag/dag_types.h"
#include "graph/build/dag/dag_node.h"
#include "graph/build/dag/dag_edge.h"

namespace minidag {

class DAGGraph {
 public:
  explicit DAGGraph(const std::string& name);

  // 基本信息
  std::string GetName() const;
  size_t GetNodeCount() const;
  size_t GetEdgeCount() const;

  // 节点操作
  std::shared_ptr<DAGNode> AddNode(const std::string& name, const std::string& type);
  std::shared_ptr<DAGNode> FindNode(const std::string& name) const;
  // 按添加顺序返回（FromGEGraph时按GE拓扑序添加）
  std::vector<std::shared_ptr<DAGNode>> GetAllNodes() const;

  // 边操作
  graphStatus AddEdge(std::shared_ptr<DAGNode> src, int32_t src_port,
                      std::shared_ptr<DAGNode> dst, int32_t dst_port);
  std::vector<std::shared_ptr<DAGEdge>> GetAllEdges() const;

  // 输入输出节点（Data和NetOutput类型）
  std::vector<std::shared_ptr<DAGNode>> GetInputNodes() const;
  std::vector<std::shared_ptr<DAGNode>> GetOutputNodes() const;

 private:
  std::string name_;
  // 按名索引，提供O(1)查找
  std::unordered_map<std::string, std::shared_ptr<DAGNode>> nodes_;
  // 图持有边生命周期
  std::vector<std::shared_ptr<DAGEdge>> edges_;
  // 节点添加顺序（用于GetAllNodes返回）
  std::vector<std::string> node_order_;
};

}  // namespace minidag

#endif  // MINIDAG_DAG_GRAPH_H_
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_graph.h
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_graph.h
git commit -m "feat(minidag): add dag_graph.h with DAGGraph class"
```

---

### 任务 6：实现 dag_stream_allocator.h

**目标：** 定义流分配器静态方法

**依赖：** dag_graph.h

**文件：**
- 创建：`compiler/graph/build/dag/dag_stream_allocator.h`

- [ ] **步骤 1：编写 dag_stream_allocator.h**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_STREAM_ALLOCATOR_H_
#define MINIDAG_STREAM_ALLOCATOR_H_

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

#endif  // MINIDAG_STREAM_ALLOCATOR_H_
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_stream_allocator.h
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.h
git commit -m "feat(minidag): add dag_stream_allocator.h with DagStreamAllocator class"
```

---

### 任务 7：实现 dag_adapter.h

**目标：** 定义GE转换适配器，依赖GE头文件

**依赖：** dag_graph.h, GE compute_graph.h

**文件：**
- 创建：`compiler/graph/build/stream/dag_adapter.h`

- [ ] **步骤 1：编写 dag_adapter.h**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "graph/compute_graph.h"

namespace minidag {

class DAGAdapter {
 public:
  // 从GE Graph转换到DAGGraph
  // 转换所有节点（按GE拓扑序）和所有边（数据边+控制边）
  static std::shared_ptr<DAGGraph> FromGEGraph(const ge::ConstGraphPtr& ge_graph);

  // 将DAGGraph的stream ID刷新到GE Graph
  // 通过FindNodeByName查找GNode，设置stream ID
  static ge::Status RefreshStreamIdsToGE(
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
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/stream/dag_adapter.h
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.h
git commit -m "feat(minidag): add dag_adapter.h with DAGAdapter class"
```

---

## Phase 2: 源文件实现

---

### 任务 8：实现 dag_edge.cc

**目标：** 实现DAGEdge构造函数和getter方法

**文件：**
- 创建：`compiler/graph/build/dag/dag_edge.cc`

- [ ] **步骤 1：编写 dag_edge.cc**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_edge.h"
#include "graph/build/dag/dag_node.h"

namespace minidag {

DAGEdge::DAGEdge(std::shared_ptr<DAGNode> src_node, int32_t src_port,
                 std::shared_ptr<DAGNode> dst_node, int32_t dst_port)
    : src_node_(src_node),
      dst_node_(dst_node),
      src_port_(src_port),
      dst_port_(dst_port) {}

std::shared_ptr<DAGNode> DAGEdge::GetSrcNode() const {
  return src_node_.lock();
}

int32_t DAGEdge::GetSrcPort() const {
  return src_port_;
}

std::shared_ptr<DAGNode> DAGEdge::GetDstNode() const {
  return dst_node_.lock();
}

int32_t DAGEdge::GetDstPort() const {
  return dst_port_;
}

}  // namespace minidag
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_edge.cc
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_edge.cc
git commit -m "feat(minidag): implement dag_edge.cc"
```

---

### 任务 9：实现 dag_node.cc

**目标：** 实现DAGNode构造函数和所有getter/setter方法

**文件：**
- 创建：`compiler/graph/build/dag/dag_node.cc`

- [ ] **步骤 1：编写 dag_node.cc**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_node.h"
#include "graph/build/dag/dag_edge.h"

namespace minidag {

DAGNode::DAGNode(const std::string& name, const std::string& type)
    : name_(name), type_(type) {}

std::string DAGNode::GetName() const {
  return name_;
}

std::string DAGNode::GetType() const {
  return type_;
}

int64_t DAGNode::GetStreamId() const {
  return stream_id_;
}

void DAGNode::SetStreamId(int64_t stream_id) {
  stream_id_ = stream_id;
}

int64_t DAGNode::GetTopoId() const {
  return topo_id_;
}

void DAGNode::SetTopoId(int64_t topo_id) {
  topo_id_ = topo_id;
}

size_t DAGNode::GetInputCount() const {
  return in_edges_.size();
}

size_t DAGNode::GetOutputCount() const {
  return out_edges_.size();
}

std::vector<std::shared_ptr<DAGEdge>> DAGNode::GetInputEdges() const {
  std::vector<std::shared_ptr<DAGEdge>> edges;
  for (const auto& weak_edge : in_edges_) {
    auto edge = weak_edge.lock();
    if (edge != nullptr) {
      edges.push_back(edge);
    }
  }
  return edges;
}

std::vector<std::shared_ptr<DAGEdge>> DAGNode::GetOutputEdges() const {
  std::vector<std::shared_ptr<DAGEdge>> edges;
  for (const auto& weak_edge : out_edges_) {
    auto edge = weak_edge.lock();
    if (edge != nullptr) {
      edges.push_back(edge);
    }
  }
  return edges;
}

std::vector<std::shared_ptr<DAGNode>> DAGNode::GetInputNodes() const {
  std::vector<std::shared_ptr<DAGNode>> nodes;
  for (const auto& edge : GetInputEdges()) {
    auto node = edge->GetSrcNode();
    if (node != nullptr) {
      nodes.push_back(node);
    }
  }
  return nodes;
}

std::vector<std::shared_ptr<DAGNode>> DAGNode::GetOutputNodes() const {
  std::vector<std::shared_ptr<DAGNode>> nodes;
  for (const auto& edge : GetOutputEdges()) {
    auto node = edge->GetDstNode();
    if (node != nullptr) {
      nodes.push_back(node);
    }
  }
  return nodes;
}

const NodeCost& DAGNode::GetCost() const {
  return cost_;
}

void DAGNode::SetCost(const NodeCost& cost) {
  cost_ = cost;
}

void DAGNode::AddInputEdge(const std::shared_ptr<DAGEdge>& edge) {
  in_edges_.push_back(edge);
}

void DAGNode::AddOutputEdge(const std::shared_ptr<DAGEdge>& edge) {
  out_edges_.push_back(edge);
}

}  // namespace minidag
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_node.cc
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_node.cc
git commit -m "feat(minidag): implement dag_node.cc"
```

---

### 任务 10：实现 dag_graph.cc

**目标：** 实现DAGGraph所有方法

**文件：**
- 创建：`compiler/graph/build/dag/dag_graph.cc`

- [ ] **步骤 1：编写 dag_graph.cc**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_graph.h"

namespace minidag {

DAGGraph::DAGGraph(const std::string& name) : name_(name) {}

std::string DAGGraph::GetName() const {
  return name_;
}

size_t DAGGraph::GetNodeCount() const {
  return nodes_.size();
}

size_t DAGGraph::GetEdgeCount() const {
  return edges_.size();
}

std::shared_ptr<DAGNode> DAGGraph::AddNode(const std::string& name, const std::string& type) {
  if (nodes_.find(name) != nodes_.end()) {
    // 节点已存在，返回nullptr
    return nullptr;
  }

  auto node = std::make_shared<DAGNode>(name, type);
  nodes_[name] = node;
  node_order_.push_back(name);
  return node;
}

std::shared_ptr<DAGNode> DAGGraph::FindNode(const std::string& name) const {
  auto it = nodes_.find(name);
  if (it != nodes_.end()) {
    return it->second;
  }
  return nullptr;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetAllNodes() const {
  std::vector<std::shared_ptr<DAGNode>> result;
  for (const auto& name : node_order_) {
    auto it = nodes_.find(name);
    if (it != nodes_.end()) {
      result.push_back(it->second);
    }
  }
  return result;
}

graphStatus DAGGraph::AddEdge(std::shared_ptr<DAGNode> src, int32_t src_port,
                               std::shared_ptr<DAGNode> dst, int32_t dst_port) {
  if (src == nullptr || dst == nullptr) {
    return graphStatus::INVALID_NODE;
  }

  auto edge = std::make_shared<DAGEdge>(src, src_port, dst, dst_port);
  edges_.push_back(edge);

  // 更新节点的边引用
  src->AddOutputEdge(edge);
  dst->AddInputEdge(edge);

  return graphStatus::SUCCESS;
}

std::vector<std::shared_ptr<DAGEdge>> DAGGraph::GetAllEdges() const {
  return edges_;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetInputNodes() const {
  std::vector<std::shared_ptr<DAGNode>> result;
  for (const auto& node : GetAllNodes()) {
    if (node->GetType() == "Data") {
      result.push_back(node);
    }
  }
  return result;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetOutputNodes() const {
  std::vector<std::shared_ptr<DAGNode>> result;
  for (const auto& node : GetAllNodes()) {
    if (node->GetType() == "NetOutput") {
      result.push_back(node);
    }
  }
  return result;
}

}  // namespace minidag
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_graph.cc
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_graph.cc
git commit -m "feat(minidag): implement dag_graph.cc"
```

---

### 任务 11：实现 dag_stream_allocator.cc

**目标：** 实现拓扑序流分配算法和自定义回调

**文件：**
- 创建：`compiler/graph/build/dag/dag_stream_allocator.cc`

- [ ] **步骤 1：编写 dag_stream_allocator.cc**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/dag/dag_stream_allocator.cc
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.cc
git commit -m "feat(minidag): implement dag_stream_allocator.cc"
```

---

### 任务 12：实现 dag_adapter.cc

**目标：** 实现GE Graph到DAGGraph的双向转换

**文件：**
- 创建：`compiler/graph/build/stream/dag_adapter.cc`

- [ ] **步骤 1：编写 dag_adapter.cc**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
  auto gnodes = ge_graph->GetAllNodes();  // GE已按拓扑序返回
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

ge::Status DAGAdapter::RefreshStreamIdsToGE(
    const DAGGraph& dag,
    const ge::ConstGraphPtr& ge_graph,
    ge::StreamPassContext& context) {

  if (ge_graph == nullptr) {
    return ge::FAILED;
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

  return ge::SUCCESS;
}

}  // namespace minidag
```

- [ ] **步骤 2：验证文件创建**

```bash
cat compiler/graph/build/stream/dag_adapter.cc
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "feat(minidag): implement dag_adapter.cc"
```

---

## Phase 3: CMake编译配置

---

### 任务 13：更新 compiler/CMakeLists.txt

**目标：** 将MiniDAG源文件添加到COMPILER_SRC_LIST

**文件：**
- 修改：`compiler/CMakeLists.txt`

- [ ] **步骤 1：在COMPILER_SRC_LIST中添加MiniDAG源文件**

在 `"graph/build/stream/stream_utils.cc"` 行后添加：

```cmake
    "graph/build/dag/dag_node.cc"
    "graph/build/dag/dag_edge.cc"
    "graph/build/dag/dag_graph.cc"
    "graph/build/dag/dag_stream_allocator.cc"
    "graph/build/stream/dag_adapter.cc"
```

完整修改：在第124行 `"graph/build/stream/stream_utils.cc"` 后插入上述5行。

- [ ] **步骤 2：验证修改**

```bash
grep -n "dag" compiler/CMakeLists.txt | head -10
```

预期：看到新增的dag相关行

- [ ] **步骤 3：Commit**

```bash
git add compiler/CMakeLists.txt
git commit -m "feat(minidag): add minidag sources to COMPILER_SRC_LIST"
```

---

## Phase 4: 单元测试实现

---

### 任务 14：实现核心层 UT 测试

**目标：** 编写核心层单元测试，验证节点/边添加、流分配算法

**文件：**
- 创建：`tests/ge/ut/ge/graph/build/dag/dag_test.cc`

- [ ] **步骤 1：编写 dag_test.cc**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include <string>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_node.h"
#include "graph/build/dag/dag_edge.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_types.h"

namespace minidag {

class DAGGraphTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// 测试节点添加基本功能
TEST_F(DAGGraphTest, AddNodeBasic) {
  DAGGraph graph("test_graph");

  auto node1 = graph.AddNode("node1", "Relu");
  ASSERT_NE(node1, nullptr);
  EXPECT_EQ(node1->GetName(), "node1");
  EXPECT_EQ(node1->GetType(), "Relu");
  EXPECT_EQ(node1->GetStreamId(), INVALID_STREAM_ID);
  EXPECT_EQ(node1->GetTopoId(), INVALID_TOPO_ID);

  EXPECT_EQ(graph.GetNodeCount(), 1);
}

// 测试重复节点添加
TEST_F(DAGGraphTest, AddDuplicateNode) {
  DAGGraph graph("test_graph");

  auto node1 = graph.AddNode("node1", "Relu");
  ASSERT_NE(node1, nullptr);

  // 添加同名节点应返回nullptr
  auto node2 = graph.AddNode("node1", "Conv");
  ASSERT_EQ(node2, nullptr);

  EXPECT_EQ(graph.GetNodeCount(), 1);
}

// 测试节点查找
TEST_F(DAGGraphTest, FindNode) {
  DAGGraph graph("test_graph");

  graph.AddNode("node1", "Relu");
  graph.AddNode("node2", "Conv");

  auto found = graph.FindNode("node1");
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->GetName(), "node1");

  auto not_found = graph.FindNode("node3");
  ASSERT_EQ(not_found, nullptr);
}

// 测试GetAllNodes顺序
TEST_F(DAGGraphTest, GetAllNodesOrder) {
  DAGGraph graph("test_graph");

  graph.AddNode("node1", "Relu");
  graph.AddNode("node2", "Conv");
  graph.AddNode("node3", "MatMul");

  auto all_nodes = graph.GetAllNodes();
  EXPECT_EQ(all_nodes.size(), 3);
  EXPECT_EQ(all_nodes[0]->GetName(), "node1");
  EXPECT_EQ(all_nodes[1]->GetName(), "node2");
  EXPECT_EQ(all_nodes[2]->GetName(), "node3");
}

// 测试数据边添加
TEST_F(DAGGraphTest, AddDataEdge) {
  DAGGraph graph("test_graph");

  auto src = graph.AddNode("src", "Data");
  auto dst = graph.AddNode("dst", "Relu");

  auto ret = graph.AddEdge(src, 0, dst, 0);
  EXPECT_EQ(ret, graphStatus::SUCCESS);
  EXPECT_EQ(graph.GetEdgeCount(), 1);

  // 验证边连接
  auto edges = graph.GetAllEdges();
  EXPECT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0]->GetSrcPort(), 0);
  EXPECT_EQ(edges[0]->GetDstPort(), 0);
}

// 测试控制边添加
TEST_F(DAGGraphTest, AddControlEdge) {
  DAGGraph graph("test_graph");

  auto src = graph.AddNode("src", "Relu");
  auto dst = graph.AddNode("dst", "Conv");

  // 控制边：port = -1
  auto ret = graph.AddEdge(src, -1, dst, -1);
  EXPECT_EQ(ret, graphStatus::SUCCESS);
  EXPECT_EQ(graph.GetEdgeCount(), 1);

  auto edges = graph.GetAllEdges();
  EXPECT_EQ(edges[0]->GetSrcPort(), -1);
  EXPECT_EQ(edges[0]->GetDstPort(), -1);
}

// 测试节点连接关系
TEST_F(DAGGraphTest, NodeConnection) {
  DAGGraph graph("test_graph");

  auto data = graph.AddNode("data", "Data");
  auto relu = graph.AddNode("relu", "Relu");
  auto conv = graph.AddNode("conv", "Conv");

  graph.AddEdge(data, 0, relu, 0);
  graph.AddEdge(relu, 0, conv, 0);

  // relu的输入节点应包含data
  auto relu_inputs = relu->GetInputNodes();
  EXPECT_EQ(relu_inputs.size(), 1);
  EXPECT_EQ(relu_inputs[0]->GetName(), "data");

  // relu的输出节点应包含conv
  auto relu_outputs = relu->GetOutputNodes();
  EXPECT_EQ(relu_outputs.size(), 1);
  EXPECT_EQ(relu_outputs[0]->GetName(), "conv");
}

// 测试空指针边添加
TEST_F(DAGGraphTest, AddEdgeWithNullNode) {
  DAGGraph graph("test_graph");

  auto src = graph.AddNode("src", "Relu");

  auto ret = graph.AddEdge(src, 0, nullptr, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);

  ret = graph.AddEdge(nullptr, 0, src, 0);
  EXPECT_EQ(ret, graphStatus::INVALID_NODE);
}

// 测试输入输出节点查找
TEST_F(DAGGraphTest, GetInputOutputNodes) {
  DAGGraph graph("test_graph");

  graph.AddNode("data1", "Data");
  graph.AddNode("data2", "Data");
  graph.AddNode("relu", "Relu");
  graph.AddNode("output", "NetOutput");

  auto inputs = graph.GetInputNodes();
  EXPECT_EQ(inputs.size(), 2);

  auto outputs = graph.GetOutputNodes();
  EXPECT_EQ(outputs.size(), 1);
  EXPECT_EQ(outputs[0]->GetName(), "output");
}

class DagStreamAllocatorTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// 测试拓扑序流分配
TEST_F(DagStreamAllocatorTest, ByTopological) {
  DAGGraph graph("test_graph");

  auto data = graph.AddNode("data", "Data");
  auto relu1 = graph.AddNode("relu1", "Relu");
  auto relu2 = graph.AddNode("relu2", "Relu");
  auto relu3 = graph.AddNode("relu3", "Relu");
  auto output = graph.AddNode("output", "NetOutput");

  graph.AddEdge(data, 0, relu1, 0);
  graph.AddEdge(relu1, 0, relu2, 0);
  graph.AddEdge(relu2, 0, relu3, 0);
  graph.AddEdge(relu3, 0, output, 0);

  // 使用2个流
  DagStreamAllocator::ByTopological(graph, 2);

  // Data和NetOutput固定stream 0
  EXPECT_EQ(data->GetStreamId(), 0);
  EXPECT_EQ(output->GetStreamId(), 0);

  // relu节点循环分配：1, 2, 1
  EXPECT_EQ(relu1->GetStreamId(), 1);
  EXPECT_EQ(relu2->GetStreamId(), 2);
  EXPECT_EQ(relu3->GetStreamId(), 1);
}

// 测试拓扑序流分配（单个流）
TEST_F(DagStreamAllocatorTest, ByTopologicalSingleStream) {
  DAGGraph graph("test_graph");

  auto data = graph.AddNode("data", "Data");
  auto relu = graph.AddNode("relu", "Relu");
  auto output = graph.AddNode("output", "NetOutput");

  DagStreamAllocator::ByTopological(graph, 1);

  EXPECT_EQ(data->GetStreamId(), 0);
  EXPECT_EQ(relu->GetStreamId(), 1);  // 只有一个非Data/NetOutput节点
  EXPECT_EQ(output->GetStreamId(), 0);
}

// 测试自定义回调流分配
TEST_F(DagStreamAllocatorTest, CustomCallback) {
  DAGGraph graph("test_graph");

  auto data = graph.AddNode("data", "Data");
  auto relu1 = graph.AddNode("relu1", "Relu");
  auto relu2 = graph.AddNode("relu2", "Relu");
  auto output = graph.AddNode("output", "NetOutput");

  // 自定义分配：所有节点分配到stream 5
  DagStreamAllocator::Apply(graph, [](DAGGraph& g) {
    for (auto& node : g.GetAllNodes()) {
      node->SetStreamId(5);
    }
  });

  EXPECT_EQ(data->GetStreamId(), 5);
  EXPECT_EQ(relu1->GetStreamId(), 5);
  EXPECT_EQ(relu2->GetStreamId(), 5);
  EXPECT_EQ(output->GetStreamId(), 5);
}

}  // namespace minidag
```

- [ ] **步骤 2：验证文件创建**

```bash
cat tests/ge/ut/ge/graph/build/dag/dag_test.cc
```

预期：文件内容正确显示

- [ ] **步骤 3：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_test.cc
git commit -m "test(minidag): add core layer unit tests"
```

---

### 任务 15：运行编译验证

**目标：** 验证MiniDAG代码可正确编译到libge_compiler.so

- [ ] **步骤 1：编译libge_compiler.so**

```bash
cd build && ninja ge_compiler
```

预期：编译成功，无错误

- [ ] **步骤 2：运行核心层UT测试**

```bash
cd build && ctest -R dag_test -V
```

预期：所有测试通过

- [ ] **步骤 3：提交最终验证Commit**

```bash
git add -A
git commit -m "feat(minidag): complete MiniDAG MVP implementation"
```

---

## 自检清单

**1. 规格覆盖度：**
- ✓ dag_types.h（任务2）
- ✓ dag_edge.h（任务3）
- ✓ dag_node.h（任务4）
- ✓ dag_graph.h（任务5）
- ✓ dag_stream_allocator.h（任务6）
- ✓ dag_adapter.h（任务7）
- ✓ dag_edge.cc（任务8）
- ✓ dag_node.cc（任务9）
- ✓ dag_graph.cc（任务10）
- ✓ dag_stream_allocator.cc（任务11）
- ✓ dag_adapter.cc（任务12）
- ✓ CMake配置（任务13）
- ✓ UT测试（任务14）

**2. 占位符扫描：**
- 无"待定"、"TODO"等占位符
- 所有代码块都有完整实现

**3. 类型一致性：**
- `graphStatus` 在 dag_types.h 定义，在 dag_graph.h 使用
- `INVALID_STREAM_ID` 在 dag_types.h 定义，在 dag_node.h/dag_stream_allocator.cc/dag_adapter.cc 使用
- `DAGEdge` 在 dag_edge.h 定义，在 dag_node.h 使用
- `DAGNode` 在 dag_node.h 定义，在 dag_edge.h（前置声明）、dag_graph.h、dag_stream_allocator.h 使用
- `DAGGraph` 在 dag_graph.h 定义，在 dag_stream_allocator.h、dag_adapter.h 使用

---

## 验收清单

| 验收项 | 对应任务 |
|-------|---------|
| 核心层独立编译 | 任务1-11, 13 |
| 核心层UT通过 | 任务14-15 |
| CMake配置正确 | 任务13 |
| 代码commit到git | 每个任务最后一步 |
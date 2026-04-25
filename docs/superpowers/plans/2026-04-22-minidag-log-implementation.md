# MiniDAG 日志系统实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 为 MiniDAG 核心层实现独立日志系统，支持环境变量控制级别和输出位置。

**架构：** 饿汉式单例 DagLogger 类，构造时自动读取环境变量；核心层使用 MINIDAG_LOG_* 宏，Adapter 层使用 GE_LOG* 宏。

**技术栈：** C++17, gtest, 标准库 (stdio.h, stdarg.h)

---

## 文件结构

| 文件 | 职责 | 状态 |
|-----|------|------|
| `compiler/graph/build/dag/dag_log.h` | DagLogger 类声明 + 日志宏定义 | 新建 |
| `compiler/graph/build/dag/dag_log.cc` | DagLogger 实现（单例、环境变量解析、日志输出） | 新建 |
| `compiler/CMakeLists.txt` | 添加 dag_log.cc 到编译列表 | 修改 |
| `compiler/graph/build/dag/dag_graph.cc` | AddNode/AddEdge 添加日志 | 修改 |
| `compiler/graph/build/dag/dag_stream_allocator.cc` | ByTopological/Apply 添加日志 | 修改 |
| `compiler/graph/build/stream/dag_adapter.cc` | FromGEGraph/RefreshStreamIdsToGE 添加 GE 日志 | 修改 |

---

### 任务 1：创建 dag_log.h

**文件：**
- 创建：`compiler/graph/build/dag/dag_log.h`

- [ ] **步骤 1：编写 dag_log.h 头文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_DAG_LOG_H_
#define MINIDAG_DAG_LOG_H_

#include <cstdarg>
#include <cstdio>
#include <string>

namespace minidag {

// 日志级别枚举
enum class DagLogLevel {
  DEBUG = 0,
  INFO = 1,
  WARN = 2,
  ERROR = 3
};

// 日志管理类（饿汉式单例）
class DagLogger {
 public:
  static DagLogger& GetInstance();

  // 日志输出
  void Log(DagLogLevel level, const char* file, int line,
           const char* func, const char* fmt, ...);

  // 级别判断
  bool IsEnabled(DagLogLevel level) const;

 private:
  DagLogger();  // 构造时自动初始化
  ~DagLogger();

  DagLogger(const DagLogger&) = delete;
  DagLogger& operator=(const DagLogger&) = delete;

  DagLogLevel level_ = DagLogLevel::INFO;
  FILE* output_ = nullptr;
  bool is_file_ = false;

  void ReadLogLevelFromEnv();
  void ReadLogFileFromEnv();
};

}  // namespace minidag

// 日志宏定义
#define MINIDAG_LOG_DEBUG(fmt, ...)                                           \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::DEBUG)) {                      \
      logger.Log(minidag::DagLogLevel::DEBUG, __FILE__, __LINE__,             \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

#define MINIDAG_LOG_INFO(fmt, ...)                                            \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::INFO)) {                       \
      logger.Log(minidag::DagLogLevel::INFO, __FILE__, __LINE__,              \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

#define MINIDAG_LOG_WARN(fmt, ...)                                            \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    if (logger.IsEnabled(minidag::DagLogLevel::WARN)) {                       \
      logger.Log(minidag::DagLogLevel::WARN, __FILE__, __LINE__,              \
                 __FUNCTION__, fmt, ##__VA_ARGS__);                           \
    }                                                                         \
  } while (0)

#define MINIDAG_LOG_ERROR(fmt, ...)                                           \
  do {                                                                        \
    auto& logger = minidag::DagLogger::GetInstance();                         \
    logger.Log(minidag::DagLogLevel::ERROR, __FILE__, __LINE__,               \
               __FUNCTION__, fmt, ##__VA_ARGS__);                             \
  } while (0)

#endif  // MINIDAG_DAG_LOG_H_
```

- [ ] **步骤 2：Commit dag_log.h**

```bash
git add compiler/graph/build/dag/dag_log.h
git commit -m "feat(minidag): add dag_log.h with DagLogger class and log macros"
```

---

### 任务 2：创建 dag_log.cc

**文件：**
- 创建：`compiler/graph/build/dag/dag_log.cc`

- [ ] **步骤 1：编写 dag_log.cc 实现文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_log.h"

#include <cstdlib>
#include <cstring>

namespace minidag {

DagLogger& DagLogger::GetInstance() {
  static DagLogger instance;  // 饿汉式单例，静态初始化
  return instance;
}

DagLogger::DagLogger() {
  ReadLogLevelFromEnv();
  ReadLogFileFromEnv();
}

DagLogger::~DagLogger() {
  if (is_file_ && output_ != nullptr) {
    fclose(output_);
    output_ = nullptr;
  }
}

void DagLogger::ReadLogLevelFromEnv() {
  const char* level_str = getenv("MINIDAG_LOG_LEVEL");
  if (level_str != nullptr) {
    int level = atoi(level_str);
    if (level >= 0 && level <= 3) {
      level_ = static_cast<DagLogLevel>(level);
    }
  }
  // 默认 INFO (1)
}

void DagLogger::ReadLogFileFromEnv() {
  const char* file_path = getenv("MINIDAG_LOG_FILE");
  if (file_path != nullptr && strlen(file_path) > 0) {
    output_ = fopen(file_path, "a");
    if (output_ != nullptr) {
      is_file_ = true;
    } else {
      // 文件打开失败，fallback 到 stdout
      output_ = stdout;
      is_file_ = false;
    }
  } else {
    // 默认 stdout
    output_ = stdout;
    is_file_ = false;
  }
}

bool DagLogger::IsEnabled(DagLogLevel level) const {
  return static_cast<int>(level) >= static_cast<int>(level_);
}

void DagLogger::Log(DagLogLevel level, const char* file, int line,
                    const char* func, const char* fmt, ...) {
  if (output_ == nullptr) {
    return;
  }

  const char* level_str[] = {"DEBUG", "INFO", "WARN", "ERROR"};

  va_list args;
  va_start(args, fmt);

  fprintf(output_, "[MINIDAG][%s][%s:%d][%s] ",
          level_str[static_cast<int>(level)], file, line, func);
  vfprintf(output_, fmt, args);
  fprintf(output_, "\n");

  va_end(args);

  if (is_file_) {
    fflush(output_);
  }
}

}  // namespace minidag
```

- [ ] **步骤 2：Commit dag_log.cc**

```bash
git add compiler/graph/build/dag/dag_log.cc
git commit -m "feat(minidag): add dag_log.cc with DagLogger implementation"
```

---

### 任务 3：添加 CMakeLists.txt 配置

**文件：**
- 修改：`compiler/CMakeLists.txt`

- [ ] **步骤 1：在 COMPILER_SRC_LIST 中添加 dag_log.cc**

找到 `COMPILER_SRC_LIST` 中 `"graph/build/dag/dag_stream_allocator.cc"` 行，在其后添加：

```cmake
    "graph/build/dag/dag_stream_allocator.cc"
    "graph/build/dag/dag_log.cc"
```

- [ ] **步骤 2：验证修改**

运行：查看文件确认修改正确
```bash
grep "dag_log.cc" compiler/CMakeLists.txt
```
预期：找到 `"graph/build/dag/dag_log.cc"` 行

- [ ] **步骤 3：Commit CMakeLists.txt**

```bash
git add compiler/CMakeLists.txt
git commit -m "build(minidag): add dag_log.cc to COMPILER_SRC_LIST"
```

---

### 任务 4：编译验证核心层日志

**文件：**
- 无新增文件，仅编译验证

- [ ] **步骤 1：设置环境变量并编译**

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh --ge_compiler -j8
```

预期：编译成功，无错误

- [ ] **步骤 2：验证 dag_log.cc 编译产物**

```bash
find build -name "*.o" | grep dag_log
```
预期：找到 `dag_log.cc.o` 文件

---

### 任务 5：dag_graph.cc 添加日志

**文件：**
- 修改：`compiler/graph/build/dag/dag_graph.cc`

- [ ] **步骤 1：添加 dag_log.h 头文件引用**

在文件开头添加：
```cpp
#include "graph/build/dag/dag_log.h"
```

位置：在 `"graph/build/dag/dag_graph.h"` 之后

- [ ] **步骤 2：AddNode 函数添加 WARN 日志**

修改 `AddNode` 函数，在节点已存在时添加日志：

```cpp
std::shared_ptr<DAGNode> DAGGraph::AddNode(const std::string& name, const std::string& type) {
  if (nodes_.find(name) != nodes_.end()) {
    MINIDAG_LOG_WARN("Node already exists: %s, type: %s", name.c_str(), type.c_str());
    return nullptr;  // 节点已存在，返回nullptr
  }

  auto node = std::make_shared<DAGNode>(name, type);
  nodes_[name] = node;
  node_order_.push_back(name);
  MINIDAG_LOG_DEBUG("Add node success: %s, type: %s, total nodes: %zu",
                    name.c_str(), type.c_str(), nodes_.size());
  return node;
}
```

- [ ] **步骤 3：AddEdge 函数添加 WARN 日志**

修改 `AddEdge` 函数，在节点为空时添加日志：

```cpp
graphStatus DAGGraph::AddEdge(std::shared_ptr<DAGNode> src, int32_t src_port,
                              std::shared_ptr<DAGNode> dst, int32_t dst_port) {
  if (src == nullptr || dst == nullptr) {
    MINIDAG_LOG_WARN("Add edge failed: src or dst is null");
    return graphStatus::INVALID_NODE;
  }

  auto edge = std::make_shared<DAGEdge>(src, src_port, dst, dst_port);
  edges_.push_back(edge);

  src->AddOutputEdge(edge);
  dst->AddInputEdge(edge);

  MINIDAG_LOG_DEBUG("Add edge: %s[port %d] -> %s[port %d], total edges: %zu",
                    src->GetName().c_str(), src_port,
                    dst->GetName().c_str(), dst_port, edges_.size());
  return graphStatus::SUCCESS;
}
```

- [ ] **步骤 4：编译验证**

```bash
bash build.sh --ge_compiler -j8
```

预期：编译成功

- [ ] **步骤 5：Commit dag_graph.cc**

```bash
git add compiler/graph/build/dag/dag_graph.cc
git commit -m "feat(minidag): add log to dag_graph.cc AddNode/AddEdge"
```

---

### 任务 6：dag_stream_allocator.cc 添加日志

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.cc`

- [ ] **步骤 1：添加 dag_log.h 头文件引用**

在文件开头添加：
```cpp
#include "graph/build/dag/dag_log.h"
```

位置：在 `"graph/build/dag/dag_stream_allocator.h"` 之后

- [ ] **步骤 2：ByTopological 函数添加 INFO 日志**

修改 `ByTopological` 函数，添加开始和结束日志：

```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, StreamAllocConfig& config) {
  auto all_nodes = graph.GetAllNodes();
  MINIDAG_LOG_INFO("ByTopological start: graph=%s, nodes=%zu, max_stream_id=%ld",
                   graph.GetName().c_str(), all_nodes.size(), config.max_stream_id);

  int64_t max_allowed = config.max_stream_id;
  int64_t stream_counter = 0;
  int64_t max_used = 0;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      node->SetStreamId(0);
      MINIDAG_LOG_DEBUG("Data/Output node %s -> stream 0", node->GetName().c_str());
    } else {
      int64_t stream_id;
      if (max_allowed < 0) {
        stream_id = stream_counter + 1;
      } else {
        stream_id = (stream_counter % (max_allowed + 1));
      }
      node->SetStreamId(stream_id);
      max_used = std::max(max_used, stream_id);
      stream_counter++;
      MINIDAG_LOG_DEBUG("Node %s -> stream %ld", node->GetName().c_str(), stream_id);
    }
  }

  config.required_streams = all_nodes.empty() ? 0 : (max_used + 1);
  MINIDAG_LOG_INFO("ByTopological done: required_streams=%ld", config.required_streams);
}
```

- [ ] **步骤 3：Apply 函数添加 WARN 和 INFO 日志**

修改 `Apply` 函数：

```cpp
void DagStreamAllocator::Apply(DAGGraph& graph, StreamAllocFunc func,
                               StreamAllocConfig& config) {
  if (func == nullptr) {
    MINIDAG_LOG_WARN("Apply callback is null, skip stream allocation");
    return;
  }
  MINIDAG_LOG_INFO("Apply custom stream allocation start");
  func(graph, config);
  MINIDAG_LOG_INFO("Apply custom stream allocation done: required_streams=%ld",
                   config.required_streams);
}
```

- [ ] **步骤 4：编译验证**

```bash
bash build.sh --ge_compiler -j8
```

预期：编译成功

- [ ] **步骤 5：Commit dag_stream_allocator.cc**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.cc
git commit -m "feat(minidag): add log to dag_stream_allocator.cc ByTopological/Apply"
```

---

### 任务 7：dag_adapter.cc 添加 GE 日志

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.cc`

- [ ] **步骤 1：添加 GE 日志头文件引用**

在文件开头添加：
```cpp
#include "framework/common/debug/ge_log.h"
```

位置：在 `"graph/build/stream/dag_adapter.h"` 之后

**注意**：需要先确认 GE 日志宏的正确名称。查阅 `inc/framework/common/debug/ge_log.h`，使用实际存在的宏名称。

- [ ] **步骤 2：FromGEGraph 函数添加 GE 日志**

修改 `FromGEGraph` 函数：

```cpp
std::shared_ptr<DAGGraph> DAGAdapter::FromGEGraph(const ge::ConstGraphPtr& ge_graph) {
  if (ge_graph == nullptr) {
    GE_LOGE("FromGEGraph failed: ge_graph is null");
    return nullptr;
  }

  ge::AscendString name;
  (void)ge_graph->GetName(name);
  GE_LOGI("FromGEGraph start: graph name=%s", name.GetString());

  auto dag = std::make_shared<DAGGraph>(name.GetString());
  ConvertNodes(ge_graph, *dag);
  ConvertEdges(ge_graph, *dag);

  GE_LOGI("FromGEGraph done: nodes=%zu, edges=%zu",
          dag->GetNodeCount(), dag->GetEdgeCount());
  return dag;
}
```

- [ ] **步骤 3：ConvertNodes 函数添加 GE 日志**

修改 `ConvertNodes` 函数，添加计数和日志：

```cpp
void DAGAdapter::ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  auto gnodes = ge_graph->GetAllNodes();
  int64_t topo_id = 0;
  int64_t skip_count = 0;

  for (const auto& gnode : gnodes) {
    ge::AscendString name, type;
    (void)gnode.GetName(name);
    (void)gnode.GetType(type);

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      GE_LOGW("Skip duplicate node: %s", name.GetString());
      skip_count++;
      continue;
    }
    dag_node->SetTopoId(topo_id++);
  }
  GE_LOGD("ConvertNodes done: topo_count=%ld, skip_count=%ld", topo_id, skip_count);
}
```

- [ ] **步骤 4：ConvertEdges 函数添加 GE 日志**

修改 `ConvertEdges` 函数，添加计数和日志：

```cpp
void DAGAdapter::ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  int64_t data_edge_count = 0;
  int64_t control_edge_count = 0;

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
        data_edge_count++;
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

      (void)dag.AddEdge(src_node, -1, dst_node, -1);
      control_edge_count++;
    }
  }

  GE_LOGD("ConvertEdges done: data_edges=%ld, control_edges=%ld",
          data_edge_count, control_edge_count);
}
```

- [ ] **步骤 5：RefreshStreamIdsToGE 函数添加 GE 日志**

修改 `RefreshStreamIdsToGE` 函数：

```cpp
ge::graphStatus DAGAdapter::RefreshStreamIdsToGE(
    const DAGGraph& dag, const ge::ConstGraphPtr& ge_graph,
    ge::StreamPassContext& context) {

  if (ge_graph == nullptr) {
    GE_LOGE("RefreshStreamIdsToGE failed: ge_graph is null");
    return ge::GRAPH_FAILED;
  }

  int64_t success_count = 0;
  int64_t skip_count = 0;

  for (const auto& dag_node : dag.GetAllNodes()) {
    ge::AscendString node_name(dag_node->GetName().c_str());
    auto gnode = ge_graph->FindNodeByName(node_name);

    if (gnode == nullptr) {
      GE_LOGD("Node not found in GE graph: %s", dag_node->GetName().c_str());
      skip_count++;
      continue;
    }

    int64_t stream_id = dag_node->GetStreamId();
    if (stream_id == INVALID_STREAM_ID) {
      GE_LOGD("Node %s has invalid stream_id, skip", dag_node->GetName().c_str());
      skip_count++;
      continue;
    }

    auto ret = context.SetStreamId(*gnode, stream_id);
    if (ret != ge::GRAPH_SUCCESS) {
      GE_LOGE("SetStreamId failed for node %s: stream_id=%ld, ret=%d",
              dag_node->GetName().c_str(), stream_id, ret);
      return ret;
    }
    success_count++;
  }

  GE_LOGI("RefreshStreamIdsToGE done: success=%ld, skip=%ld",
          success_count, skip_count);
  return ge::GRAPH_SUCCESS;
}
```

- [ ] **步骤 6：编译验证**

```bash
bash build.sh --ge_compiler -j8
```

预期：编译成功

- [ ] **步骤 7：Commit dag_adapter.cc**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "feat(minidag): add GE log to dag_adapter.cc"
```

---

### 任务 8：最终编译验证

- [ ] **步骤 1：完整编译**

```bash
bash build.sh --ge_compiler -j8
```

预期：编译成功，无错误无警告

- [ ] **步骤 2：验证库文件**

```bash
ls -la output/libge_compiler.so
```
预期：库文件存在且包含 dag_log 符号

- [ ] **步骤 3：运行现有 UT 测试**

```bash
cd build_ut
ctest -R dag_test -V
```

预期：所有 dag 相关测试通过

- [ ] **步骤 4：验证日志功能（手动测试）**

```bash
# 测试 stdout 输出
export MINIDAG_LOG_LEVEL=0
# 运行一个使用 minidag 的测试，观察日志输出

# 测试文件输出
export MINIDAG_LOG_LEVEL=0
export MINIDAG_LOG_FILE=/tmp/minidag_test.log
# 运行测试，检查 /tmp/minidag_test.log 内容
```

- [ ] **步骤 5：Final Commit**

```bash
git status
# 确认所有修改已提交
git log --oneline -10
# 查看提交历史
```

---

## 验收清单

| 验收项 | 验证方式 | 状态 |
|--------|----------|------|
| dag_log.h 创建 | 文件存在 | - [ ] |
| dag_log.cc 创建 | 文件存在 | - [ ] |
| CMakeLists.txt 配置 | dag_log.cc 在编译列表中 | - [ ] |
| 编译成功 | 无编译错误 | - [ ] |
| dag_graph.cc 日志 | WARN 日志在 AddNode/AddEdge | - [ ] |
| dag_stream_allocator.cc 日志 | INFO 日志在 ByTopological | - [ ] |
| dag_adapter.cc 日志 | GE_LOG 在各函数 | - [ ] |
| UT 测试通过 | ctest dag_test | - [ ] |
| 日志输出正确 | 环境变量控制生效 | - [ ] |
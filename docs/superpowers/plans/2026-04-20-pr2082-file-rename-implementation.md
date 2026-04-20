# PR #2082 文件重命名 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 重命名 types.h 和 stream_allocator.h 为 dag_types.h 和 dag_stream_allocator.h，统一命名风格

**架构：** 纯文件重命名操作，需同步更新头文件保护宏、#include 路径和文档引用

**技术栈：** C++ 头文件, Markdown 文档

---

## 文件结构

### 代码文件变更
| 操作 | 文件路径 |
|-----|---------|
| 重命名 | `compiler/graph/build/dag/types.h` → `dag_types.h` |
| 重命名 | `compiler/graph/build/dag/stream_allocator.h` → `dag_stream_allocator.h` |
| 修改 | `compiler/graph/build/dag/dag_edge.h` (更新 include) |
| 修改 | `compiler/graph/build/dag/dag_node.h` (更新 include) |
| 修改 | `compiler/graph/build/dag/dag_graph.h` (更新 include) |

### 文档文件变更
| 文件路径 |
|---------|
| `docs/superpowers/specs/2026-04-20-minidag-design-v2.md` |
| `docs/superpowers/specs/2026-04-17-minidag-design.md` |
| `docs/superpowers/plans/2026-04-20-minidag-implementation.md` |
| `docs/superpowers/plans/2026-04-20-pr2082-review-fixes-implementation.md` |
| `docs/superpowers/specs/2026-04-20-pr2082-review-fixes-design.md` |

---

## Phase 1: 文件重命名和头文件保护宏更新

---

### 任务 1：重命名 types.h → dag_types.h 并更新保护宏

**文件：**
- 重命名：`compiler/graph/build/dag/types.h` → `dag_types.h`
- 修改：头文件保护宏

- [ ] **步骤 1：读取当前 types.h 内容**

运行：`cat compiler/graph/build/dag/types.h`

内容：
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

- [ ] **步骤 2：创建新文件 dag_types.h（更新保护宏）**

写入 `compiler/graph/build/dag/dag_types.h`：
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

#ifndef MINIDAG_DAG_TYPES_H_
#define MINIDAG_DAG_TYPES_H_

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

#endif  // MINIDAG_DAG_TYPES_H_
```

- [ ] **步骤 3：删除旧文件**

运行：
```bash
rm compiler/graph/build/dag/types.h
```

---

### 任务 2：重命名 stream_allocator.h → dag_stream_allocator.h 并更新保护宏

**文件：**
- 重命名：`compiler/graph/build/dag/stream_allocator.h` → `dag_stream_allocator.h`
- 修改：头文件保护宏

- [ ] **步骤 1：读取当前 stream_allocator.h 内容**

运行：`cat compiler/graph/build/dag/stream_allocator.h`

内容：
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

- [ ] **步骤 2：创建新文件 dag_stream_allocator.h（更新保护宏）**

写入 `compiler/graph/build/dag/dag_stream_allocator.h`：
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
```

- [ ] **步骤 3：删除旧文件**

运行：
```bash
rm compiler/graph/build/dag/stream_allocator.h
```

---

## Phase 2: #include 路径更新

---

### 任务 3：更新 dag_edge.h 的 #include 路径

**文件：**
- 修改：`compiler/graph/build/dag/dag_edge.h:18`

- [ ] **步骤 1：替换 #include 路径**

```cpp
// 修改前
#include "graph/build/dag/types.h"

// 修改后
#include "graph/build/dag/dag_types.h"
```

---

### 任务 4：更新 dag_node.h 的 #include 路径

**文件：**
- 修改：`compiler/graph/build/dag/dag_node.h:20`

- [ ] **步骤 1：替换 #include 路径**

```cpp
// 修改前
#include "graph/build/dag/types.h"

// 修改后
#include "graph/build/dag/dag_types.h"
```

---

### 任务 5：更新 dag_graph.h 的 #include 路径

**文件：**
- 修改：`compiler/graph/build/dag/dag_graph.h:20`

- [ ] **步骤 1：替换 #include 路径**

```cpp
// 修改前
#include "graph/build/dag/types.h"

// 修改后
#include "graph/build/dag/dag_types.h"
```

---

### 任务 6：验证代码变更并 Commit

- [ ] **步骤 1：验证旧文件已删除**

运行：
```bash
ls compiler/graph/build/dag/types.h 2>/dev/null && echo "FAIL: old file exists" || echo "PASS: types.h deleted"
ls compiler/graph/build/dag/stream_allocator.h 2>/dev/null && echo "FAIL: old file exists" || echo "PASS: stream_allocator.h deleted"
```
预期：两个 PASS

- [ ] **步骤 2：验证新文件已创建**

运行：
```bash
ls compiler/graph/build/dag/dag_types.h && echo "PASS: dag_types.h exists"
ls compiler/graph/build/dag/dag_stream_allocator.h && echo "PASS: dag_stream_allocator.h exists"
```
预期：两个 PASS

- [ ] **步骤 3：验证 #include 路径已更新**

运行：
```bash
grep -r "types.h" compiler/graph/build/dag/*.h | grep -v dag_types.h
```
预期：无输出（旧引用已全部更新）

- [ ] **步骤 4：Commit 代码变更**

```bash
git add -A compiler/graph/build/dag/
git commit -m "refactor(minidag): rename types.h and stream_allocator.h for naming consistency

- Rename types.h to dag_types.h
- Rename stream_allocator.h to dag_stream_allocator.h
- Update header guards: MINIDAG_TYPES_H_ -> MINIDAG_DAG_TYPES_H_
- Update header guards: MINIDAG_STREAM_ALLOCATOR_H_ -> MINIDAG_DAG_STREAM_ALLOCATOR_H_
- Update #include paths in dag_edge.h, dag_node.h, dag_graph.h"
```

---

## Phase 3: 文档文件引用更新

---

### 任务 7：更新文档中的文件名引用

**文件：**
- 修改：多个文档文件

- [ ] **步骤 1：更新文件名引用 types.h → dag_types.h**

对以下文件执行替换（replace_all）：
- `docs/superpowers/specs/2026-04-20-minidag-design-v2.md`
- `docs/superpowers/specs/2026-04-17-minidag-design.md`
- `docs/superpowers/plans/2026-04-20-minidag-implementation.md`
- `docs/superpowers/plans/2026-04-20-pr2082-review-fixes-implementation.md`
- `docs/superpowers/specs/2026-04-20-pr2082-review-fixes-design.md`

替换规则：
```
types.h → dag_types.h
stream_allocator.h → dag_stream_allocator.h
```

注意：需区分 minidag 目录下的文件（需替换）和其他位置的文件（不替换）。

---

### 任务 8：验证文档变更并 Commit

- [ ] **步骤 1：验证文档中无遗漏的旧文件名引用**

运行：
```bash
grep -r "graph/build/dag/types.h" docs/superpowers/
grep -r "graph/build/dag/stream_allocator.h" docs/superpowers/
```
预期：无输出（旧引用已全部更新）

- [ ] **步骤 2：Commit 文档变更**

```bash
git add docs/superpowers/
git commit -m "docs(minidag): update file name references to dag_types.h and dag_stream_allocator.h"
```

---

## Phase 4: 最终验证

---

### 任务 9：完整验证并 Push

- [ ] **步骤 1：检查 git 状态**

运行：
```bash
git status
git log --oneline -5
```
预期：看到 2 个新 commit

- [ ] **步骤 2：验证代码完整性**

运行：
```bash
ls -la compiler/graph/build/dag/*.h
```
预期输出：
```
dag_edge.h
dag_graph.h
dag_node.h
dag_stream_allocator.h
dag_types.h
.gitkeep
```

- [ ] **步骤 3：验证头文件保护宏**

运行：
```bash
grep "#ifndef" compiler/graph/build/dag/dag_types.h
grep "#ifndef" compiler/graph/build/dag/dag_stream_allocator.h
```
预期：
- dag_types.h: `#ifndef MINIDAG_DAG_TYPES_H_`
- dag_stream_allocator.h: `#ifndef MINIDAG_DAG_STREAM_ALLOCATOR_H_`

- [ ] **步骤 4：Push 变更**

```bash
git push origin dev_dag
```

---

## 完成标准

- ✅ `types.h` 已重命名为 `dag_types.h`
- ✅ `stream_allocator.h` 已重命名为 `dag_stream_allocator.h`
- ✅ 头文件保护宏已更新
- ✅ #include 路径已正确更新
- ✅ 文档引用已同步更新
- ✅ 变更已 push 到远程分支
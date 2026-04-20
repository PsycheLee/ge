# PR #2082 检视意见修复 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 解决 PR #2082 的两条检视意见：命名冲突和版权年份问题

**架构：** 纯文本替换修改，无逻辑变更。涉及 6 个代码文件版权年份 + 1 个代码文件类名 + 多个文档文件类名引用

**技术栈：** C++ 头文件, Markdown 文档

---

## 文件结构

### 代码文件（版权年份 2025 → 2026）
| 文件 | 修改内容 |
|-----|---------|
| `compiler/graph/build/dag/dag_types.h` | 第2行版权年份 |
| `compiler/graph/build/dag/dag_edge.h` | 第2行版权年份 |
| `compiler/graph/build/dag/dag_node.h` | 第2行版权年份 |
| `compiler/graph/build/dag/dag_graph.h` | 第2行版权年份 |
| `compiler/graph/build/dag/dag_stream_allocator.h` | 第2行版权年份 + 第25、35行类名 |
| `compiler/graph/build/stream/dag_adapter.h` | 第2行版权年份 |

### 文档文件（类名 StreamAllocator → DagStreamAllocator）
| 文件 | 修改数量 |
|-----|---------|
| `docs/superpowers/A.md` | 7处 |
| `docs/superpowers/Q.md` | 1处 |
| `docs/superpowers/plans/2026-04-20-minidag-implementation.md` | 14处 |
| `docs/superpowers/specs/2026-04-17-minidag-design.md` | 多处 |
| `docs/superpowers/specs/2026-04-20-minidag-design-v2.md` | 多处 |

---

## Phase 1: 代码文件版权年份更新

---

### 任务 1：更新 dag_types.h 版权年份

**文件：**
- 修改：`compiler/graph/build/dag/dag_types.h:2`

- [ ] **步骤 1：替换版权年份**

修改第2行：
```cpp
// 修改前
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.

// 修改后
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
```

---

### 任务 2：更新 dag_edge.h 版权年份

**文件：**
- 修改：`compiler/graph/build/dag/dag_edge.h:2`

- [ ] **步骤 1：替换版权年份**

修改第2行：
```cpp
// 修改前
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.

// 修改后
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
```

---

### 任务 3：更新 dag_node.h 版权年份

**文件：**
- 修改：`compiler/graph/build/dag/dag_node.h:2`

- [ ] **步骤 1：替换版权年份**

修改第2行：
```cpp
// 修改前
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.

// 修改后
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
```

---

### 任务 4：更新 dag_graph.h 版权年份

**文件：**
- 修改：`compiler/graph/build/dag/dag_graph.h:2`

- [ ] **步骤 1：替换版权年份**

修改第2行：
```cpp
// 修改前
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.

// 修改后
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
```

---

### 任务 5：更新 dag_stream_allocator.h 版权年份和类名

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.h:2,25,35`

- [ ] **步骤 1：替换版权年份**

修改第2行：
```cpp
// 修改前
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.

// 修改后
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
```

- [ ] **步骤 2：替换类名定义（第25行）**

```cpp
// 修改前
class StreamAllocator {

// 修改后
class DagStreamAllocator {
```

- [ ] **步骤 3：替换构造函数删除声明（第35行）**

```cpp
// 修改前
  StreamAllocator() = delete;

// 修改后
  DagStreamAllocator() = delete;
```

---

### 任务 6：更新 dag_adapter.h 版权年份

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.h:2`

- [ ] **步骤 1：替换版权年份**

修改第2行：
```cpp
// 修改前
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.

// 修改后
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
```

---

### 任务 7：验证代码变更并 Commit

- [ ] **步骤 1：验证版权年份变更完整**

运行：
```bash
grep -r "Copyright (c) 2025" compiler/graph/build/dag/ compiler/graph/build/stream/dag_adapter.h
```
预期：无输出（所有2025已改为2026）

- [ ] **步骤 2：验证类名变更完整**

运行：
```bash
grep -r "class StreamAllocator" compiler/graph/build/dag/
```
预期：无输出（已改为 DagStreamAllocator）

- [ ] **步骤 3：Commit 代码变更**

```bash
git add compiler/graph/build/dag/*.h compiler/graph/build/stream/dag_adapter.h
git commit -m "fix(minidag): rename StreamAllocator to DagStreamAllocator and update copyright year to 2026

- Rename StreamAllocator class to DagStreamAllocator to avoid naming conflict
  (review feedback from PR #2082)
- Update copyright year from 2025 to 2026 in all minidag header files"
```

---

## Phase 2: 文档文件类名引用更新

---

### 任务 8：更新 A.md 类名引用

**文件：**
- 修改：`docs/superpowers/A.md`（7处）

- [ ] **步骤 1：批量替换 StreamAllocator → DagStreamAllocator**

使用 replace_all 执行替换。

---

### 任务 9：更新 Q.md 类名引用

**文件：**
- 修改：`docs/superpowers/Q.md`（1处）

- [ ] **步骤 1：替换第166行**

```markdown
// 修改前
3. **HCCL 识别**：在 FromGEGraph 时识别 HCCL 类型节点，并在 StreamAllocator 中提供特殊处理接口

// 修改后
3. **HCCL 识别**：在 FromGEGraph 时识别 HCCL 类型节点，并在 DagStreamAllocator 中提供特殊处理接口
```

---

### 任务 10：更新 minidag-implementation.md 类名引用

**文件：**
- 修改：`docs/superpowers/plans/2026-04-20-minidag-implementation.md`（14处）

- [ ] **步骤 1：批量替换 StreamAllocator → DagStreamAllocator**

使用 replace_all 执行替换。

---

### 任务 11：更新 2026-04-17-minidag-design.md 类名引用

**文件：**
- 修改：`docs/superpowers/specs/2026-04-17-minidag-design.md`

- [ ] **步骤 1：批量替换 StreamAllocator → DagStreamAllocator**

使用 replace_all 执行替换（排除 MyStreamAllocator、CustomStreamAllocator 等不相关的名称）。

---

### 任务 12：更新 2026-04-20-minidag-design-v2.md 类名引用

**文件：**
- 修改：`docs/superpowers/specs/2026-04-20-minidag-design-v2.md`

- [ ] **步骤 1：批量替换 StreamAllocator → DagStreamAllocator**

使用 replace_all 执行替换（排除 MyStreamAllocator、CustomStreamAllocator 等不相关的名称）。

---

### 任务 13：验证文档变更并 Commit

- [ ] **步骤 1：验证文档中无遗漏的 StreamAllocator 引用**

运行：
```bash
grep -r "StreamAllocator::" docs/superpowers/
grep -r "class StreamAllocator" docs/superpowers/
grep -r "minidag::StreamAllocator" docs/superpowers/
```
预期：无输出（所有引用已更新）

- [ ] **步骤 2：Commit 文档变更**

```bash
git add docs/superpowers/*.md docs/superpowers/plans/*.md docs/superpowers/specs/*.md
git commit -m "docs(minidag): update StreamAllocator references to DagStreamAllocator

Sync documentation with code rename change"
```

---

## Phase 3: 最终验证

---

### 任务 14：完整验证

- [ ] **步骤 1：检查 git 状态**

运行：
```bash
git status
git log --oneline -5
```
预期：看到 2 个新 commit

- [ ] **步骤 2：检查代码无遗漏**

运行：
```bash
# 检查版权年份
grep -rn "2025" compiler/graph/build/dag/*.h compiler/graph/build/stream/dag_adapter.h

# 检查类名
grep -rn "StreamAllocator" compiler/graph/build/dag/
```
预期：无匹配

- [ ] **步骤 3：Push 变更**

```bash
git push origin dev_dag
```

---

## 完成标准

- ✅ 所有代码文件版权年份已更新为 2026
- ✅ `StreamAllocator` 类名已改为 `DagStreamAllocator`
- ✅ 所有文档引用已同步更新
- ✅ 变更已 push 到远程分支
- ✅ 可回复检视意见确认修改完成
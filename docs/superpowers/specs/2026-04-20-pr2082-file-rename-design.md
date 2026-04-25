---
name: pr2082-file-rename
description: 重命名 types.h 和 stream_allocator.h 文件以统一命名风格
type: project
---

# PR #2082 文件重命名设计方案

## 背景

为保持 minidag 目录下文件命名风格的一致性，将 `types.h` 和 `stream_allocator.h` 重命名为 `dag_types.h` 和 `dag_stream_allocator.h`。

这与之前的类名重命名（`StreamAllocator` → `DagStreamAllocator`）目的一致：统一命名风格，避免与其他组件的命名冲突。

## 变更清单

### 1. 文件重命名

| 原文件名 | 新文件名 |
|---------|---------|
| `compiler/graph/build/dag/types.h` | `dag_types.h` |
| `compiler/graph/build/dag/stream_allocator.h` | `dag_stream_allocator.h` |

### 2. 头文件保护宏更新

| 文件 | 原保护宏 | 新保护宏 |
|-----|---------|---------|
| `dag_types.h` | `MINIDAG_TYPES_H_` | `MINIDAG_DAG_TYPES_H_` |
| `dag_stream_allocator.h` | `MINIDAG_STREAM_ALLOCATOR_H_` | `MINIDAG_DAG_STREAM_ALLOCATOR_H_` |

### 3. #include 路径更新

| 文件 | 原路径 | 新路径 |
|-----|-------|-------|
| `dag_edge.h` | `graph/build/dag/types.h` | `graph/build/dag/dag_types.h` |
| `dag_node.h` | `graph/build/dag/types.h` | `graph/build/dag/dag_types.h` |
| `dag_graph.h` | `graph/build/dag/types.h` | `graph/build/dag/dag_types.h` |

### 4. 文档文件引用更新

**需更新的文档文件**：
- `docs/superpowers/specs/2026-04-20-minidag-design-v2.md`
- `docs/superpowers/specs/2026-04-17-minidag-design.md`
- `docs/superpowers/plans/2026-04-20-minidag-implementation.md`
- `docs/superpowers/plans/2026-04-20-pr2082-review-fixes-implementation.md`
- `docs/superpowers/specs/2026-04-20-pr2082-review-fixes-design.md`

## 命名一致性对比

重命名后的文件命名风格统一：

| 文件 | 类/类型 | 命名模式 |
|-----|--------|---------|
| `dag_types.h` | 类型定义 | dag_ 前缀 |
| `dag_edge.h` | `DAGEdge` | dag_ + DAG 前缀 |
| `dag_node.h` | `DAGNode` | dag_ + DAG 前缀 |
| `dag_graph.h` | `DAGGraph` | dag_ + DAG 前缀 |
| `dag_stream_allocator.h` | `DagStreamAllocator` | dag_ + Dag 前缀 |

## 实现步骤

1. 重命名 `types.h` → `dag_types.h`
2. 更新 `dag_types.h` 头文件保护宏
3. 重命名 `stream_allocator.h` → `dag_stream_allocator.h`
4. 更新 `dag_stream_allocator.h` 头文件保护宏
5. 更新 `dag_edge.h`、`dag_node.h`、`dag_graph.h` 的 #include 路径
6. 更新文档文件中的文件名引用
7. 验证变更完整性并 Commit

## 验证标准

- 所有文件已正确重命名
- 头文件保护宏已更新
- #include 路径已正确更新
- 文档引用已同步更新
- 无编译错误（代码逻辑不变）

## 影响范围

- 仅影响 minidag 模块
- 不影响其他 GE 组件
- 纯文件重命名，无 API 行为变更

---

**Why:** 统一 minidag 目录下文件命名风格，与已有的 dag_edge.h、dag_node.h、dag_graph.h 保持一致。

**How to apply:** 执行文件重命名和相关引用更新后提交。
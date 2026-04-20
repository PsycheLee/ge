# MiniDAG (void) 返回值处理规范化实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 对 MiniDAG 代码中的 8 处 `(void)` 使用进行规范化处理，采用分层处理策略。

**规格：** `docs/superpowers/specs/2026-05-08-minidag-void-return-value-handling-design.md`

---

## 文件结构

| 文件 | 改动类型 |
|------|----------|
| `compiler/graph/build/stream/dag_adapter.cc` | 修改 7 处返回值处理 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | 不修改 |

---

## 任务 1：修改 FromGEGraph 中的 GetName（第42行）

**文件：** `compiler/graph/build/stream/dag_adapter.cc`

**策略：** 严格处理

- [ ] **步骤 1：读取文件确认当前代码**

```bash
# 确认当前代码位置
grep -n "GetName(name)" compiler/graph/build/stream/dag_adapter.cc
```

- [ ] **步骤 2：修改代码**

将第 42 行的 `(void)ge_graph->GetName(name);` 改为：

```cpp
ge::AscendString name;
if (ge_graph->GetName(name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: GetName returned error");
  return ge::GRAPH_FAILED;
}
GELOGI("FromGEGraph start: graph name=%s", name.GetString());
```

- [ ] **步骤 3：编译验证**

```bash
source /usr/local/Ascend/ascend-toolkit/setenv.bash 2>/dev/null || true
./build.sh --product
```

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "fix(minidag): check GetName return value in FromGEGraph

- Remove (void) and add explicit return value check
- Return GRAPH_FAILED on GetName failure
- Conversion phase: strict handling strategy"
```

---

## 任务 2：修改 ConvertNodes 中的 GetName/GetType（第77-78行）

**文件：** `compiler/graph/build/stream/dag_adapter.cc`

**策略：** 严格处理

- [ ] **步骤 1：确认当前代码位置**

```bash
grep -n "gnode.GetName\|gnode.GetType" compiler/graph/build/stream/dag_adapter.cc
```

- [ ] **步骤 2：修改 GetName（第77行）**

将 `(void)gnode.GetName(name);` 改为：

```cpp
if (gnode.GetName(name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: GetName failed for gnode");
  return graphStatus::INVALID_NODE;
}
```

- [ ] **步骤 3：修改 GetType（第78行）**

将 `(void)gnode.GetType(type);` 改为：

```cpp
if (gnode.GetType(type) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: GetType failed for gnode %s", name.GetString());
  return graphStatus::INVALID_NODE;
}
```

- [ ] **步骤 4：编译验证**

```bash
./build.sh --product
```

- [ ] **步骤 5：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "fix(minidag): check GetName/GetType return values in ConvertNodes

- Add explicit return value checks for GetName and GetType
- Return INVALID_NODE on failure
- Conversion phase: strict handling strategy"
```

---

## 任务 3：修改 ConvertEdges 中的 src_name GetName（第100行）

**文件：** `compiler/graph/build/stream/dag_adapter.cc`

**策略：** 严格处理

- [ ] **步骤 1：确认当前代码位置**

```bash
grep -n "gnode.GetName(src_name)" compiler/graph/build/stream/dag_adapter.cc
```

- [ ] **步骤 2：修改代码**

将 `(void)gnode.GetName(src_name);` 改为：

```cpp
if (gnode.GetName(src_name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: GetName failed for src gnode");
  return graphStatus::INVALID_NODE;
}
```

- [ ] **步骤 3：编译验证**

```bash
./build.sh --product
```

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "fix(minidag): check GetName return value for src_name in ConvertEdges

- Add explicit return value check
- Return INVALID_NODE on failure
- Conversion phase: strict handling strategy"
```

---

## 任务 4：修改 ConvertEdges 中的 dst_name GetName（第115行）

**文件：** `compiler/graph/build/stream/dag_adapter.cc`

**策略：** 严格处理

- [ ] **步骤 1：确认当前代码位置**

```bash
grep -n "dst_gnode->GetName(dst_name)" compiler/graph/build/stream/dag_adapter.cc
```

- [ ] **步骤 2：修改代码**

将 `(void)dst_gnode->GetName(dst_name);` 改为：

```cpp
if (dst_gnode->GetName(dst_name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: GetName failed for dst gnode");
  return graphStatus::INVALID_NODE;
}
```

- [ ] **步骤 3：编译验证**

```bash
./build.sh --product
```

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "fix(minidag): check GetName return value for dst_name in ConvertEdges (data edge)

- Add explicit return value check
- Return INVALID_NODE on failure
- Conversion phase: strict handling strategy"
```

---

## 任务 5：修改 ConvertEdges 中的 dst_name GetName（第139行，控制边）

**文件：** `compiler/graph/build/stream/dag_adapter.cc`

**策略：** 严格处理

- [ ] **步骤 1：确认当前代码位置**

检查控制边处理部分的 GetName 调用。

- [ ] **步骤 2：修改代码**

将 `(void)dst_gnode->GetName(dst_name);` 改为：

```cpp
if (dst_gnode->GetName(dst_name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: GetName failed for dst gnode (control edge)");
  return graphStatus::INVALID_NODE;
}
```

- [ ] **步骤 3：编译验证**

```bash
./build.sh --product
```

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "fix(minidag): check GetName return value for dst_name in ConvertEdges (control edge)

- Add explicit return value check
- Return INVALID_NODE on failure
- Conversion phase: strict handling strategy"
```

---

## 任务 6：修改 RefreshStreamIdsToGE 中的 GetType（第188行）

**文件：** `compiler/graph/build/stream/dag_adapter.cc`

**策略：** 容错处理

- [ ] **步骤 1：确认当前代码位置**

```bash
grep -n "gnode->GetType(node_type)" compiler/graph/build/stream/dag_adapter.cc
```

- [ ] **步骤 2：修改代码**

将 `(void)gnode->GetType(node_type);` 改为：

```cpp
if (gnode->GetType(node_type) != ge::GRAPH_SUCCESS) {
  GELOGW("GetType failed for node %s, treat as unknown type and skip",
         dag_node->GetName().c_str());
  ++skip_count;
  continue;
}
```

- [ ] **步骤 3：编译验证**

```bash
./build.sh --product
```

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "fix(minidag): check GetType return value in RefreshStreamIdsToGE

- Add return value check with tolerant handling
- Log warning and skip node on failure
- Refresh phase: tolerant handling strategy"
```

---

## 任务 7：最终验证和整理

- [ ] **步骤 1：确认 dag_stream_allocator_pass.cc 无需修改**

```bash
grep -n "(void)context.AllocateNextStreamId()" compiler/graph/build/stream/dag_stream_allocator_pass.cc
```

确认 `(void)` 保留（返回值非错误码）。

- [ ] **步骤 2：编译全部相关模块**

```bash
source /usr/local/Ascend/ascend-toolkit/setenv.bash 2>/dev/null || true
./build.sh --product
```

- [ ] **步骤 3：运行单元测试**

```bash
./build.sh --ut --run --target dag_test,dag_adapter_integration_test,dag_stream_allocator_pass_test
```

- [ ] **步骤 4：检查 git status**

```bash
git status
git log --oneline -10
```

- [ ] **步骤 5：提交计划文档**

```bash
git add docs/superpowers/plans/2026-05-08-minidag-void-return-value-handling-implementation.md
git commit -m "docs(minidag): add implementation plan for void return value handling"
```

---

## 自检清单

**1. 规格覆盖度：**

| 规格需求 | 对应任务 |
|----------|----------|
| FromGEGraph GetName（第42行） | 任务 1 |
| ConvertNodes GetName/GetType（第77-78行） | 任务 2 |
| ConvertEdges src_name（第100行） | 任务 3 |
| ConvertEdges dst_name（第115行） | 任务 4 |
| ConvertEdges dst_name 控制边（第139行） | 任务 5 |
| RefreshStreamIdsToGE GetType（第188行） | 任务 6 |
| dag_stream_allocator_pass.cc 不修改 | 任务 7 步骤 1 |

**2. 占位符扫描：** ✅ 无"待定"、"TODO"、未完成步骤

**3. 类型一致性：** ✅ 所有返回值检查使用一致的 graphStatus 类型

---

## 执行交接

计划已完成并保存到 `docs/superpowers/plans/2026-05-08-minidag-void-return-value-handling-implementation.md`。

两种执行方式：

**1. 子代理驱动（推荐）** - 每个任务调度一个新的子代理，任务间进行审查，快速迭代

**2. 内联执行** - 在当前会话中使用 executing-plans 执行任务，批量执行并设有检查点

选哪种方式？
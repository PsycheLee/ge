# MiniDAG (void) 返回值处理规范化设计

## 背景

MiniDAG 相关代码中存在多处 `(void)` 处理函数返回值的情况，需要分析每一处是否需要判断返回值。

## 目标

对每一处 `(void)` 进行分析，采用分层处理策略规范化返回值处理：
- 转换阶段：严格处理，失败时返回错误码终止流程
- 刷新阶段：容错处理，失败时记录警告并跳过

## 分析结果

共发现 **8 处** `(void)` 使用：

| 文件 | 位置 | 函数 | 返回类型 | 风险等级 |
|------|------|------|----------|----------|
| dag_adapter.cc:42 | `ge_graph->GetName(name)` | `graphStatus` | 低 |
| dag_adapter.cc:77 | `gnode.GetName(name)` | `graphStatus` | 中 |
| dag_adapter.cc:78 | `gnode.GetType(type)` | `graphStatus` | 中 |
| dag_adapter.cc:100 | `gnode.GetName(src_name)` | `graphStatus` | 低 |
| dag_adapter.cc:115 | `dst_gnode->GetName(dst_name)` | `graphStatus` | 低 |
| dag_adapter.cc:139 | `dst_gnode->GetName(dst_name)` | `graphStatus` | 低 |
| dag_adapter.cc:188 | `gnode->GetType(node_type)` | `graphStatus` | 中 |
| dag_stream_allocator_pass.cc:40 | `context.AllocateNextStreamId()` | `int64_t` | 无 |

### 函数返回值语义

**GetName/GetType (graphStatus)**
- 返回 `GRAPH_SUCCESS`：成功，输出参数已设置
- 返回 `GRAPH_FAILED`：失败，impl_ 为 nullptr 或内部异常
- 失败时输出参数未正确设置，可能为空

**AllocateNextStreamId (int64_t)**
- 返回新分配的 stream_id 值
- 非错误码，仅用于获取结果
- 忽略返回值是合理做法

## 设计方案：分层处理策略

### 策略原则

- **转换阶段（FromGEGraph/ConvertNodes/ConvertEdges）**：严格处理
  - 节点名称/类型是 DAG 构建的核心数据
  - 失败时必须报错终止，确保数据完整性

- **刷新阶段（RefreshStreamIdsToGE）**：容错处理
  - 已有 skip_count/filtered_count 统计机制
  - 失败时记录警告并跳过，继续处理其他节点

### 详细修改

#### 1. FromGEGraph 函数（第42行）

**改动前：**
```cpp
ge::AscendString name;
(void)ge_graph->GetName(name);
GELOGI("FromGEGraph start: graph name=%s", name.GetString());
dag = std::make_shared<DAGGraph>(name.GetString());
```

**改动后：**
```cpp
ge::AscendString name;
if (ge_graph->GetName(name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: GetName returned error");
  return ge::GRAPH_FAILED;
}
GELOGI("FromGEGraph start: graph name=%s", name.GetString());
dag = std::make_shared<DAGGraph>(name.GetString());
```

#### 2. ConvertNodes 函数（第77-78行）

**改动前：**
```cpp
ge::AscendString name, type;
(void)gnode.GetName(name);
(void)gnode.GetType(type);

auto dag_node = dag.AddNode(name.GetString(), type.GetString());
```

**改动后：**
```cpp
ge::AscendString name, type;
if (gnode.GetName(name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: GetName failed for gnode");
  return graphStatus::INVALID_NODE;
}
if (gnode.GetType(type) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: GetType failed for gnode %s", name.GetString());
  return graphStatus::INVALID_NODE;
}

auto dag_node = dag.AddNode(name.GetString(), type.GetString());
```

#### 3. ConvertEdges 函数 - src_name（第100行）

**改动前：**
```cpp
ge::AscendString src_name;
(void)gnode.GetName(src_name);
auto src_node = dag.FindNode(src_name.GetString());
```

**改动后：**
```cpp
ge::AscendString src_name;
if (gnode.GetName(src_name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: GetName failed for src gnode");
  return graphStatus::INVALID_NODE;
}
auto src_node = dag.FindNode(src_name.GetString());
```

#### 4. ConvertEdges 函数 - dst_name（第115行）

**改动前：**
```cpp
ge::AscendString dst_name;
(void)dst_gnode->GetName(dst_name);
auto dst_node = dag.FindNode(dst_name.GetString());
```

**改动后：**
```cpp
ge::AscendString dst_name;
if (dst_gnode->GetName(dst_name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: GetName failed for dst gnode");
  return graphStatus::INVALID_NODE;
}
auto dst_node = dag.FindNode(dst_name.GetString());
```

#### 5. ConvertEdges 函数 - dst_name（第139行，控制边）

**改动前：**
```cpp
ge::AscendString dst_name;
(void)dst_gnode->GetName(dst_name);
auto dst_node = dag.FindNode(dst_name.GetString());
```

**改动后：**
```cpp
ge::AscendString dst_name;
if (dst_gnode->GetName(dst_name) != ge::GRAPH_SUCCESS) {
  GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: GetName failed for dst gnode (control edge)");
  return graphStatus::INVALID_NODE;
}
auto dst_node = dag.FindNode(dst_name.GetString());
```

#### 6. RefreshStreamIdsToGE 函数（第188行）

**改动前：**
```cpp
ge::AscendString node_type;
(void)gnode->GetType(node_type);
std::string type_str(node_type.GetString());
if (type_str == "Data" || type_str == "NetOutput") {
  ...
}
```

**改动后：**
```cpp
ge::AscendString node_type;
if (gnode->GetType(node_type) != ge::GRAPH_SUCCESS) {
  GELOGW("GetType failed for node %s, treat as unknown type and skip",
         dag_node->GetName().c_str());
  ++skip_count;
  continue;
}
std::string type_str(node_type.GetString());
if (type_str == "Data" || type_str == "NetOutput") {
  ...
}
```

#### 7. dag_stream_allocator_pass.cc（第40行）

**当前状态：**
```cpp
(void)context.AllocateNextStreamId();
```

**修改策略：** 保留 `(void)`，无需修改。返回值为 int64_t（新 stream_id），非错误码。

## 修改汇总

| 位置 | 文件 | 策略 | 修改内容 |
|------|------|------|----------|
| 第42行 | dag_adapter.cc | 严格 | 添加返回值检查，失败返回 GRAPH_FAILED |
| 第77行 | dag_adapter.cc | 严格 | 添加返回值检查，失败返回 INVALID_NODE |
| 第78行 | dag_adapter.cc | 严格 | 添加返回值检查，失败返回 INVALID_NODE |
| 第100行 | dag_adapter.cc | 严格 | 添加返回值检查，失败返回 INVALID_NODE |
| 第115行 | dag_adapter.cc | 严格 | 添加返回值检查，失败返回 INVALID_NODE |
| 第139行 | dag_adapter.cc | 严格 | 添加返回值检查，失败返回 INVALID_NODE |
| 第188行 | dag_adapter.cc | 容错 | 添加返回值检查，失败记录警告并跳过 |
| 第40行 | dag_stream_allocator_pass.cc | 保留 | 无需修改 |

## 影响范围

### 修改文件
- `compiler/graph/build/stream/dag_adapter.cc`

### 不修改文件
- `compiler/graph/build/stream/dag_stream_allocator_pass.cc`

### 测试影响
- 需验证现有测试是否覆盖 GetName/GetType 失败场景
- 可能需要添加边界测试用例

## 验证标准

- 所有 `(void)` 使用已分析并规范化处理
- 转换阶段采用严格处理策略
- 刷新阶段采用容错处理策略
- 编译通过
- 单元测试通过
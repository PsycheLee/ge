# 外层 FusedGraph 函数模板

## 固定数据类型版本

```cpp
ge::ComputeGraphPtr ShareGraph::{FunctionName}FusedGraph(size_t dims_size) {
  auto builder = GraphBuilder("{graph_name}_test");

  // 创建 data 节点
  {DATA_NODES}

  // 创建 AscGraph 节点
  auto ascbc = builder.AddNode("ascbc", "AscGraph", {input_count}, 1);
  auto netoutput = builder.AddNode("netoutput1", ge::NETOUTPUT, 1, 0);

  // 连接边
  {EDGES}

  // 获取计算图
  ComputeGraphPtr compute_graph = builder.GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }

  // 创建并序列化子图
  auto ascbc_node = compute_graph->FindNode("ascbc");
  ge::AscGraph sub_graph("{graph_name}");
  Create{FunctionName}AscGraph(sub_graph, dims_size, ge::DataType::DT_FLOAT);

  std::string sub_graph_str;
  ge::AscGraphUtils::SerializeToReadable(sub_graph, sub_graph_str);
  ge::AttrUtils::SetStr(ascbc_node->GetOpDescBarePtr(), "ascgraph", sub_graph_str);

  return compute_graph;
}
```

**注意**：DT_FLOAT 应根据实际数据类型替换为 DT_FLOAT16、DT_INT8 等

## 可配置数据类型版本

```cpp
ge::ComputeGraphPtr ShareGraph::{FunctionName}FusedGraph(size_t dims_size, ge::DataType dtype) {
  // ... 其余代码相同
  Create{FunctionName}AscGraph(sub_graph, dims_size, dtype);
  // ...
}
```

## 模板变量说明

| 变量 | 说明 | 示例 |
|------|------|------|
| {FunctionName} | 函数名（大驼峰） | AddAbsFloat |
| {graph_name} | 图名称（小写下划线） | add_abs_float |
| {input_count} | 输入数量 | 2 |
| {dtype} | 数据类型（枚举值） | ge::DataType::DT_FLOAT |
| {DATA_NODES} | Data 节点代码 | 见下方 |
| {EDGES} | 边连接代码 | 见下方 |

**生成时替换规则**：
- 第 28 行的 `ge::DataType::DT_FLOAT` 应替换为用户指定的 dtype
- 例如：`DT_FLOAT16`、`DT_INT8`、`DT_INT32` 等

## DATA_NODES 生成规则

### 单输入（inputs: 1）

```cpp
auto data0 = builder.AddNode("data0", "Data", 0, 1);
ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);
```

### 双输入（inputs: 2）

```cpp
auto data0 = builder.AddNode("data0", "Data", 0, 1);
ge::AttrUtils::SetInt(data0->GetOpDescBarePtr(), "_parent_node_index", 0);
auto data1 = builder.AddNode("data1", "Data", 0, 1);
ge::AttrUtils::SetInt(data1->GetOpDescBarePtr(), "_parent_node_index", 1);
```

## EDGES 生成规则

### 单输入（inputs: 1）

```cpp
builder.AddDataEdge(data0, 0, ascbc, 0);
builder.AddDataEdge(ascbc, 0, netoutput, 0);
```

### 双输入（inputs: 2）

```cpp
builder.AddDataEdge(data0, 0, ascbc, 0);
builder.AddDataEdge(data1, 0, ascbc, 1);
builder.AddDataEdge(ascbc, 0, netoutput, 0);
```
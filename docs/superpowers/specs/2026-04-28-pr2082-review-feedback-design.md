# PR #2082 检视意见修改设计

## 概述

本文档针对 PR #2082（minidag）提出的 17 条检视意见进行设计方案说明，涵盖设计理念、错误处理、代码清理、测试完善等方面的改动。

## 检视意见分类

| 分组 | 意见编号 | 类型 |
|------|----------|------|
| 设计理念 | #4, #5, #6 | 职责分离、接口删除 |
| 错误处理 | #7, #8, #9, #10, #11, #12, #13 | 返回值校验、报错处理 |
| 代码清理 | #15, #16 | 删除自定义策略 |
| Adapter 过滤 | #14 | 类型过滤 |
| API 清理 | #3 | 删除 Apply 函数 |
| 测试完善 | #17 | ST 测试改造 |

---

## 一、设计理念改动（意见 #4, #5, #6）

### 问题分析

当前 DAGGraph 硬编码了 GE 的节点类型概念（"Data"、"NetOutput"），违反了 DAGGraph 与 ComputeGraph 解耦的设计原则。

检视者观点：
- DAGGraph 是一套完全与 ComputeGraph 解耦的数据结构，不应限制节点数据类型
- 流分配算法不应关注节点是否为输入输出
- 职责分离：DAGGraph 只负责图结构和流分配，Adapter 负责 GE 类型过滤

### 设计方案

**删除接口**：

| 文件 | 删除内容 |
|------|----------|
| dag_graph.h:37-38 | `GetInputNodes()` 和 `GetOutputNodes()` 接口声明 |
| dag_graph.cc:85-103 | `GetInputNodes()` 和 `GetOutputNodes()` 实现 |
| dag_stream_allocator.h:40 | `IsDataOrOutputNode()` 私有方法声明 |
| dag_stream_allocator.cc:26-29 | ByTopological 中 Data/NetOutput 特殊处理 |
| dag_stream_allocator.cc:64-70 | `IsDataOrOutputNode()` 实现 |

**职责划分**：

- **DAGGraph**：纯粹的图数据结构，不关心节点类型语义
- **DagStreamAllocator**：通用流分配算法，给所有节点分配 stream_id
- **DAGAdapter**：GE 类型过滤，RefreshStreamIdsToGE 中跳过 Data/NetOutput

---

## 二、错误处理改动（意见 #7-13）

### 问题分析

当前 FromGEGraph 返回 `shared_ptr<DAGGraph>`，无法传递错误信息；ConvertNodes/ConvertEdges 中 nullptr 情况仅用 continue 跳过，未报错；AddEdge 返回值未校验。

### 设计方案

**FromGEGraph 返回类型改造**：

```cpp
// 改动前
static std::shared_ptr<DAGGraph> FromGEGraph(const ge::ConstGraphPtr& ge_graph);

// 改动后
static ge::graphStatus FromGEGraph(const ge::ConstGraphPtr& ge_graph,
                                    std::shared_ptr<DAGGraph>& dag);
```

**错误处理策略（A1 + B1）**：

| 位置 | 场景 | 处理方式 |
|------|------|----------|
| ConvertNodes | dag_node nullptr（同名节点） | GELOGE + return GRAPH_FAILED |
| ConvertEdges 数据边 | src_node nullptr | GELOGE + return GRAPH_FAILED |
| ConvertEdges 数据边 | dst_node nullptr | GELOGE + return GRAPH_FAILED |
| ConvertEdges 数据边 | AddEdge 失败 | 校验返回值，失败时 return GRAPH_FAILED |
| ConvertEdges 控制边 | dst_node nullptr | GELOGE + return GRAPH_FAILED |
| ConvertEdges 控制边 | AddEdge 失败 | 校验返回值，失败时 return GRAPH_FAILED |

---

## 三、代码清理改动（意见 #15, #16）

### 问题分析

dag_stream_allocator_pass.cc 中定义了匿名 namespace 的 `BalancedStreamAllocation` 函数，并在 pass 中通过 `Apply` 调用。检视者认为正式上库时应使用 dag_stream_allocator 的内置算法。

### 设计方案

删除 dag_stream_allocator_pass.cc 中的：
- 匿名 namespace 的 `BalancedStreamAllocation` 函数（19-41行）
- 调用 `Apply` 的代码，改用 `ByTopological`

改动后的 pass 流程：
```cpp
minidag::StreamAllocConfig config{-1, 0};
minidag::DagStreamAllocator::ByTopological(*dag, config);
```

---

## 四、Adapter 层过滤（意见 #14）

### 问题分析

RefreshStreamIdsToGE 当前会刷新所有节点的 stream_id 到 GE，包括 Data/NetOutput。根据职责分离原则，Adapter 层应负责过滤这些特殊节点。

### 设计方案

在 RefreshStreamIdsToGE 中，FindNodeByName 后增加类型判断：

```cpp
ge::AscendString node_type;
(void)gnode.GetType(node_type);
std::string type_str(node_type.GetString());
if (type_str == "Data" || type_str == "NetOutput") {
  GELOGD("Skip Data/NetOutput node: %s", dag_node->GetName().c_str());
  ++skip_count;
  continue;
}
```

---

## 五、API 清理改动（意见 #3）

### 问题分析

`Apply` 函数用于自定义回调流分配，当前无实际使用场景。遵循 YAGNI 原则删除。

### 设计方案

删除内容：

| 文件 | 删除内容 |
|------|----------|
| dag_stream_allocator.h:26-27 | `StreamAllocFunc` 类型定义 |
| dag_stream_allocator.h:35-36 | `Apply()` 静态方法声明 |
| dag_stream_allocator.cc:51-62 | `Apply()` 实现 |
| dag_test.cc:301-323 | `CustomCallback` 测试用例 |

---

## 六、测试完善改动（意见 #17）

### 问题分析

UT 测试中定义了与 pass 文件相同的 `BalancedStreamAllocation` 函数，验证逻辑不够完善（仅检查 `has_non_zero_stream`）。

### 设计方案

删除 dag_stream_allocator_pass_test.cc 中：
- `BalancedStreamAllocation` 函数（31-51行）
- RegisterMiniDAGStreamPass 中改用 `ByTopological`

完善验证逻辑：
```cpp
// 验证具体 stream_id 分配
for (const auto &node : compute_graph->GetAllNodes()) {
  auto op_desc = node->GetOpDesc();
  std::string type = op_desc->GetType();
  int64_t stream_id = op_desc->GetStreamId();

  if (type == "Data" || type == "NetOutput") {
    // Data/NetOutput 应跳过，保持默认值或原有分配
    EXPECT_LE(stream_id, 1);
  } else {
    // 计算节点应按拓扑序分配
    EXPECT_GE(stream_id, 0);
  }
}
```

---

## 七、影响范围汇总

| 类型 | 文件路径 |
|------|----------|
| 头文件 | compiler/graph/build/dag/dag_graph.h |
| 头文件 | compiler/graph/build/dag/dag_stream_allocator.h |
| 头文件 | compiler/graph/build/stream/dag_adapter.h |
| 实现文件 | compiler/graph/build/dag/dag_graph.cc |
| 实现文件 | compiler/graph/build/dag/dag_stream_allocator.cc |
| 实现文件 | compiler/graph/build/stream/dag_adapter.cc |
| 实现文件 | compiler/graph/build/stream/dag_stream_allocator_pass.cc |
| 测试文件 | tests/ge/ut/ge/graph/build/dag/dag_test.cc |
| 测试文件 | tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc |

---

## 八、实施顺序

1. **阶段一：接口删除与职责分离**
   - 删除 GetInputNodes/GetOutputNodes
   - 删除 IsDataOrOutputNode
   - 修改 ByTopological 逻辑

2. **阶段二：错误处理改造**
   - FromGEGraph 返回类型改造
   - ConvertNodes/ConvertEdges 报错处理
   - AddEdge 返回值校验

3. **阶段三：代码清理**
   - 删除 Apply 函数
   - 删除 BalancedStreamAllocation
   - pass 改用 ByTopological

4. **阶段四：Adapter 过滤**
   - RefreshStreamIdsToGE 增加 Data/NetOutput 过滤

5. **阶段五：测试完善**
   - 删除 UT 中的 BalancedStreamAllocation
   - 完善验证逻辑
   - 删除 CustomCallback 测试用例

---

## 九、验证方法

- 编译通过
- UT 测试通过
- 功能验证：Data/NetOutput 节点不被刷新 stream_id
- 功能验证：同名节点报错
- 功能验证：ByTopological 正常工作
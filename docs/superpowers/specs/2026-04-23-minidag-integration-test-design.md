# minidag 联动测试设计

## 目的

本文档描述 minidag 与 GE 联动的测试设计，覆盖 GE 图转 DAG 图、stream ID 刷新、端到端流程等场景，确保 DAGAdapter 在真实 GE 环境下正确工作。

## 范围

- 扩展 `dag_adapter_test.cc` 添加单元测试（场景 A/B/D）
- 新建 `dag_adapter_integration_test.cc` 添加集成测试（场景 C/E）
- 不修改已有测试文件
- 不修改 DAGAdapter 实现代码

# 总体概述

## 软件概述

### 项目介绍

DAGAdapter 是 minidag 与 GE 的桥接层，提供三个核心接口：
- `FromGEGraph`：将 GE ConstGraph 转换为 DAGGraph
- `RefreshStreamIdsToGE`：将 DAGGraph 的 stream ID 刷新到 GE GNode
- `ToGEStatus`：错误码转换（已实现）

当前测试仅覆盖 ToGEStatus 的单元测试，缺少联动测试。

### 产品环境介绍

minidag 作为 GE 编译器内部的流分配子模块，通过 DAGAdapter 与 GE 交互：
- 在 CustomStreamPass 中调用 DAGAdapter
- 流分配算法（ByTopological）在 DAGGraph 上运行
- 分配结果通过 RefreshStreamIdsToGE 回写到 GE

## 设计约束

- 单元测试不依赖完整 GE 环境（使用 fake/mock）
- 集成测试使用 ge_running_env_faker（类似 custom_stream_pass_unittest.cc）
- 集成测试需要初始化 GE 环境（SetUpTestSuite）
- 遵循现有测试文件命名和结构规范

## 假设和依赖关系

- 依赖 ge_running_env_faker 和 ShareGraph 工具
- 依赖已有的 custom_stream_pass_unittest.cc 作为集成测试模板

# 测试设计

## 测试架构

```
tests/ge/ut/ge/graph/build/dag/
├── dag_test.cc              # DAGGraph/DAGNode/DAGEdge 核心单元测试（已有）
├── dag_log_test.cc          # DagLog 单元测试（已有）
├── dag_adapter_test.cc      # DAGAdapter 单元测试（扩展）
└── dag_adapter_integration_test.cc  # DAGAdapter 集成测试（新建）
```

## 测试覆盖矩阵

| 场景 | 描述 | 测试文件 | 测试框架 | 优先级 |
|------|------|---------|---------|-------|
| A | FromGEGraph 正确性 | dag_adapter_test.cc | gtest + fake | 最高 |
| B | RefreshStreamIdsToGE 正确性 | dag_adapter_test.cc | gtest + fake | 高 |
| C | 端到端流程 | dag_adapter_integration_test.cc | ge_running_env | 中 |
| E | 真实算法联动 | dag_adapter_integration_test.cc | ge_running_env | 中 |
| D | 边界/异常场景 | dag_adapter_test.cc | gtest + fake | 低 |

---

## 单元测试设计（dag_adapter_test.cc 扩展）

### 场景 A：FromGEGraph 正确性

```cpp
// A1: 节点数量正确
TEST_F(DAGAdapterTest, FromGEGraph_NodeCount) {
  // 构建包含 3 个节点的 fake GE Graph
  // 调用 FromGEGraph
  // 验证 dag.GetNodeCount() == 3
}

// A2: 边数量正确（数据边+控制边）
TEST_F(DAGAdapterTest, FromGEGraph_EdgeCount) {
  // 构建包含 2 条数据边、1 条控制边的 fake GE Graph
  // 调用 FromGEGraph
  // 验证 dag.GetEdgeCount() == 3
}

// A3: 拓扑序正确（与 GE 拓扑序一致）
TEST_F(DAGAdapterTest, FromGEGraph_TopoOrder) {
  // 构建已知拓扑序的 GE Graph（Data→Add→NetOutput）
  // 调用 FromGEGraph
  // 验证 dag.GetAllNodes() 的 topo_id 顺序正确
}

// A4: 节点类型正确
TEST_F(DAGAdapterTest, FromGEGraph_NodeTypes) {
  // 构建包含 Data、Add、NetOutput 的 GE Graph
  // 调用 FromGEGraph
  // 验证各 DAGNode.GetType() 正确
}
```

### 场景 B：RefreshStreamIdsToGE 正确性

```cpp
// B1: stream_id 正确设置到 GE GNode
TEST_F(DAGAdapterTest, RefreshStreamIdsToGE_StreamIdSet) {
  // 构建 DAGGraph，设置某节点 stream_id = 5
  // 构建对应的 fake GE Graph（同节点名）
  // 调用 RefreshStreamIdsToGE
  // 验证 GE GNode 的 stream_id == 5
}

// B2: 多节点批量刷新
TEST_F(DAGAdapterTest, RefreshStreamIdsToGE_MultipleNodes) {
  // 构建 DAGGraph 包含 3 个节点，分别设置 stream_id = 0, 1, 2
  // 调用 RefreshStreamIdsToGE
  // 验证所有 GE GNode 的 stream_id 正确
}

// B3: 返回值正确
TEST_F(DAGAdapterTest, RefreshStreamIdsToGE_ReturnStatus) {
  // 正常场景返回 GRAPH_SUCCESS
  // 异常场景（ge_graph=null）返回 GRAPH_FAILED
}
```

### 场景 D：边界/异常场景

```cpp
// D1: 空图转换
TEST_F(DAGAdapterTest, FromGEGraph_EmptyGraph) {
  // 构建空 GE Graph（无节点）
  // 调用 FromGEGraph
  // 验证返回的 DAGGraph node_count = 0, edge_count = 0
}

// D2: null 输入
TEST_F(DAGAdapterTest, FromGEGraph_NullInput) {
  // 调用 FromGEGraph(nullptr)
  // 验证返回 nullptr
}

// D3: 节点不存在时跳过
TEST_F(DAGAdapterTest, RefreshStreamIdsToGE_NodeNotFound) {
  // DAGGraph 包含节点 A，GE Graph 不包含节点 A
  // 调用 RefreshStreamIdsToGE
  // 验证不报错，返回 GRAPH_SUCCESS
}

// D4: 无效 stream_id 时跳过
TEST_F(DAGAdapterTest, RefreshStreamIdsToGE_InvalidStreamId) {
  // DAGGraph 节点 stream_id = INVALID_STREAM_ID（-1）
  // 调用 RefreshStreamIdsToGE
  // 验证该节点被跳过，GE GNode stream_id 未被修改
}
```

---

## 集成测试设计（dag_adapter_integration_test.cc 新建）

### 测试框架初始化

```cpp
class DAGAdapterIntegrationTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<string, string> options;
    GELib::Initialize(options);
    GeRunningEnvFaker().Reset()
      .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(FakeOp(DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ADD).InfoStoreAndBuilder("AIcoreEngine"))
      .Install(FakeOp(NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(CONV).InfoStoreAndBuilder("AIcoreEngine"))
      .Install(FakeOp(RELU).InfoStoreAndBuilder("AIcoreEngine"))
      .Install(FakeOp(POOL).InfoStoreAndBuilder("AIcoreEngine"));
  }

  static void TearDownTestSuite() {
    GELib::GetInstance()->Finalize();
  }
};
```

### 场景 C：端到端流程

```cpp
// C1: 简单图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_SimpleGraph) {
  // 1. 使用 ShareGraph 构建 GE 图（Data→Add→NetOutput）
  // 2. 调用 FromGEGraph 转换为 DAGGraph
  // 3. 调用 ByTopological 分配 stream
  // 4. 调用 RefreshStreamIdsToGE 刷新回 GE
  // 5. 验证 GE GNode 的 stream_id 符合预期
}

// C2: 多节点图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_MultiNodeGraph) {
  // Data→Conv→Relu→Pool→NetOutput
  // 验证各节点 stream_id 拓扑分配正确
}

// C3: 控制边图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_ControlEdgeGraph) {
  // 包含控制边的 GE 图
  // 验证控制边不影响 stream 分配
}
```

### 场景 E：与真实流分配算法联动

```cpp
// E1: ByTopological 无上限场景
TEST_F(DAGAdapterIntegrationTest, ByTopological_NoLimit) {
  // max_stream_id = -1
  // 验证各节点按拓扑序分配不同 stream
  // 验证 required_streams = 实际使用数量
}

// E2: ByTopological 有上限场景
TEST_F(DAGAdapterIntegrationTest, ByTopological_WithLimit) {
  // max_stream_id = 2
  // 验证 stream_id 循环分配在 [0, 1, 2] 范围内
}

// E3: Data/NetOutput 固定 stream 0
TEST_F(DAGAdapterIntegrationTest, ByTopological_DataNetOutputFixedStream0) {
  // 验证 Data 和 NetOutput 节点始终分配 stream 0
  // 验证不受 max_stream_id 影响
}

// E4: required_streams 计算正确
TEST_F(DAGAdapterIntegrationTest, ByTopological_RequiredStreamsCorrect) {
  // 验证 config.required_streams 与实际最大 stream_id + 1 一致
}
```

---

## CMakeLists.txt 修改

在 `tests/ge/ut/ge/CMakeLists.txt` 的 MULTI_PARTS_TEST_FILES 中添加：

```cmake
    "graph/build/dag/dag_test.cc"
    "graph/build/dag/dag_log_test.cc"
    "graph/build/dag/dag_adapter_test.cc"
    "graph/build/dag/dag_adapter_integration_test.cc"
```

---

## DT 设计

### 测试边界

| 测试类型 | 测试入口 | 测试出口 | 打桩模块 |
|---------|---------|---------|---------|
| 单元测试 | DAGAdapter 静态方法 | 返回值/DAGGraph 状态 | Fake GE Graph |
| 集成测试 | ShareGraph 构建 GE 图 | GE GNode stream_id | 无（真实环境） |

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| 功能 | FromGEGraph 转换正确性 | 构建已知 GE 图，验证 DAG 属性 | UT |
| 功能 | RefreshStreamIdsToGE 刷新正确性 | 设置 stream_id，验证 GE 状态 | UT |
| 功能 | 端到端流程 | 构建完整流程，验证最终状态 | IT |
| 功能 | 算法联动 | 调用 ByTopological，验证分配结果 | IT |
| 边界 | 空图/null/不存在 | 异常输入，验证正确处理 | UT |

---

## 验收标准

1. 单元测试全部通过（A/B/D 场景，共 12 个测试）
2. 集成测试全部通过（C/E 场景，共 7 个测试）
3. 测试覆盖 DAGAdapter 所有公开接口
4. 测试文件已添加到 CMakeLists.txt
5. 代码已 commit
# MiniDAG 设计规格说明 V2

**日期**: 2026-04-20
**版本**: v2.0
**状态**: 待批准
**更新说明**: 目录结构调整，Adapter 放到 stream 目录，DAG 核心层放到独立 dag 目录

---

## 1. 概述

### 1.1 项目背景

当前GE框架的流分配机制仅基于引擎分流策略，存在以下问题：
- 未考虑图结构并发，Core利用率差距20%+
- 推荐场景下Device侧并发度远小于竞品
- 缺乏成本建模能力

本项目旨在实现一个独立的DAG数据结构，支持灵活的流分配算法，并通过Adapter与GE Graph互转，验证更优的流分配策略。

### 1.2 设计目标

**MVP核心目标**：
1. 实现无GE依赖的纯DAG数据结构
2. 提供拓扑序流分配策略验证基本流程
3. 支持自定义回调用于新算法验证
4. 通过Adapter实现GE Graph双向转换
5. 集成CustomPass完成端到端闭环

**验收标准**：
- 核心层独立编译运行（无GE头文件依赖）
- 核心层UT测试全部通过
- FromGEGraph转换正确（节点/边数量匹配）
- RefreshStreamIdsToGE成功设置stream ID
- CustomPass注册成功并可被GE调用

### 1.3 典型使用场景

```
GE Graph ──(FromGEGraph)──> DAGGraph ──(流分配算法)──> DAGGraph' ──(RefreshStreamIdsToGE)──> GE Graph'
```

用户在CustomPass回调中完成完整流程：
```cpp
REGISTER_CUSTOM_PASS("MyDagStreamAllocator")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) {
        auto dag = DAGAdapter::FromGEGraph(graph);
        DagStreamAllocator::ByTopological(*dag, 4);
        return DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

---

## 2. 整体架构

### 2.1 分层架构

```
┌─────────────────────────────────────────────────────────┐
│                     用户层                               │
│  REGISTER_CUSTOM_PASS("MyAllocator")                    │
└─────────────────────────────────────────────────────────┘
                          │ 调用
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   Adapter层 (依赖GE)                     │
│  DAGAdapter::FromGEGraph()        ← GE → DAG转换        │
│  DAGAdapter::RefreshStreamIdsToGE ← DAG → GE刷新        │
│  位置: compiler/graph/build/stream/dag_adapter.h/cc     │
└─────────────────────────────────────────────────────────┘
                          │ 调用
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    核心层 (无GE依赖)                     │
│  DAGGraph/DAGNode/DAGEdge        ← 纯数据结构           │
│  DagStreamAllocator::ByTopological  ← 内置策略              │
│  位置: compiler/graph/build/dag/                        │
│  命名空间: minidag                                       │
└─────────────────────────────────────────────────────────┘
```

### 2.2 模块职责边界

| 层 | 职责 | 依赖 | 编译独立性 |
|---|------|------|-----------|
| **核心层** | 纯DAG数据结构 + 流分配算法 | 无GE依赖，仅标准库 | 可独立编译、测试 |
| **Adapter层** | GE转换 + CustomPass集成 | 依赖GE头文件和库 | 需链接GE |

### 2.3 文件组织

```
compiler/graph/build/
├── stream/                              # 现有目录，新增 Adapter
│   ├── dag_stream_allocator.h/cc            # 现有 GE 流分配
│   ├── logical_dag_stream_allocator.h/cc    # 现有
│   ├── ...                               # 其他现有文件
│   ├── dag_adapter.h                    # 【新增】minidag::DAGAdapter
│   └── dag_adapter.cc                   # 【新增】FromGEGraph, RefreshStreamIdsToGE
│
├── dag/                                 # 【新增】核心层目录（扁平结构）
│   ├── dag_types.h                          # graphStatus, INVALID_STREAM_ID
│   ├── dag_node.h                       # DAGNode 类声明
│   ├── dag_node.cc                      # DAGNode 类实现
│   ├── dag_edge.h                       # DAGEdge 类声明
│   ├── dag_edge.cc                      # DAGEdge 类实现
│   ├── dag_graph.h                      # DAGGraph 类声明
│   ├── dag_graph.cc                     # DAGGraph 类实现
│   ├── dag_stream_allocator.h               # minidag::DagStreamAllocator 声明
│   └── dag_stream_allocator.cc              # minidag::DagStreamAllocator 实现
│
├── memory/                              # 现有目录
│   └── ...

tests/ge/
├── ut/graph/build/
│   └── dag/                             # 【新增】核心层 UT（无 GE 依赖）
│       ├── dag_graph_test.cc
│       └── stream_allocator_test.cc
│
└── st/graph/build/
    └── stream/                          # 【新增】Adapter ST
        ├── dag_adapter_test.cc
        └── custom_pass_integration_test.cc
```

---

## 3. 核心层详细设计

### 3.1 类型定义 (dag_types.h)

```cpp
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

} // namespace minidag
```

### 3.2 DAGNode (dag_node.h)

```cpp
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

} // namespace minidag
```

**关键设计点**：
- `stream_id_` 初始化为 `INVALID_STREAM_ID (-1)`
- `topo_id_` 存储拓扑序，由Adapter从GE复用
- 使用 `weak_ptr` 存储边引用，避免循环引用
- `enable_shared_from_this` 支持在回调中安全获取节点引用

### 3.3 DAGEdge (dag_edge.h)

```cpp
namespace minidag {

class DAGEdge {
public:
    DAGEdge(std::shared_ptr<DAGNode> src_node, int32_t src_port,
            std::shared_ptr<DAGNode> dst_node, int32_t dst_port);

    std::shared_ptr<DAGNode> GetSrcNode() const;  // 通过weak_ptr.lock()获取
    int32_t GetSrcPort() const;
    std::shared_ptr<DAGNode> GetDstNode() const;
    int32_t GetDstPort() const;

private:
    std::weak_ptr<DAGNode> src_node_;  // 节点由Graph管理生命周期
    std::weak_ptr<DAGNode> dst_node_;
    int32_t src_port_;
    int32_t dst_port_;
};

} // namespace minidag
```

**关键设计点**：
- 不区分数据边和控制边，统一处理
- 数据边：`src_port`/`dst_port` 为实际端口值
- 控制边：`src_port = -1`, `dst_port = -1`
- 节点使用 `weak_ptr` 引用，生命周期由DAGGraph管理

### 3.4 DAGGraph (dag_graph.h)

```cpp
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
    std::vector<std::shared_ptr<DAGNode>> GetAllNodes() const;  // 按添加顺序返回

    // 边操作
    graphStatus AddEdge(std::shared_ptr<DAGNode> src, int32_t src_port,
                        std::shared_ptr<DAGNode> dst, int32_t dst_port);
    std::vector<std::shared_ptr<DAGEdge>> GetAllEdges() const;

    // 输入输出节点（Data和NetOutput类型）
    std::vector<std::shared_ptr<DAGNode>> GetInputNodes() const;
    std::vector<std::shared_ptr<DAGNode>> GetOutputNodes() const;

private:
    std::string name_;
    std::unordered_map<std::string, std::shared_ptr<DAGNode>> nodes_;  // 按名索引
    std::vector<std::shared_ptr<DAGEdge>> edges_;  // 图持有边生命周期
};

} // namespace minidag
```

**关键设计点**：
- `unordered_map` 提供O(1)节点查找
- `vector` 存储边，图持有边生命周期
- `GetAllNodes()` 按添加顺序返回，FromGEGraph时按GE拓扑序添加

### 3.5 DagStreamAllocator (dag_stream_allocator.h)

```cpp
namespace minidag {

// 流分配回调类型（用于自定义算法验证）
using StreamAllocFunc = std::function<void(DAGGraph&)>;

class DagStreamAllocator {
public:
    // 内置策略：拓扑序轮询分配
    static void ByTopological(DAGGraph& graph, int32_t max_streams);

    // 自定义回调：用于新算法验证
    static void Apply(DAGGraph& graph, StreamAllocFunc func);

    // 禁止实例化
    DagStreamAllocator() = delete;

private:
    static bool IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node);
};

} // namespace minidag
```

**ByTopological算法实现**：

```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, int32_t max_streams) {
    // GetAllNodes() 已按拓扑序排列（FromGEGraph时设置）
    auto all_nodes = graph.GetAllNodes();
    int64_t stream_counter = 0;

    for (auto& node : all_nodes) {
        if (IsDataOrOutputNode(node)) {
            // Data和NetOutput固定分配到stream 0
            node->SetStreamId(0);
        } else {
            // 其他节点循环分配到 1, 2, ..., max_streams
            int64_t stream_id = (stream_counter % max_streams) + 1;
            node->SetStreamId(stream_id);
            stream_counter++;
        }
    }
}

bool DagStreamAllocator::IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node) {
    auto type = node->GetType();
    return (type == "Data" || type == "NetOutput");
}
```

---

## 4. Adapter层详细设计

### 4.1 DAGAdapter (dag_adapter.h)

```cpp
#include "graph/build/dag/dag_graph.h"  // 引用核心层
#include "graph/compute_graph.h"        // GE依赖

namespace minidag {

class DAGAdapter {
public:
    // 从GE Graph转换到DAGGraph
    static std::shared_ptr<DAGGraph> FromGEGraph(const ge::ConstGraphPtr& ge_graph);

    // 将DAGGraph的stream ID刷新到GE Graph
    static ge::Status RefreshStreamIdsToGE(
        const DAGGraph& dag,
        const ge::ConstGraphPtr& ge_graph,
        ge::StreamPassContext& context
    );

    // 禁止实例化
    DAGAdapter() = delete;

private:
    static void ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
    static void ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
};

} // namespace minidag
```

### 4.2 FromGEGraph实现

```cpp
std::shared_ptr<DAGGraph> DAGAdapter::FromGEGraph(const ge::ConstGraphPtr& ge_graph) {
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
        if (src_node == nullptr) continue;

        // 转换数据边
        for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
            auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
            for (const auto& [dst_gnode, dst_port] : dst_pairs) {
                ge::AscendString dst_name;
                (void)dst_gnode->GetName(dst_name);
                auto dst_node = dag.FindNode(dst_name.GetString());
                if (dst_node == nullptr) continue;

                (void)dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
            }
        }

        // 转换控制边
        for (const auto& dst_gnode : gnode.GetOutControlNodes()) {
            ge::AscendString dst_name;
            (void)dst_gnode->GetName(dst_name);
            auto dst_node = dag.FindNode(dst_name.GetString());
            if (dst_node == nullptr) continue;

            // 控制边：src_port = -1, dst_port = -1
            (void)dag.AddEdge(src_node, -1, dst_node, -1);
        }
    }
}
```

### 4.3 RefreshStreamIdsToGE实现

```cpp
ge::Status DAGAdapter::RefreshStreamIdsToGE(
    const DAGGraph& dag,
    const ge::ConstGraphPtr& ge_graph,
    ge::StreamPassContext& context) {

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
```

**关键设计点**：
- **不缓存GNode**：通过FindNodeByName查找，避免生命周期管理问题
- **复用GE拓扑序**：GetAllNodes()返回顺序即为拓扑序
- **同时转换数据边和控制边**：控制边端口设为 -1

---

## 5. CustomPass集成示例

```cpp
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "register/register_custom_pass.h"

// 内置策略使用示例
REGISTER_CUSTOM_PASS("MiniDAGDagStreamAllocator")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        minidag::DagStreamAllocator::ByTopological(*dag, 4);
        return minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);

// 自定义算法验证示例
REGISTER_CUSTOM_PASS("CustomDagStreamAllocator")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);

        minidag::DagStreamAllocator::Apply(*dag, [](minidag::DAGGraph& g) {
            int64_t stream1_count = 0;
            int64_t stream2_count = 0;

            for (auto& node : g.GetAllNodes()) {
                if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
                    node->SetStreamId(0);
                } else {
                    if (stream1_count <= stream2_count) {
                        node->SetStreamId(1);
                        stream1_count++;
                    } else {
                        node->SetStreamId(2);
                        stream2_count++;
                    }
                }
            }
        });

        return minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

---

## 6. 测试策略

### 6.1 核心层UT测试（无GE依赖）

**位置**: `tests/ge/ut/graph/build/dag/`

| 测试用例 | 测试内容 | 优先级 |
|---------|---------|--------|
| `DAGGraphTest.AddNodeBasic` | 节点添加、计数、默认值 | P0 |
| `DAGGraphTest.AddEdgeBasic` | 边添加、连接验证 | P0 |
| `DAGGraphTest.NodeConnection` | 输入输出节点访问 | P0 |
| `DAGGraphTest.ControlEdge` | 控制边（port=-1）处理 | P0 |
| `DagStreamAllocatorTest.ByTopological` | 拓扑序分配验证 | P0 |
| `DagStreamAllocatorTest.CustomCallback` | 自定义回调验证 | P0 |

**示例测试代码**：

```cpp
TEST(DAGGraphTest, AddEdgeBasic) {
    minidag::DAGGraph graph("test");
    auto data = graph.AddNode("data", "Data");
    auto relu = graph.AddNode("relu", "Relu");
    auto output = graph.AddNode("output", "NetOutput");

    // 数据边
    auto ret = graph.AddEdge(data, 0, relu, 0);
    ASSERT_EQ(ret, minidag::graphStatus::SUCCESS);

    // 控制边
    ret = graph.AddEdge(relu, -1, output, -1);
    ASSERT_EQ(ret, minidag::graphStatus::SUCCESS);

    ASSERT_EQ(graph.GetEdgeCount(), 2);
}

TEST(DagStreamAllocatorTest, ByTopological) {
    minidag::DAGGraph graph("test");
    auto data = graph.AddNode("data", "Data");
    auto relu1 = graph.AddNode("relu1", "Relu");
    auto relu2 = graph.AddNode("relu2", "Relu");
    auto output = graph.AddNode("output", "NetOutput");

    graph.AddEdge(data, 0, relu1, 0);
    graph.AddEdge(relu1, 0, relu2, 0);
    graph.AddEdge(relu2, 0, output, 0);

    minidag::DagStreamAllocator::ByTopological(graph, 2);

    ASSERT_EQ(data->GetStreamId(), 0);
    ASSERT_EQ(output->GetStreamId(), 0);
    ASSERT_EQ(relu1->GetStreamId(), 1);
    ASSERT_EQ(relu2->GetStreamId(), 2);
}
```

### 6.2 Adapter层ST测试（依赖GE）

**位置**: `tests/ge/st/graph/build/stream/`

| 测试用例 | 测试内容 | 优先级 |
|---------|---------|--------|
| `DAGAdapterTest.FromGEGraphBasic` | 转换正确性验证 | P0 |
| `DAGAdapterTest.FromGEGraphWithControlEdge` | 控制边转换验证 | P0 |
| `DAGAdapterTest.RefreshStreamIdsToGE` | stream ID刷新验证 | P0 |
| `CustomPassIntegrationTest.BasicFlow` | CustomPass完整流程 | P1 |

### 6.3 测试覆盖矩阵

| 测试类型 | 是否依赖GE | MVP优先级 |
|---------|-----------|----------|
| 核心层UT | 否 | P0（必须完成） |
| Adapter层ST | 是 | P0（必须完成） |
| CustomPass集成测试 | 是 | P1（后续补充） |

---

## 7. CMake编译配置

### 7.1 添加源文件到COMPILER_SRC_LIST

在 `compiler/CMakeLists.txt` 的 `COMPILER_SRC_LIST` 中添加：

```cmake
# DAG 核心层（无 GE 依赖）
"graph/build/dag/dag_node.cc"
"graph/build/dag/dag_edge.cc"
"graph/build/dag/dag_graph.cc"
"graph/build/dag/dag_stream_allocator.cc"

# DAG Adapter 层（依赖 GE）
"graph/build/stream/dag_adapter.cc"
```

**编译目标**：所有文件编译到 `libge_compiler.so`。

### 7.2 测试编译配置

在 `tests/ge/ut/CMakeLists.txt` 中添加：

```cmake
add_subdirectory(graph/build/dag)
```

在 `tests/ge/st/CMakeLists.txt` 中添加：

```cmake
add_subdirectory(graph/build/stream)
```

---

## 8. 设计决策记录

| 决策点 | 最终选择 | 理由 |
|-------|---------|------|
| **DAG目录位置** | `compiler/graph/build/dag/`（扁平结构） | 与GE现有目录风格一致，简化管理 |
| **Adapter目录位置** | `compiler/graph/build/stream/` | 与GE流分配代码共存，职责相关 |
| **编译目标** | 统一编译到 `libge_compiler.so` | 无需额外so，简化部署 |
| **命名空间** | `minidag`（保持独立） | 核心层保持无GE依赖 |
| **Adapter类名** | `DAGAdapter` | 简洁明确 |
| **核心层独立性** | 保持无GE头文件依赖 | 可独立编译、测试 |
| **边转换策略** | 同时转换数据边和控制边 | 流分配算法需考虑完整依赖关系 |
| **DAGEdge类型区分** | 不区分，统一处理 | 流分配算法无需区分边类型 |
| **控制边端口** | src_port = -1, dst_port = -1 | 区分数据边，简化识别 |
| **测试位置** | 统一放 `tests/ge/` 目录 | 与现有测试目录结构一致 |

---

## 9. 后续扩展路径

```
MVP（当前）                    Phase 2                    Phase 3
─────────────────              ─────────────              ─────────────
拓扑序轮询分配                  成本感知分配                理论最优解
自定义回调验证                  负载均衡策略                匈牙利算法
预留NodeCost接口               填充成本数据                 二分图匹配
```

---

## 10. 验收清单

| 验收项 | 标准 | 验证方式 |
|-------|------|---------|
| 核心层独立编译 | 无GE头文件依赖 | 编译检查 |
| 核心层UT通过 | 所有核心UT测试通过 | ctest |
| FromGEGraph转换正确 | 节点/边数量匹配，拓扑序正确 | ST测试 |
| RefreshStreamIdsToGE正确 | stream ID成功设置到GE节点 | ST测试 |
| CustomPass注册成功 | Pass可被GE框架调用并执行 | 集成测试 |
| 基本流分配验证 | 拓扑序分配产生不同stream ID | UT/ST测试 |

---

## 11. 参考资料

- 前版设计文档：`docs/superpowers/specs/2026-04-17-minidag-design.md`
- GE流分配代码：`compiler/graph/build/stream/`
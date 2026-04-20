# MiniDAG 设计规格说明

**日期**: 2026-04-17
**版本**: v1.0
**状态**: 已批准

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
└─────────────────────────────────────────────────────────┘
                          │ 调用
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    核心层 (无GE依赖)                     │
│  DAGGraph/DAGNode/DAGEdge        ← 纯数据结构           │
│  DagStreamAllocator::ByTopological  ← 内置策略              │
│  DagStreamAllocator::Apply          ← 自定义回调           │
└─────────────────────────────────────────────────────────┘
```

### 2.2 模块职责边界

| 层 | 职责 | 依赖 | 编译独立性 |
|---|------|------|-----------|
| **核心层** | 纯DAG数据结构 + 流分配算法 | 无GE依赖，仅标准库 | 可独立编译、测试 |
| **Adapter层** | GE转换 + CustomPass集成 | 依赖GE头文件和库 | 需链接GE |

### 2.3 文件组织

```
minidag/
├── CMakeLists.txt                    # 分层编译配置
│
├── core/                             # 核心层（无GE依赖）
│   ├── CMakeLists.txt
│   ├── include/minidag/
│   │   ├── types.h                   # graphStatus, INVALID_STREAM_ID
│   │   ├── dag_node.h                # DAGNode类
│   │   ├── dag_edge.h                # DAGEdge类
│   │   ├── dag_graph.h               # DAGGraph类
│   │   └── stream_allocator.h        # DagStreamAllocator类
│   ├── src/
│   │   ├── dag_node.cpp
│   │   ├── dag_edge.cpp
│   │   ├── dag_graph.cpp
│   │   └── stream_allocator.cpp
│   └── tests/
│       ├── CMakeLists.txt
│       ├── dag_graph_test.cpp        # 核心层UT
│       └── stream_allocator_test.cpp
│
└── adapter/                          # Adapter层（依赖GE）
    ├── CMakeLists.txt                # 需要链接GE库
    ├── include/minidag/
    │   └ dag_adapter.h               # DAGAdapter类
    ├── src/
    │   └ dag_adapter.cpp             # FromGEGraph, RefreshStreamIdsToGE
    └── tests/
        ├── CMakeLists.txt            # 需要GE测试框架
        ├── dag_adapter_test.cpp      # Adapter层ST
        └── custom_pass_test.cpp      # CustomPass集成测试
```

---

## 3. 核心层详细设计

### 3.1 类型定义 (types.h)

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
    size_t cube_block_num = 0;
    size_t vec_block_num = 0;
};

class DAGNode : public std::enable_shared_from_this<DAGNode> {
public:
    explicit DAGNode(const std::string& name, const std::string& type);

    // 基本信息
    std::string GetName() const;
    std::string GetType() const;

    // 流标识（核心功能）
    int64_t GetStreamId() const;
    void SetStreamId(int64_t stream_id);

    // 拓扑序（复用GE排序结果）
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
- `stream_id_` 初始化为 `INVALID_STREAM_ID (-1)`，与GE定义一致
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
- 仅存储数据边（控制边不参与流分配）
- `src_port`/`dst_port` 对应GE的Anchor索引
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

### 3.5 DagStreamAllocator (stream_allocator.h)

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
    // 假设 GetAllNodes() 已按拓扑序排列（FromGEGraph时设置）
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
namespace minidag {

class DAGAdapter {
public:
    // 从GE Graph转换到DAGGraph
    static std::shared_ptr<DAGGraph> FromGEGraph(const ge::ConstGraphPtr& ge_graph);

    // 将DAGGraph的stream ID刷新到GE Graph
    static ge::Status RefreshStreamIdsToGE(
        const DAGGraph& dag,
        const ge::ConstGraphPtr& ge_graph,  // 用于FindNodeByName查找GNode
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

    // 3. 转换边（仅数据边）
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

        // NodeCost预留接口，MVP不填充实际数据
        // 后续可扩展：从GE读取成本属性
        // int64_t compute_cycles;
        // if (gnode.GetAttr("compute_cycles", compute_cycles) == ge::GRAPH_SUCCESS) {
        //     NodeCost cost;
        //     cost.compute_cycles = static_cast<size_t>(compute_cycles);
        //     dag_node->SetCost(cost);
        // }
    }
}

void DAGAdapter::ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
    for (const auto& gnode : ge_graph->GetAllNodes()) {
        ge::AscendString src_name;
        (void)gnode.GetName(src_name);
        auto src_node = dag.FindNode(src_name.GetString());
        if (src_node == nullptr) {
            continue;
        }

        // 遍历每个输出端口的数据边
        for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
            auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
            for (const auto& [dst_gnode, dst_port] : dst_pairs) {
                ge::AscendString dst_name;
                (void)dst_gnode->GetName(dst_name);
                auto dst_node = dag.FindNode(dst_name.GetString());
                if (dst_node == nullptr) {
                    continue;
                }

                (void)dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
            }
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

    // 遍历所有DAG节点，查找对应的GE GNode并设置stream ID
    for (const auto& dag_node : dag.GetAllNodes()) {
        // 通过节点名称查找GE GNode（无缓存方案）
        ge::AscendString node_name(dag_node->GetName().c_str());
        auto gnode = ge_graph->FindNodeByName(node_name);

        if (gnode == nullptr) {
            // 节点未找到，可能被优化删除，跳过
            continue;
        }

        int64_t stream_id = dag_node->GetStreamId();
        if (stream_id == INVALID_STREAM_ID) {
            // 未分配stream，跳过
            continue;
        }

        // 设置到GE
        auto ret = context.SetStreamId(*gnode, stream_id);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;  // 设置失败，返回错误
        }
    }

    return ge::SUCCESS;
}
```

**关键设计点**：
- **不缓存GNode**：通过FindNodeByName查找，避免生命周期管理问题
- **复用GE拓扑序**：GetAllNodes()返回顺序即为拓扑序
- **类型转换**：Adapter层处理minidag::graphStatus ↔ ge::Status转换

### 4.4 CustomPass集成示例

```cpp
#include "minidag/dag_adapter.h"
#include "minidag/stream_allocator.h"
#include "register/register_custom_pass.h"

// 内置策略使用示例
REGISTER_CUSTOM_PASS("MiniDAGDagStreamAllocator")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // Step 1: 从GE Graph转换
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);

        // Step 2: 执行流分配（拓扑序分配4个流）
        minidag::DagStreamAllocator::ByTopological(*dag, 4);

        // Step 3: 刷新到GE Graph
        return minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);

// 自定义算法验证示例
REGISTER_CUSTOM_PASS("CustomDagStreamAllocator")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);

        // 使用自定义回调验证新算法
        minidag::DagStreamAllocator::Apply(*dag, [](minidag::DAGGraph& g) {
            int64_t stream1_count = 0;
            int64_t stream2_count = 0;

            for (auto& node : g.GetAllNodes()) {
                if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
                    node->SetStreamId(0);
                } else {
                    // 简单负载均衡示例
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

## 5. 测试策略

### 5.1 核心层UT测试（无GE依赖）

| 测试用例 | 测试内容 | 优先级 |
|---------|---------|--------|
| `DAGGraphTest.AddNodeBasic` | 节点添加、计数、默认值 | P0 |
| `DAGGraphTest.AddEdgeBasic` | 边添加、连接验证 | P0 |
| `DAGGraphTest.NodeConnection` | 输入输出节点访问 | P0 |
| `DagStreamAllocatorTest.ByTopological` | 拓扑序分配验证 | P0 |
| `DagStreamAllocatorTest.CustomCallback` | 自定义回调验证 | P0 |

**示例测试代码**：

```cpp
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

    // Data和NetOutput固定stream 0
    ASSERT_EQ(data->GetStreamId(), 0);
    ASSERT_EQ(output->GetStreamId(), 0);

    // Relu循环分配：1, 2
    ASSERT_EQ(relu1->GetStreamId(), 1);
    ASSERT_EQ(relu2->GetStreamId(), 2);
}
```

### 5.2 Adapter层ST测试（依赖GE）

| 测试用例 | 测试内容 | 优先级 |
|---------|---------|--------|
| `DAGAdapterTest.FromGEGraphBasic` | 转换正确性验证 | P0 |
| `DAGAdapterTest.RefreshStreamIdsToGE` | stream ID刷新验证 | P0 |
| `CustomPassIntegrationTest.BasicFlow` | CustomPass完整流程 | P1 |

### 5.3 测试覆盖矩阵

| 测试类型 | 是否依赖GE | MVP优先级 |
|---------|-----------|----------|
| 核心层UT | 否 | P0（必须完成） |
| Adapter层ST | 是 | P0（必须完成） |
| CustomPass集成测试 | 是 | P1（后续补充） |

---

## 6. 设计决策记录

| 决策点 | 最终选择 | 理由 |
|-------|---------|------|
| **架构方案** | 分层（核心层+Adapter层） | 核心层无GE依赖，保持独立性 |
| **功能范围** | MVP + 自定义回调 | 最小可行 + 预留扩展 |
| **成本建模** | 预留接口不填充 | 简化MVP，方便后续扩展 |
| **CustomPass模式** | Pass内完整流程 | 简单直接，一次注册三步完成 |
| **流分配策略** | 拓扑序轮询 + 自定义回调 | MVP验证 + 新算法支持 |
| **边存储方式** | 图持有边，节点weak_ptr引用 | 安全避免循环引用 |
| **拓扑排序** | 复用GE结果 | 最简单，无需自行实现 |
| **GNode缓存** | 不缓存，Refresh时查找 | 无生命周期问题，保持核心层独立 |
| **Refresh接口** | 传入ConstGraphPtr | 与Pass回调参数类型一致 |
| **类型定义** | 完全自定义 | 核心层完全独立 |

---

## 7. 后续扩展路径

```
MVP（当前）                    Phase 2                    Phase 3
─────────────────              ─────────────              ─────────────
拓扑序轮询分配                  成本感知分配                理论最优解
自定义回调验证                  负载均衡策略                匈牙利算法
预留NodeCost接口               填充成本数据                 二分图匹配
```

---

## 8. 验收清单

| 验收项 | 标准 | 验证方式 |
|-------|------|---------|
| 核心层独立编译 | 无GE头文件依赖 | 编译检查 |
| 核心层UT通过 | 所有核心UT测试通过 | ctest |
| FromGEGraph转换正确 | 节点/边数量匹配，拓扑序正确 | ST测试 |
| RefreshStreamIdsToGE正确 | stream ID成功设置到GE节点 | ST测试 |
| CustomPass注册成功 | Pass可被GE框架调用并执行 | 集成测试 |
| 基本流分配验证 | 拓扑序分配产生不同stream ID | UT/ST测试 |

---

## 9. 参考资料

- 设计文档：`docs/work/minidag_design.md`
- 背景分析：`docs/work/minidag_background_analysis.md`
- GE学习指南：`docs/work/ge_graph_learning_guide.md`
- 五日开发计划：`docs/work/minidag_five_day_plan.md`
- GE测试用例：`tests/ge/st/testcase/test_stream_allocator.cc`
# MiniDAGStreamPass对齐pr_2126功能设计文档

## 概述

将当前MiniDAGStreamPass对齐pr_2126分支的DevideOpToDifferentStreamPass功能，确保节点范围、流分配机制、环境变量控制、详细日志等完全一致。

## 背景

### 当前实现差异

| 特性 | MiniDAGStreamPass | pr_2126 DevideOpToDifferentStreamPass |
|------|-------------------|----------------------------------------|
| 节点范围 | GetAllNodes（所有节点包括子图） | GetDirectNode（仅主图direct节点） |
| 流ID分配 | 直接physical_stream（0-based） | base_stream_id + physical_stream_idx |
| 流上限控制 | config.max_stream_id参数 | 环境变量`stream` |
| 日志风格 | MINIDAG_LOG框架日志 | GELOGI详细节点信息日志 |
| base_stream_id机制 | 无（可能与之前PASS冲突） | context.next_stream获取基准ID |

### 已完成组件

- Hopcroft_Karp算法（最小路径覆盖）
- CvStreamMerger（逻辑流到物理流合并）
- DAGAdapter（GE图转换）
- DagStreamAllocator::ByPathCover（集成接口）

## 设计方案

### 文件修改清单

| 文件 | 修改内容 |
|------|----------|
| `graph/build/dag/dag_types.h` | StreamAllocConfig添加base_stream_id字段 |
| `graph/build/dag/dag_stream_allocator.cc` | ByPathCover支持base_stream_id + MINIDAG_STREAM_LIMIT + 详细日志 |
| `compiler/graph/build/stream/dag_adapter.cc` | ConvertNodes/ConvertEdges改为GetDirectNode |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | PASS层：base_stream_id获取、环境变量读取、context更新 |
| `tests/.../dag_stream_allocator_test.cc` | 测试更新：验证direct节点、base_stream_id、MINIDAG_STREAM_LIMIT |
| `tests/.../dag_adapter_test.cc` | 测试更新：验证GetDirectNode转换 |

### 数据流设计

```
CustomPass框架
    ↓ context.GetNextStreamId() → base_stream_id
    ↓ std::getenv("MINIDAG_STREAM_LIMIT") → effective_max_stream_id
DAGAdapter::FromGEGraph (GetDirectNode，仅direct节点)
    ↓ StreamAllocConfig{max_stream_id, base_stream_id}
DagStreamAllocator::Apply(PathCoverStreamAllocation)
    ↓ DagStreamAllocator::ByPathCover
Hopcroft_Karp (最小路径覆盖)
    ↓ logical_streams (routes)
CvStreamMerger (physical_stream_limit = max_stream_id+1)
    ↓ logical_to_physical
节点分配: stream_id = base_stream_id + physical_stream_idx
    ↓ config.required_streams = used_physical_stream_num
DAGAdapter::RefreshStreamIdsToGE (写入GE图)
    ↓ context.AllocateNextStreamId(base_stream_id到base_stream_id+required_streams)
PASS完成
```

## 核心实现细节

### 1. StreamAllocConfig扩展

**dag_types.h修改：**

```cpp
struct StreamAllocConfig {
  int64_t max_stream_id;      // 流数上限（已被环境变量覆盖）
  int64_t required_streams;   // 实际使用的流数
  int64_t base_stream_id;     // 基准流ID（新增）

  StreamAllocConfig(int64_t max = -1, int64_t base = 0)
    : max_stream_id(max), required_streams(0), base_stream_id(base) {}
};
```

### 2. DAGAdapter改为GetDirectNode

**dag_adapter.cc修改：**

```cpp
// ConvertNodes（第58行）
void DAGAdapter::ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  auto gnodes = ge_graph->GetDirectNode();  // 改为GetDirectNode（原来GetAllNodes）
  int64_t topo_id = 0;
  int64_t skip_count = 0;

  for (const auto& gnode : gnodes) {
    ge::AscendString name, type;
    (void)gnode.GetName(name);
    (void)gnode.GetType(type);

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      ++skip_count;
      continue;
    }

    dag_node->SetTopoId(topo_id++);
  }

  GELOGD("ConvertNodes done: topo_count=%ld, skip_count=%ld", topo_id, skip_count);
}

// ConvertEdges（第84行）
void DAGAdapter::ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  int64_t data_edge_count = 0;
  int64_t control_edge_count = 0;

  for (const auto& gnode : ge_graph->GetDirectNode()) {  // 改为GetDirectNode（原来GetAllNodes）
    // ... 边转换逻辑保持不变
  }
}
```

**影响：** DAGGraph只包含direct节点，不包含子图节点，与pr_2126完全对齐。

### 3. PASS层环境变量控制

**dag_stream_allocator_pass.cc修改：**

```cpp
// CustomAllocateStreamPassFn内部
// 1. 开关控制（保持不变）
std::string multi_stream_mode;
if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
    multi_stream_mode != "dag_multi_stream") {
    return ge::SUCCESS;
}

// 2. 环境变量读取（MINIDAG_STREAM_LIMIT）
const char* stream_limit_str = std::getenv("MINIDAG_STREAM_LIMIT");
int64_t max_stream_id_param = -1;
int64_t effective_max_stream_id = max_stream_id_param;

if (stream_limit_str != nullptr) {
    // MINIDAG_STREAM_LIMIT=8 表示8个物理流，对应max_stream_id=7（0-based）
    effective_max_stream_id = atoi(stream_limit_str) - 1;
    GELOGI("Environment variable MINIDAG_STREAM_LIMIT=%d detected, override max_stream_id to %ld",
           atoi(stream_limit_str), effective_max_stream_id);
}

// 3. 获取base_stream_id（对齐pr_2126）
const int64_t base_stream_id = context.GetNextStreamId();

// 4. 构建DAG（已改为GetDirectNode）
auto dag = minidag::DAGAdapter::FromGEGraph(graph);

// 5. 执行ByPathCover
minidag::StreamAllocConfig config{effective_max_stream_id, base_stream_id};
minidag::DagStreamAllocator::Apply(*dag, PathCoverStreamAllocation, config);

// 6. 分配物理流并更新context
for (int64_t i = 0; i < config.required_streams; ++i) {
    (void)context.AllocateNextStreamId();
}

// 7. 写回GE图（保持不变）
auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
```

**环境变量设置方式：**
```bash
# 限制8个物理流
MINIDAG_STREAM_LIMIT=8 ./your_ge_program

# 测试场景
MINIDAG_STREAM_LIMIT=3 bash tests/run_test.sh --ut=ge_common
```

### 4. ByPathCover支持base_stream_id和详细日志

**dag_stream_allocator.cc修改：**

```cpp
void DagStreamAllocator::ByPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("ByPathCover start: graph=%s, nodes=%zu, max_stream_id=%ld, base_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(),
                   config.max_stream_id, config.base_stream_id);

  // 1. 构建节点ID映射（1-based）
  auto all_nodes = graph.GetAllNodes();  // 已是direct节点
  int32_t node_num = static_cast<int32_t>(all_nodes.size());

  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  int32_t id = 1;
  for (auto& node : all_nodes) {
    id_to_node[id] = node;
    node_to_id[node] = id++;
  }

  // 2. Hopcroft_Karp算法（保持不变）
  Hopcroft_Karp hk(node_num);
  for (auto& src : all_nodes) {
    int32_t u = node_to_id[src];
    for (auto& dst : src->GetOutputNodes()) {
      int32_t v = node_to_id[dst];
      hk.add_edge(u, v + node_num, 1);
    }
  }

  hk.min_stream();
  auto routes = hk.get_route();

  // 3. 转换为0-based索引（保持不变）
  std::vector<std::vector<int32_t>> index_routes;
  for (auto& route : routes) {
    std::vector<int32_t> converted;
    for (auto& node_id : route) {
      converted.push_back(node_id - 1);
    }
    index_routes.push_back(converted);
  }

  // 4. CvStreamMerger（物理流上限来自config.max_stream_id）
  CvStreamMergeOptions options;
  options.physical_stream_limit = (config.max_stream_id >= 0)
                                   ? static_cast<int32_t>(config.max_stream_id + 1)
                                   : 8;  // 默认8
  CvStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  auto status = merger.Merge(graph, index_routes, logical_to_physical);

  if (status != graphStatus::SUCCESS) {
    MINIDAG_LOG_WARN("CvStreamMerger failed, fallback to ByTopological");
    ByTopological(graph, config);
    return;
  }

  // 5. 分配stream_id（base_stream_id + physical_stream_idx）+ 详细日志
  for (size_t logical_stream_idx = 0; logical_stream_idx < routes.size(); ++logical_stream_idx) {
    int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    int64_t new_stream_id = config.base_stream_id + physical_stream_idx;

    std::string node_ids_str = "";
    for (auto& node_id : routes[logical_stream_idx]) {
      auto node = id_to_node[node_id];
      node_ids_str += (std::to_string(node->GetTopoId()) + " ");
      if (!IsDataOrOutputNode(node)) {
        node->SetStreamId(new_stream_id);
      } else {
        node->SetStreamId(0);
      }
    }
    GELOGI("logical stream %zu merged to physical stream %d, set as %ld, nodes: %s",
           logical_stream_idx, physical_stream_idx, new_stream_id, node_ids_str.c_str());
  }

  // 6. 计算required_streams
  int32_t max_stream = 0;
  for (auto stream : logical_to_physical) {
    max_stream = std::max(max_stream, stream + 1);
  }
  config.required_streams = max_stream;

  GELOGI("cv logical stream num:%zu, merged physical stream num:%ld",
         routes.size(), config.required_streams);
}
```

**关键变更：**
- 分配stream_id时叠加base_stream_id：`new_stream_id = config.base_stream_id + physical_stream_idx`
- 详细日志：记录每条路由的节点topo_id
- 日志格式对齐pr_2126：`"logical stream %zu merged to physical stream %d, set as %ld, nodes: %s"`

## 测试验证

### 验证要点

1. **direct节点验证：** 确认DAGGraph只包含主图direct节点，不包含子图节点
2. **base_stream_id验证：** 测试多PASS场景，确保stream_id不冲突
3. **环境变量验证：** 测试MINIDAG_STREAM_LIMIT=3、8等不同值的效果
4. **详细日志验证：** 检查日志输出是否对齐pr_2126格式

### 测试用例更新

**dag_adapter_test.cc新增：**
```cpp
TEST_F(DAGAdapterTest, FromGEGraph_OnlyDirectNodes) {
  // 创建包含子图的GE图
  auto ge_graph = CreateGraphWithSubgraph();

  auto dag = DAGAdapter::FromGEGraph(ge_graph);

  // 验证DAGGraph只包含direct节点
  EXPECT_LT(dag->GetNodeCount(), ge_graph->GetAllNodes().size());
  EXPECT_EQ(dag->GetNodeCount(), ge_graph->GetDirectNodesSize());
}
```

**dag_stream_allocator_test.cc新增：**
```cpp
TEST_F(StreamAllocatorTest, ByPathCover_WithBaseStreamId) {
  // 创建简单链式图
  auto dag = CreateSimpleChainGraph();

  StreamAllocConfig config{-1, 5};  // base_stream_id=5
  DagStreamAllocator::ByPathCover(*dag, config);

  // 验证stream_id从5开始
  for (auto& node : dag->GetAllNodes()) {
    if (!IsDataOrOutputNode(node)) {
      EXPECT_GE(node->GetStreamId(), 5);
    }
  }
}

TEST_F(StreamAllocatorTest, ByPathCover_WithEnvStreamLimit) {
  // 设置环境变量（测试内使用setenv）
  setenv("MINIDAG_STREAM_LIMIT", "3", 1);

  auto dag = CreateParallelBranchesGraph();

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByPathCover(*dag, config);

  // 验证物理流不超过3个
  EXPECT_LE(config.required_streams, 3);

  unsetenv("MINIDAG_STREAM_LIMIT");
}
```

## 预期效果

### 对齐pr_2126后的特性

| 特性 | 对齐后MiniDAGStreamPass | pr_2126 DevideOpToDifferentStreamPass |
|------|-------------------------|----------------------------------------|
| 节点范围 | GetDirectNode（仅direct节点） | ✅ 一致 |
| 流ID分配 | base_stream_id + physical_stream_idx | ✅ 一致 |
| 流上限控制 | MINIDAG_STREAM_LIMIT环境变量 | ✅ 一致（名称更清晰） |
| 日志风格 | GELOGI详细节点信息日志 | ✅ 一致 |
| base_stream_id机制 | context.next_stream获取基准ID | ✅ 一致 |

### 优势

- **无流ID冲突：** 通过base_stream_id机制，确保与之前PASS分配的stream不冲突
- **运行时控制：** 环境变量MINIDAG_STREAM_LIMIT便于运行时调试和性能调优
- **调试友好：** 详细日志记录每条路由的节点信息，便于验证分配结果
- **框架一致性：** 保持minidag框架的现代化设计，同时对齐pr_2126功能

## 实现步骤

1. 修改dag_types.h添加base_stream_id字段
2. 修改dag_adapter.cc改为GetDirectNode
3. 修改dag_stream_allocator.cc支持base_stream_id和详细日志
4. 修改dag_stream_allocator_pass.cc环境变量控制和context更新
5. 更新测试用例验证对齐效果
6. 编译验证整体项目
7. 运行单元测试验证
8. 提交代码
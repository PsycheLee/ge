# 流自动划分算法移植到minidag设计文档

## 概述

将PR #2126（https://gitcode.com/cann/ge/pull/2126）的流自动划分算法移植到minidag框架。该算法包含两个核心组件：

1. **Hopcroft_Karp算法**：基于最大流的最小路径覆盖算法，将DAG图划分为多条逻辑流
2. **CvStreamMerger算法**：将逻辑流合并到物理流，支持Strategy3和Strategy4两种策略

**核心原则**：保持原算法的核心函数和数据结构不变，仅进行必要的minidag数据类型适配。

## 文件结构

新增文件位于 `compiler/graph/build/dag/` 目录：

```
compiler/graph/build/dag/
├── stream_devide.h        (新增 - Hopcroft_Karp算法)
├── cv_stream_merger.h     (新增 - CvStreamMerger类定义)
├── cv_stream_merger.cc    (新增 - CvStreamMerger实现)
├── dag_stream_allocator.h (修改 - 新增ByPathCover方法声明)
├── dag_stream_allocator.cc (修改 - 新增ByPathCover方法实现)
```

## 组件设计

### 1. Hopcroft_Karp算法（stream_devide.h）

直接移植PR中的实现，保持原有结构和命名：

```cpp
const int INF = 0x3f3f3f3f;
const int MAX_NODE = 1e6;

struct Edge {
  int from, to, cap, flow;
  Edge(int u, int v, int c, int f) : from(u), to(v), cap(c), flow(f) {}
};

class Hopcroft_Karp {
public:
  Hopcroft_Karp(int Nnodes);
  void add_edge(int from, int to, int cap);
  bool BFS();
  int DFS(int x, int a);
  int min_stream();
  vector<vector<int>> get_route();

private:
  int node_num, n, edge_num, s, t;
  vector<Edge> edges;
  vector<vector<int>> G;
  vector<bool> vis;
  vector<int> dis;
  vector<int> cur;
  vector<vector<int>> route;
};
```

**保持不变**：
- 类名 `Hopcroft_Karp`
- 数据结构 `Edge`
- 所有核心方法签名
- 内部实现逻辑

### 2. CvStreamMerger算法（cv_stream_merger.h/cc）

移植PR中的实现，适配minidag数据类型：

#### 2.1 保持不变的部分

```cpp
enum class CvStreamMergeStrategy {
  kStrategy3 = 3,
  kStrategy4 = 4
};

struct CvStreamMergeOptions {
  CvStreamMergeStrategy strategy = CvStreamMergeStrategy::kStrategy4;
  int32_t physical_stream_limit = 8;
  int32_t window_width = 6;
  int32_t candidate_limit = 6;
  int32_t low_conflict_limit = 3;
  int32_t light_stream_limit = 3;
  int32_t repair_moves = 0;
  double event_local_weight = 3.0;
  double window_balance_weight = 4.0;
  double total_load_weight = 1.0;
  double parallel_conflict_weight = 4.0;
  double new_flow_penalty_weight = 2.0;
  double main_stream_bonus_weight = 4.0;
  int32_t main_stream = 0;
};

struct CvUnitProfile {
  int32_t unit_id = -1;
  std::vector<int32_t> node_indices;
  int32_t size = 0;
  int32_t earliest_level = 0;
  int32_t latest_level = 0;
  int32_t peak_level_load = 0;
  std::vector<int32_t> level_hist;
  int32_t interaction = 0;
};

struct CvConcurrentScore {
  double total = 0.0;
  int32_t event_local = 0;
  int32_t parallel_conflict = 0;
  int32_t new_flow_penalty = 0;
  int32_t main_stream_bonus = 0;
};

struct CvLiteScore {
  double total = 0.0;
  int32_t event_local = 0;
  double window_balance = 0.0;
  int32_t total_load = 0;
  int32_t candidate_stream = 0;
};
```

#### 2.2 需要适配的部分

**接口适配**：

```cpp
// PR原接口
class CvStreamMerger {
public:
  Status Merge(const ComputeGraphPtr &graph,
               const std::vector<std::vector<NodePtr>> &logical_stream_routes,
               std::vector<int32_t> &logical_to_physical_stream) const;
};

// minidag适配接口
class CvStreamMerger {
public:
  graphStatus Merge(const DAGGraph& dag,
                    const std::vector<std::vector<int32_t>> &logical_stream_routes,
                    std::vector<int32_t> &logical_to_physical_stream) const;
};
```

**说明**：使用节点索引代替NodePtr，避免依赖GE的Node类型。

#### 2.3 CvStreamMergeSolver内部适配

- `graph_` 改为 `const DAGGraph& dag_`
- `BuildNodeOrder()` 使用 `dag.GetAllNodes()` 和 `GetTopoId()`
- `BuildEdges()` 使用节点的前驱/后继索引关系
- 其他评分和策略逻辑保持不变

### 3. DagStreamAllocator扩展

```cpp
class DagStreamAllocator {
 public:
  // 已有方法
  static void ByTopological(DAGGraph& graph, StreamAllocConfig& config);
  static void Apply(DAGGraph& graph, StreamAllocFunc func, StreamAllocConfig& config);

  // 新增方法
  static void ByPathCover(DAGGraph& graph, StreamAllocConfig& config);

 private:
  static bool IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node);
};
```

### 4. Apply回调使用示例

```cpp
void PathCoverStreamAllocation(minidag::DAGGraph& dag, minidag::StreamAllocConfig& cfg) {
    // 1. 构建节点ID映射
    std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
    std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
    int32_t id = 1;
    for (auto& node : dag.GetAllNodes()) {
        id_to_node[id] = node;
        node_to_id[node] = id++;
    }

    // 2. 构建Hopcroft_Karp算法
    int32_t node_num = static_cast<int32_t>(dag.GetNodeCount());
    Hopcroft_Karp hk(node_num);
    for (auto& src : dag.GetAllNodes()) {
        int32_t u = node_to_id[src];
        for (auto& dst : src->GetOutputNodes()) {
            int32_t v = node_to_id[dst];
            hk.add_edge(u, v + node_num, 1);
        }
    }

    // 3. 计算最小路径覆盖
    hk.min_stream();
    auto routes = hk.get_route();

    // 4. 转换为节点索引路由
    std::vector<std::vector<int32_t>> index_routes;
    for (auto& route : routes) {
        index_routes.push_back(route);
    }

    // 5. 合并到物理流
    CvStreamMergeOptions options;
    options.physical_stream_limit = (cfg.max_stream_id >= 0) ? cfg.max_stream_id : 8;
    CvStreamMerger merger(options);
    std::vector<int32_t> logical_to_physical;
    merger.Merge(dag, index_routes, logical_to_physical);

    // 6. 设置节点的stream_id
    for (size_t i = 0; i < routes.size(); ++i) {
        int32_t physical_stream = logical_to_physical[i];
        for (auto node_id : routes[i]) {
            id_to_node[node_id]->SetStreamId(physical_stream);
        }
    }

    // 7. 计算使用的stream数量
    int32_t max_stream = 0;
    for (auto stream : logical_to_physical) {
        max_stream = std::max(max_stream, stream + 1);
    }
    cfg.required_streams = max_stream;
}

// 使用方式
minidag::StreamAllocConfig config{-1, 0};
minidag::DagStreamAllocator::Apply(dag, PathCoverStreamAllocation, config);
```

## 实现细节

### 数据类型映射

| PR类型 | minidag类型 | 说明 |
|--------|-------------|------|
| `ComputeGraphPtr` | `const DAGGraph&` | 图结构 |
| `NodePtr` | `std::shared_ptr<DAGNode>` | 节点 |
| `Status` | `graphStatus` | 返回状态 |
| `GE_ASSERT_SUCCESS` | 返回 `graphStatus::SUCCESS` | 成功检查 |
| `GE_CHECK_NOTNULL` | nullptr检查 | 空指针检查 |

### Hopcroft_Karp算法原理

将DAG的最小路径覆盖问题转化为二分图最大匹配问题：
- 将每个节点v拆分为两个节点：v_left和v_right
- 对于DAG中的边(u, v)，在二分图中添加边(u_left, v_right)
- 求最大匹配后，未匹配的节点即为路径的起点

### CvStreamMerger策略说明

**Strategy3**：轻量级策略，适合简单的流分配场景
- 基于窗口负载均衡
- 考虑事件局部性

**Strategy4**：并发优化策略，适合复杂的并发场景
- 考虑并行冲突
- 支持主流优先
- 更精细的负载分配

## 修改清单

| 文件 | 操作 | 修改内容 |
|------|------|----------|
| `stream_devide.h` | 新增 | Hopcroft_Karp算法完整移植 |
| `cv_stream_merger.h` | 新增 | 类定义和选项结构移植 |
| `cv_stream_merger.cc` | 新增 | 实现移植，适配minidag类型 |
| `dag_stream_allocator.h` | 修改 | 新增ByPathCover声明 |
| `dag_stream_allocator.cc` | 修改 | 新增ByPathCover实现 |

## 测试验证

- 编译验证：确保新增代码编译通过
- 单元测试：验证Hopcroft_Karp算法输出正确性
- 集成测试：验证Apply回调方式正常工作
- 性能测试：对比不同策略的效果
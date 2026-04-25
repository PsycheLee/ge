# Apply 接口扩展设计：支持 StreamAllocConfig

**日期**: 2026-04-21
**版本**: v1.0
**状态**: 待审查

---

## 1. 背景

### 1.1 问题描述

当前 `DagStreamAllocator::Apply` 接口签名：

```cpp
using StreamAllocFunc = std::function<void(DAGGraph&)>;
static void Apply(DAGGraph& graph, StreamAllocFunc func);
```

回调函数无法获取或传递 stream 分配的关键信息：
- GE CustomPass 需要先通过 `context.AllocateNextStreamId()` 预分配 stream
- 策略函数需要知道可用的 stream 上限，或告知调用者实际需要的 stream 数量

### 1.2 核心约束

- MiniDAG 核心层必须和 GE 解耦，不能依赖 `StreamPassContext`
- Apply 接口需要同时支持 UT 测试和 GE CustomPass 集成
- 策略函数需要能按需计算所需 stream 数量

---

## 2. 设计方案

### 2.1 StreamAllocConfig 结构

定义配置结构，同时作为入参和出参：

```cpp
struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
};
```

**语义说明**：
- `max_stream_id = -1`：策略可自由分配，无上限约束
- `max_stream_id >= 0`：策略分配的 stream_id 不能超过此值，超出时策略自行决定处理方式（收敛/报错等）
- `required_streams`：策略执行后填入实际使用的 stream 数量

### 2.2 回调签名修改

```cpp
using StreamAllocFunc = std::function<void(DAGGraph&, StreamAllocConfig&)>;
```

### 2.3 Apply 接口修改

```cpp
class DagStreamAllocator {
 public:
  // 内置策略：拓扑序轮询分配
  static void ByTopological(DAGGraph& graph, StreamAllocConfig& config);

  // 自定义回调
  static void Apply(DAGGraph& graph, StreamAllocFunc func, StreamAllocConfig& config);

  // 禁止实例化
  DagStreamAllocator() = delete;
};
```

---

## 3. 策略行为定义

### 3.1 max_stream_id = -1（无上限）

策略自由分配 stream_id，按实际需求设置：
- 策略设置 stream_id（0, 1, 2, ...）
- 填入 `required_streams` 告知调用者实际使用数量
- 调用者根据 `required_streams` 调用 `AllocateNextStreamId()`
- 直接使用策略设置的值，无需 normalize

### 3.2 max_stream_id >= 0（有上限）

策略在限制范围内分配，超出时策略自行处理：
- 不同策略可有不同处理逻辑（收敛、报错、跳过等）
- 内置 `ByTopological` 策略采用收敛方式：`stream_id % (max_stream_id + 1)`

---

## 4. 内置策略适配

### 4.1 ByTopological 实现

```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, StreamAllocConfig& config) {
  auto all_nodes = graph.GetAllNodes();
  int64_t max_allowed = config.max_stream_id;
  int64_t stream_counter = 0;
  int64_t max_used = 0;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      node->SetStreamId(0);
    } else {
      int64_t stream_id;
      if (max_allowed < 0) {
        // 无上限：自由分配
        stream_id = stream_counter + 1;
      } else {
        // 有上限：收敛到允许范围
        stream_id = (stream_counter % (max_allowed + 1));
      }
      node->SetStreamId(stream_id);
      max_used = std::max(max_used, stream_id);
      stream_counter++;
    }
  }
  config.required_streams = max_used + 1;  // stream id 从 0 开始
}
```

### 4.2 Apply 实现

```cpp
void DagStreamAllocator::Apply(DAGGraph& graph,
                                StreamAllocFunc func,
                                StreamAllocConfig& config) {
  if (func != nullptr) {
    func(graph, config);
  }
}
```

---

## 5. 使用场景

### 5.1 GE CustomPass 集成

```cpp
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // Step 1: GE Graph -> MiniDAG
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            return ge::FAILED;
        }

        // Step 2: 定义负载均衡策略
        auto balanced_strategy = [](minidag::DAGGraph& g,
                                     minidag::StreamAllocConfig& cfg) {
            int64_t stream_counter = 0;
            int64_t max_used = 0;
            for (auto& node : g.GetAllNodes()) {
                if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
                    node->SetStreamId(0);
                } else {
                    int64_t stream_id = (cfg.max_stream_id < 0)
                        ? (stream_counter + 1)
                        : (stream_counter % (cfg.max_stream_id + 1));
                    node->SetStreamId(stream_id);
                    max_used = std::max(max_used, stream_id);
                    stream_counter++;
                }
            }
            cfg.required_streams = max_used + 1;
        };

        // Step 3: Apply 执行策略（无上限分析）
        minidag::StreamAllocConfig config{-1, 0};
        minidag::DagStreamAllocator::Apply(*dag, balanced_strategy, config);

        // Step 4: 按需分配 stream
        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        // Step 5: 刷新到 GE
        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

### 5.2 UT 测试场景

```cpp
TEST_F(DagStreamAllocatorTest, ByTopologicalWithLimit) {
    auto dag = BuildTestGraph();

    // 有上限场景
    minidag::StreamAllocConfig config{2, 0};  // max_stream_id = 2
    minidag::DagStreamAllocator::ByTopological(*dag, config);

    EXPECT_EQ(config.required_streams, 3);  // 0, 1, 2
}

TEST_F(DagStreamAllocatorTest, ApplyCustomStrategy) {
    auto dag = BuildTestGraph();

    // 自定义策略测试
    auto custom_strategy = [](minidag::DAGGraph& g,
                               minidag::StreamAllocConfig& cfg) {
        // 所有计算节点分配到 stream 10
        for (auto& node : g.GetAllNodes()) {
            if (node->GetType() != "Data" && node->GetType() != "NetOutput") {
                node->SetStreamId(10);
            }
        }
        cfg.required_streams = 11;
    };

    minidag::StreamAllocConfig config{-1, 0};
    minidag::DagStreamAllocator::Apply(*dag, custom_strategy, config);

    EXPECT_EQ(config.required_streams, 11);
}
```

---

## 6. 文件修改清单

| 文件 | 修改内容 |
|------|---------|
| `dag_stream_allocator.h` | 新增 `StreamAllocConfig` 结构，修改回调签名和接口 |
| `dag_stream_allocator.cc` | 适配 `ByTopological` 和 `Apply` 实现 |
| `dag_stream_allocator_pass.cc` | 使用 Apply 接口替换直接调用 |

---

## 7. 验收标准

| 验收项 | 验证方式 |
|--------|---------|
| 结构定义正确 | 编译无错误 |
| ByTopological 适配成功 | UT 测试通过 |
| Apply 接口可用 | CustomPass UT 通过 |
| GE 集成正常 | CustomStreamPassUT 通过 |
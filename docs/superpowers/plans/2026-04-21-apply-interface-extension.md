# Apply 接口扩展实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 扩展 DagStreamAllocator::Apply 接口，支持 StreamAllocConfig 配置结构，使策略函数能获取 max_stream_id 上限并返回 required_streams。

**架构：** 新增 StreamAllocConfig 结构作为入参/出参载体，修改回调签名和 Apply/ByTopological 接口，更新 CustomPass 使用 Apply 接口。

**技术栈：** C++17, GE CustomPass, GoogleTest

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `compiler/graph/build/dag/dag_stream_allocator.h` | 定义 StreamAllocConfig 结构，修改回调签名和接口声明 |
| `compiler/graph/build/dag/dag_stream_allocator.cc` | 实现 ByTopological 和 Apply 的新签名版本 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | 使用 Apply 接口替换直接函数调用 |
| `tests/ge/ut/ge/graph/build/dag/dag_test.cc` | 更新现有测试适配新接口，新增 StreamAllocConfig 测试 |

---

### 任务 1：更新 dag_stream_allocator.h 头文件

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.h`

- [ ] **步骤 1：添加 StreamAllocConfig 结构定义**

在 `namespace minidag` 内，`StreamAllocFunc` 定义之前添加：

```cpp
// 流分配配置结构：入参指定上限，出参返回实际使用数量
struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
};
```

- [ ] **步骤 2：修改回调签名**

将原有的 `StreamAllocFunc` 定义修改为：

```cpp
// 流分配回调类型（用于自定义算法验证）
using StreamAllocFunc = std::function<void(DAGGraph&, StreamAllocConfig&)>;
```

- [ ] **步骤 3：修改 ByTopological 接口签名**

将原有的 `ByTopological` 声明修改为：

```cpp
// 内置策略：拓扑序轮询分配
// config.max_stream_id: -1 表示无上限，>=0 表示上限
// config.required_streams: 出参，返回实际使用的 stream 数量
static void ByTopological(DAGGraph& graph, StreamAllocConfig& config);
```

删除原有的 `static void ByTopological(DAGGraph& graph, int32_t max_streams);`

- [ ] **步骤 4：修改 Apply 接口签名**

将原有的 `Apply` 声明修改为：

```cpp
// 自定义回调：用于新算法验证
static void Apply(DAGGraph& graph, StreamAllocFunc func, StreamAllocConfig& config);
```

删除原有的 `static void Apply(DAGGraph& graph, StreamAllocFunc func);`

- [ ] **步骤 5：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.h
git commit -m "feat(minidag): add StreamAllocConfig and update Apply interface signatures"
```

---

### 任务 2：实现 dag_stream_allocator.cc 新接口

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.cc`

- [ ] **步骤 1：实现新的 ByTopological**

替换原有的 `ByTopological` 实现：

```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, StreamAllocConfig& config) {
  // GetAllNodes() 已按拓扑序排列（FromGEGraph时按GE拓扑序添加）
  auto all_nodes = graph.GetAllNodes();
  int64_t max_allowed = config.max_stream_id;
  int64_t stream_counter = 0;
  int64_t max_used = 0;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      // Data和NetOutput固定分配到stream 0
      node->SetStreamId(0);
    } else {
      int64_t stream_id;
      if (max_allowed < 0) {
        // 无上限：自由分配 1, 2, 3, ...
        stream_id = stream_counter + 1;
      } else {
        // 有上限：收敛到允许范围 0, 1, ..., max_allowed
        stream_id = (stream_counter % (max_allowed + 1));
      }
      node->SetStreamId(stream_id);
      max_used = std::max(max_used, stream_id);
      stream_counter++;
    }
  }
  config.required_streams = max_used + 1;  // stream id 从 0 开始计数
}
```

- [ ] **步骤 2：实现新的 Apply**

替换原有的 `Apply` 实现：

```cpp
void DagStreamAllocator::Apply(DAGGraph& graph,
                                StreamAllocFunc func,
                                StreamAllocConfig& config) {
  if (func != nullptr) {
    func(graph, config);
  }
}
```

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.cc
git commit -m "feat(minidag): implement ByTopological and Apply with StreamAllocConfig"
```

---

### 任务 3：更新 dag_test.cc 测试适配新接口

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_test.cc`

- [ ] **步骤 1：更新 ByTopological 测试**

修改 `DagStreamAllocatorTest.ByTopological` 测试：

```cpp
// Test 1: ByTopological - 拓扑序流分配验证（有上限）
TEST_F(DagStreamAllocatorTest, ByTopological) {
  // Data 固定 stream 0
  auto data_node = graph_->AddNode("Data", "Data");
  // 3个计算节点
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  auto pool_node = graph_->AddNode("Pool", "Pool");
  // NetOutput 固定 stream 0
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  // 创建拓扑序: Data -> Conv -> Relu -> Pool -> NetOutput
  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, pool_node, 0);
  graph_->AddEdge(pool_node, 0, output_node, 0);

  // 设置拓扑序
  data_node->SetTopoId(0);
  conv_node->SetTopoId(1);
  relu_node->SetTopoId(2);
  pool_node->SetTopoId(3);
  output_node->SetTopoId(4);

  // 使用新的 StreamAllocConfig 接口
  StreamAllocConfig config{2, 0};  // max_stream_id = 2
  DagStreamAllocator::ByTopological(*graph_, config);

  // Data 和 NetOutput 固定 stream 0
  EXPECT_EQ(data_node->GetStreamId(), 0);
  EXPECT_EQ(output_node->GetStreamId(), 0);

  // 计算节点循环分配 0, 1, 2（收敛到 0~2 范围）
  EXPECT_EQ(conv_node->GetStreamId(), 0);
  EXPECT_EQ(relu_node->GetStreamId(), 1);
  EXPECT_EQ(pool_node->GetStreamId(), 2);

  // 验证 required_streams
  EXPECT_EQ(config.required_streams, 3);
}
```

- [ ] **步骤 2：更新 ByTopologicalSingleStream 测试**

修改 `DagStreamAllocatorTest.ByTopologicalSingleStream` 测试：

```cpp
// Test 2: ByTopologicalSingleStream - 单个流分配验证（有上限）
TEST_F(DagStreamAllocatorTest, ByTopologicalSingleStream) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, output_node, 0);

  data_node->SetTopoId(0);
  conv_node->SetTopoId(1);
  output_node->SetTopoId(2);

  // max_stream_id = 0，所有计算节点分配 stream 0
  StreamAllocConfig config{0, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  EXPECT_EQ(data_node->GetStreamId(), 0);
  EXPECT_EQ(conv_node->GetStreamId(), 0);
  EXPECT_EQ(output_node->GetStreamId(), 0);
  EXPECT_EQ(config.required_streams, 1);
}
```

- [ ] **步骤 3：更新 CustomCallback 测试**

修改 `DagStreamAllocatorTest.CustomCallback` 测试：

```cpp
// Test 3: CustomCallback - 自定义回调验证（使用 Apply）
TEST_F(DagStreamAllocatorTest, CustomCallback) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  node1->SetTopoId(0);
  node2->SetTopoId(1);

  // 定义自定义回调函数，将所有节点分配到 stream 10
  auto custom_alloc = [](DAGGraph& g, StreamAllocConfig& cfg) {
    auto nodes = g.GetAllNodes();
    for (auto& node : nodes) {
      node->SetStreamId(10);
    }
    cfg.required_streams = 11;
  };

  StreamAllocConfig config{-1, 0};  // 无上限
  DagStreamAllocator::Apply(*graph_, custom_alloc, config);

  EXPECT_EQ(node1->GetStreamId(), 10);
  EXPECT_EQ(node2->GetStreamId(), 10);
  EXPECT_EQ(config.required_streams, 11);
}
```

- [ ] **步骤 4：新增 ByTopologicalNoLimit 测试**

在 `CustomCallback` 测试后添加新测试：

```cpp
// Test 4: ByTopologicalNoLimit - 无上限场景验证
TEST_F(DagStreamAllocatorTest, ByTopologicalNoLimit) {
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  auto pool_node = graph_->AddNode("Pool", "Pool");
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, pool_node, 0);
  graph_->AddEdge(pool_node, 0, output_node, 0);

  // 无上限场景：max_stream_id = -1
  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*graph_, config);

  // Data 和 NetOutput 固定 stream 0
  EXPECT_EQ(data_node->GetStreamId(), 0);
  EXPECT_EQ(output_node->GetStreamId(), 0);

  // 计算节点自由分配 1, 2, 3
  EXPECT_EQ(conv_node->GetStreamId(), 1);
  EXPECT_EQ(relu_node->GetStreamId(), 2);
  EXPECT_EQ(pool_node->GetStreamId(), 3);

  // 验证 required_streams = 4 (max stream id 3 + 1)
  EXPECT_EQ(config.required_streams, 4);
}
```

- [ ] **步骤 5：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_test.cc
git commit -m "test(minidag): update tests for StreamAllocConfig interface"
```

---

### 任务 4：更新 dag_stream_allocator_pass.cc 使用 Apply 接口

**文件：**
- 修改：`compiler/graph/build/stream/dag_stream_allocator_pass.cc`

- [ ] **步骤 1：删除原有的 BalancedStreamAllocation 函数**

删除匿名命名空间内的 `BalancedStreamAllocation` 函数定义（第17-31行）。

- [ ] **步骤 2：定义新的策略函数（使用 StreamAllocConfig）**

在匿名命名空间内添加新的策略函数：

```cpp
namespace {

// 负载均衡策略：轮询分配计算节点到 stream
void BalancedStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    int64_t stream_counter = 0;
    int64_t max_used = 0;

    for (auto& node : g.GetAllNodes()) {
        if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
            node->SetStreamId(0);
        } else {
            int64_t stream_id;
            if (cfg.max_stream_id < 0) {
                // 无上限：自由分配
                stream_id = stream_counter + 1;
            } else {
                // 有上限：收敛到允许范围
                stream_id = (stream_counter % (cfg.max_stream_id + 1));
            }
            node->SetStreamId(stream_id);
            max_used = std::max(max_used, stream_id);
            stream_counter++;
        }
    }
    cfg.required_streams = max_used + 1;
}

}  // namespace
```

- [ ] **步骤 3：修改 CustomPass lambda 使用 Apply 接口**

修改 `REGISTER_CUSTOM_PASS` 内的 lambda：

```cpp
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // MVP: 仅在特定图名下执行，避免影响其他测试用例
        ge::AscendString graph_name;
        graph->GetName(graph_name);
        std::string name(graph_name.GetString());

        // 仅处理包含 "minidag" 或 "MiniDAG" 的图名，或为空图名
        if (name.find("minidag") == std::string::npos &&
            name.find("MiniDAG") == std::string::npos &&
            !name.empty()) {
            return ge::SUCCESS;
        }

        // Step 1: GE Graph -> MiniDAG
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            return ge::FAILED;
        }

        // Step 2: Apply 执行策略（无上限分析）
        minidag::StreamAllocConfig config{-1, 0};
        minidag::DagStreamAllocator::Apply(*dag, BalancedStreamAllocation, config);

        // Step 3: 按需分配 stream
        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        // Step 4: 刷新到 GE
        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/stream/dag_stream_allocator_pass.cc
git commit -m "feat(minidag): use Apply interface with StreamAllocConfig in CustomPass"
```

---

### 任务 5：编译验证

**文件：**
- 无新增文件

- [ ] **步骤 1：编译 ge_compiler**

```bash
source /home/developer/Ascend/cann/set_env.sh && bash build.sh --ge_compiler -j8
```

预期：编译成功，无错误

- [ ] **步骤 2：编译 UT**

```bash
cd cmake-build-gcov && make ut_libge_multiparts_utest -j7
```

预期：编译成功，无错误

---

### 任务 6：运行测试验证

**文件：**
- 无新增文件

- [ ] **步骤 1：运行 DAGGraphTest**

```bash
unset LD_LIBRARY_PATH; unset ASCEND_OPP_PATH
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="DAGGraphTest.*"
```

预期：9 个测试全部通过

- [ ] **步骤 2：运行 DagStreamAllocatorTest**

```bash
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="DagStreamAllocatorTest.*"
```

预期：4 个测试全部通过（原有3个 + 新增1个 ByTopologicalNoLimit）

- [ ] **步骤 3：运行 CustomStreamPassUT**

```bash
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="CustomStreamPassUT.*"
```

预期：3 个测试全部通过

- [ ] **步骤 4：运行 StreamPass 注册测试**

```bash
./tests/graph_metadef/ut/register/ut_register --gtest_filter="*StreamPass*"
```

预期：7 个测试全部通过

---

### 任务 7：提交设计文档并推送

**文件：**
- 已创建：`docs/superpowers/specs/2026-04-21-apply-interface-with-stream-config-design.md`

- [ ] **步骤 1：确保设计文档已 commit**

```bash
git add docs/superpowers/specs/2026-04-21-apply-interface-with-stream-config-design.md
git commit -m "docs(minidag): add Apply interface extension design spec"
```

- [ ] **步骤 2：推送所有提交到远程**

```bash
git push origin dev_dag_develop
```

---

## 验收清单

| 验收项 | 验证方式 | 状态 |
|--------|---------|------|
| StreamAllocConfig 结构定义 | 编译无错误 | [ ] |
| ByTopological 新接口实现 | UT 测试通过 | [ ] |
| Apply 新接口实现 | UT 测试通过 | [ ] |
| dag_stream_allocator_pass.cc 使用 Apply | CustomStreamPassUT 通过 | [ ] |
| 所有原有测试通过 | gtest 运行验证 | [ ] |
| 新增 ByTopologicalNoLimit 测试通过 | gtest 运行验证 | [ ] |
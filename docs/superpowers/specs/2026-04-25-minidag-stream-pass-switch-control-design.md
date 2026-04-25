# MiniDAGStreamPass 开关控制设计文档

## 一、背景

MiniDAGStreamPass 目前通过图名过滤来决定是否执行：
```cpp
if (name.find("minidag") == std::string::npos &&
    name.find("MiniDAG") == std::string::npos &&
    !name.empty()) {
    return ge::SUCCESS;
}
```

用户希望通过 option 配置来控制 pass 是否执行，而非依赖图名。

---

## 二、修改方案

### 修改文件：`compiler/graph/build/stream/dag_stream_allocator_pass.cc`

#### 1. 新增头文件

```cpp
#include "graph/ge_context.h"
```

#### 2. 修改 CustomAllocateStreamPassFn 回调

**新增开关控制逻辑（在回调函数开头）：**

```cpp
// 开关控制
std::string multi_stream_mode;
if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
    multi_stream_mode != "dag_multi_stream") {
    GELOGI("MiniDAGStreamPass skipped: ge.autoMultistreamParallelMode=%s (require dag_multi_stream)",
           multi_stream_mode.empty() ? "not set" : multi_stream_mode.c_str());
    return ge::SUCCESS;  // 跳过，继续后续 pass
}
```

#### 3. 删除原有图名过滤逻辑

删除以下代码（约第 46-54 行）：
```cpp
ge::AscendString graph_name;
graph->GetName(graph_name);
std::string name(graph_name.GetString());

if (name.find("minidag") == std::string::npos &&
    name.find("MiniDAG") == std::string::npos &&
    !name.empty()) {
    return ge::SUCCESS;
}
```

#### 4. 完整修改后的回调函数

```cpp
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // 开关控制
        std::string multi_stream_mode;
        if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
            multi_stream_mode != "dag_multi_stream") {
            GELOGI("MiniDAGStreamPass skipped: ge.autoMultistreamParallelMode=%s (require dag_multi_stream)",
                   multi_stream_mode.empty() ? "not set" : multi_stream_mode.c_str());
            return ge::SUCCESS;
        }

        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            GELOGE("MiniDAGStreamPass failed: FromGEGraph returned nullptr");
            return ge::FAILED;
        }

        minidag::StreamAllocConfig config{-1, 0};
        minidag::DagStreamAllocator::Apply(*dag, BalancedStreamAllocation, config);

        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

---

## 三、测试方案

### 新增测试文件

**文件路径：** `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc`

### 测试用例

| 测试用例 | 描述 | 验证点 |
|---------|------|--------|
| `MiniDAGStreamPass_Enable_WithDagMultiStream` | 设置 option="dag_multi_stream" | pass 执行，节点 stream_id 被分配 |
| `MiniDAGStreamPass_Skip_WithOtherValue` | 设置 option="other_value" | pass 跳过，节点 stream_id 保持默认值 |
| `MiniDAGStreamPass_Skip_WithoutOption` | 不设置 option | pass 跳过，节点 stream_id 保持默认值 |
| `MiniDAGStreamPass_Enable_AllNodesGetStreamId` | option="dag_multi_stream" | 所有节点均获得有效 stream_id |

### 测试环境设置

```cpp
class MiniDAGStreamPassTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // 初始化 GELib
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);

    // 初始化算子原型（参考 dag_adapter_integration_test.cc）
    ge::GeRunningEnvFaker().Reset()
      .Install(ge::FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(ge::FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp("Add").InfoStoreAndBuilder("AIcoreEngine"));
  }

  static void TearDownTestSuite() {
    ge::GeRunningEnvFaker().Reset();
    ge::GELib::GetInstance()->Finalize();
  }
};
```

### Option 设置方式

测试中通过 `GetThreadLocalContext()` 设置 option：

```cpp
// 在 SetUp 或每个测试用例中设置
std::map<std::string, std::string> options;
options["ge.autoMultistreamParallelMode"] = "dag_multi_stream";  // 或其他值
GetThreadLocalContext().SetGraphOption(options);
```

**说明：** GE 提供 `GetThreadLocalContext()` 接口（定义在 `graph/ge_local_context.h`），支持：
- `SetGraphOption()` — 设置图级别 options
- `SetSessionOption()` — 设置 session 级别 options
- `SetGlobalOption()` — 设置全局 options

---

## 四、原有测试适配情况

| 文件 | 是否需要适配 | 原因 |
|-----|-------------|------|
| `dag_adapter_test.cc` | 不需要 | 直接测试 DAGAdapter 接口，不通过 pass 注册机制 |
| `dag_adapter_integration_test.cc` | 不需要 | 直接调用 DagStreamAllocator::ByTopological，不通过 pass 执行流程 |
| `custom_stream_pass_unittest.cc` | 不需要 | 测试其他自定义 pass（如 PureKnownShape_SimpleCase_Pass），不受影响 |
| `register_custom_stream_pass_unittest.cc` | 不需要 | 测试 CustomPassHelper 框架，框架代码未修改 |

---

## 五、控制逻辑总结

| Option 值 | MiniDAGStreamPass 行为 |
|-----------|----------------------|
| 未设置 | 跳过（返回 SUCCESS，继续后续 pass） |
| `"dag_multi_stream"` | 执行 stream 分配逻辑 |
| 其他值 | 跳过（返回 SUCCESS，继续后续 pass） |

---

## 六、影响范围

- **代码修改：** 仅修改 `dag_stream_allocator_pass.cc` 一个文件
- **新增测试：** 新增一个测试文件
- **框架层：** 不影响 CustomPassHelper、StreamPassContext 等框架代码
- **其他 Pass：** 不影响其他自定义 stream pass 的执行

---

## 七、验收标准

1. 设置 `ge.autoMultistreamParallelMode="dag_multi_stream"` 时，MiniDAGStreamPass 正常执行 stream 分配
2. 不设置或设置其他值时，MiniDAGStreamPass 跳过，不影响其他 pass 执行
3. 新增测试全部通过
4. 原有测试全部通过（无适配需求）
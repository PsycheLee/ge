# dag_stream_allocator_pass.cc 函数提取设计

## 背景

UT 覆盖率报告中 `dag_stream_allocator_pass.cc` 覆盖率为 0%（13行）。原因是：
- 核心逻辑封装在 `REGISTER_CUSTOM_PASS` 宏内的 lambda 函数中
- UT 测试框架无法直接调用 lambda 函数
- ST 测试虽然覆盖了功能，但 UT 覆盖率无法统计

## 目标

将 `dag_stream_allocator_pass.cc` 中的 lambda 逻辑提取为独立的静态函数，使其可被 UT 测试直接调用，从而提升 UT 覆盖率。

## 设计方案

### 文件变更

| 文件 | 操作 | 说明 |
|------|------|------|
| `compiler/graph/build/stream/dag_stream_allocator_pass.h` | 新增 | 声明提取的函数 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | 修改 | 提取 lambda 逻辑为静态函数 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_ut_test.cc` | 新增 | UT 测试文件 |

### 1. 新增头文件

**文件：** `compiler/graph/build/stream/dag_stream_allocator_pass.h`

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ...
 */

#ifndef GE_GRAPH_BUILD_STREAM_DAG_STREAM_ALLOCATOR_PASS_H_
#define GE_GRAPH_BUILD_STREAM_DAG_STREAM_ALLOCATOR_PASS_H_

#include <memory>
#include "external/register/register_custom_pass.h"

namespace ge {
class ConstGraphPtr;
}

namespace minidag {
/**
 * MiniDAG Stream Pass 核心逻辑
 * 将 GE Graph 转换为 DAG，执行流分配策略，并将结果写回 GE Graph
 *
 * @param graph GE 图对象
 * @param context Stream Pass 上下文
 * @return ge::SUCCESS 成功，ge::FAILED 失败
 */
ge::Status RunMiniDAGStreamPass(
    const ge::ConstGraphPtr &graph,
    ge::StreamPassContext &context);
}  // namespace minidag

#endif  // GE_GRAPH_BUILD_STREAM_DAG_STREAM_ALLOCATOR_PASS_H_
```

### 2. 修改实现文件

**文件：** `compiler/graph/build/stream/dag_stream_allocator_pass.cc`

将 lambda 逻辑提取为命名空间内的函数：

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ...
 */

#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "framework/common/debug/ge_log.h"

namespace minidag {
ge::Status RunMiniDAGStreamPass(
    const ge::ConstGraphPtr &graph,
    ge::StreamPassContext &context) {
  // 1. 从 GE Graph 构建 DAG
  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(graph, dag);
  if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned %d", ret);
    return ge::FAILED;
  }

  // 2. 执行拓扑序流分配策略（当前为空实现）
  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  // 3. 分配 stream ID（基于策略返回的需求）
  for (int64_t i = 0; i < config.required_streams; ++i) {
    (void)context.AllocateNextStreamId();
  }

  // 4. 将 DAG 的 stream_id 写回 GE Graph
  auto refresh_ret = DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
  return (refresh_ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
}
}  // namespace minidag

// Pass 注册：调用提取的函数
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr &graph,
                                    ge::StreamPassContext &context) -> ge::Status {
        return minidag::RunMiniDAGStreamPass(graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

### 3. 新增 UT 测试文件

**文件：** `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_ut_test.cc`

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ...
 */

#include <gtest/gtest.h>
#include <ge_running_env/ge_running_env_faker.h>
#include <ge_running_env/fake_op.h>
#include <common/share_graph.h>
#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph_utils_ex.h"

namespace {

class DagStreamAllocatorPassUTTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);

    GeRunningEnvFaker().Reset()
      .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::ADD).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"));
  }

  static void TearDownTestSuite() {
    GeRunningEnvFaker().Reset();
    ge::GELib::GetInstance()->Finalize();
  }
};

/**
 * 测试 RunMiniDAGStreamPass 正常执行
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_Success) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  ge::StreamPassContext context;
  auto ret = minidag::RunMiniDAGStreamPass(ge_graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 测试 RunMiniDAGStreamPass 空图处理
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_NullGraph) {
  ge::StreamPassContext context;
  auto ret = minidag::RunMiniDAGStreamPass(nullptr, context);
  EXPECT_EQ(ret, ge::FAILED);
}

/**
 * 测试 RunMiniDAGStreamPass 多次执行
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_MultipleExecution) {
  auto compute_graph1 = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph1, nullptr);
  auto ge_graph1 = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph1);

  auto compute_graph2 = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph2, nullptr);
  auto ge_graph2 = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph2);

  ge::StreamPassContext context1, context2;

  auto ret1 = minidag::RunMiniDAGStreamPass(ge_graph1, context1);
  auto ret2 = minidag::RunMiniDAGStreamPass(ge_graph2, context2);

  EXPECT_EQ(ret1, ge::SUCCESS);
  EXPECT_EQ(ret2, ge::SUCCESS);
}

}  // namespace
```

## 预期覆盖率变化

### 当前覆盖率
- `dag_stream_allocator_pass.cc`: 13行，0% 覆盖
- 全局总计: 357行，290行覆盖，81.2%

### 修改后估算
- `dag_stream_allocator_pass.cc`:
  - 原代码从 lambda 变为函数调用（约3行）
  - 新增头文件约25行（不计入覆盖率）
  - 新增函数实现约20行（可覆盖）
- 新增 UT 测试覆盖约20行

**覆盖率计算：**
- 原总行数: 357
- pass.cc 变化: 13行变为约3行（宏调用），新增函数约20行
- 有效总行数: 357 - 13 + 20 = 364行
- 新增覆盖: +20行
- 总覆盖: 290 + 20 = 310行
- **覆盖率: 310/364 = 85.5%**

结合之前的 GE_ASSERT 重构（减少24行未覆盖代码），最终覆盖率：
- 总行数: 364 - 24 = 340行
- 覆盖行: 310行
- **最终覆盖率: 310/340 = 91.2%** ✓ 达到90%目标

## 验证方案

1. 编译验证：确保代码编译通过
2. UT 测试验证：运行新增测试确认功能正确
3. 覆盖率验证：重新生成覆盖率报告确认覆盖率提升

## 依赖变更

- 新增头文件 `dag_stream_allocator_pass.h`
- UT 测试依赖 `ge_running_env` 测试框架
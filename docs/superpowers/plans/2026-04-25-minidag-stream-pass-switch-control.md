# MiniDAGStreamPass 开关控制实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 为 MiniDAGStreamPass 添加基于 option 的开关控制，通过 `ge.autoMultistreamParallelMode="dag_multi_stream"` 启用。

**架构：** 在 pass 回调函数开头添加 option 检查，删除原有图名过滤逻辑，新增单元测试验证开关行为。

**技术栈：** C++ / GTest / GE框架 / CANN

---

## 文件结构

| 文件 | 职责 | 操作 |
|-----|------|------|
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | MiniDAGStreamPass 实现 | 修改 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc` | 开关控制单元测试 | 创建 |
| `tests/ge/ut/ge/CMakeLists.txt` | 测试编译配置 | 修改 |

---

### 任务 1：修改 dag_stream_allocator_pass.cc 添加开关控制

**文件：**
- 修改：`compiler/graph/build/stream/dag_stream_allocator_pass.cc`

- [ ] **步骤 1：添加头文件引用**

在文件开头（约第 11-12 行之后）添加：

```cpp
#include "graph/ge_context.h"
```

完整头文件区域应为：
```cpp
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "register/register_custom_pass.h"
#include "graph/ge_context.h"  // 新增
```

- [ ] **步骤 2：修改回调函数添加 option 检查**

修改 CustomAllocateStreamPassFn 回调（约第 44-74 行），在函数开头添加开关控制：

**修改前（第 46-54 行需删除）：**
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

**修改后完整回调函数：**
```cpp
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // 开关控制：检查 option
        std::string multi_stream_mode;
        if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
            multi_stream_mode != "dag_multi_stream") {
            GELOGI("MiniDAGStreamPass skipped: ge.autoMultistreamParallelMode=%s (require dag_multi_stream)",
                   multi_stream_mode.empty() ? "not set" : multi_stream_mode.c_str());
            return ge::SUCCESS;  // 跳过，继续后续 pass
        }

        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            GE_LOGE("MiniDAGStreamPass failed: FromGEGraph returned nullptr");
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

- [ ] **步骤 3：Commit 代码修改**

```bash
git add compiler/graph/build/stream/dag_stream_allocator_pass.cc
git commit -m "feat(minidag): add option-based switch control to MiniDAGStreamPass

- Add ge.autoMultistreamParallelMode option check
- Enable pass when option value is 'dag_multi_stream'
- Remove previous graph name filtering logic"
```

---

### 任务 2：创建测试文件 dag_stream_allocator_pass_test.cc

**文件：**
- 创建：`tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc`

- [ ] **步骤 1：创建测试文件基础框架**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <ge_running_env/ge_running_env_faker.h>
#include <ge_running_env/fake_op.h>
#include <common/share_graph.h>
#include "api/gelib/gelib.h"
#include "graph/build/stream/stream_utils.h"
#include "graph/build/stream/logical_stream_allocator.h"
#include "graph/partition/engine_partitioner.h"
#include <graph_utils_ex.h>
#include <debug/ge_attr_define.h>
#include "graph/ge_local_context.h"

namespace ge {

class MiniDAGStreamPassTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(GELib::Initialize(options), SUCCESS);
    GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    GeRunningEnvFaker().Reset()
      .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(FakeOp(DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ADD).InfoStoreAndBuilder("AIcoreEngine"));

    // Engine config
    EngineConfPtr conf1 = std::make_shared<EngineConf>();
    conf1->id = "AIcoreEngine";
    conf1->scheduler_id = "scheduler";

    EngineConfPtr conf2 = std::make_shared<EngineConf>();
    conf2->id = "DNN_VM_GE_LOCAL";
    conf2->scheduler_id = "scheduler";
    conf2->skip_assign_stream = true;
    conf2->attach = true;

    SchedulerConf scheduler_conf;
    scheduler_conf.cal_engines[conf1->id] = conf1;
    scheduler_conf.cal_engines[conf2->id] = conf2;

    auto instance_ptr = GELib::GetInstance();
    instance_ptr->DNNEngineManagerObj().schedulers_["scheduler"] = scheduler_conf;
  }

  static void TearDownTestSuite() {
    GeRunningEnvFaker().Reset();
    GELib::GetInstance()->Finalize();
  }

  void SetUp() override {
    // 每个测试前清空 options
    GetThreadLocalContext().SetGraphOption({});
  }

  void TearDown() override {
    GetThreadLocalContext().SetGraphOption({});
  }
};

// Test 1: 设置 dag_multi_stream，pass 执行
TEST_F(MiniDAGStreamPassTest, Enable_WithDagMultiStream) {
  // 设置 option
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "dag_multi_stream";
  GetThreadLocalContext().SetGraphOption(options);

  // 构建测试图
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 执行 stream 分配
  std::map<std::string, int32_t> max_parallel_num;
  LogicalStreamAllocator allocator(max_parallel_num);
  int64_t total_stream_num = 0;
  int64_t main_stream_num = 0;

  EnginePartitioner partitioner;
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(partitioner.Partition(compute_graph, EnginePartitioner::Mode::kSecondPartitioning), SUCCESS);

  const auto &graph_2_subgraphlist = partitioner.GetSubGraphMap();
  EXPECT_EQ(allocator.Assign(compute_graph, graph_2_subgraphlist, total_stream_num, main_stream_num), SUCCESS);

  // 验证：节点 stream_id 应被分配（非默认值）
  // 由于 MiniDAGStreamPass 执行，至少有部分节点 stream_id != 0
  bool has_non_zero_stream = false;
  for (const auto &node : compute_graph->GetAllNodes()) {
    if (node->GetOpDesc() && node->GetOpDesc()->GetStreamId() > 0) {
      has_non_zero_stream = true;
      break;
    }
  }
  EXPECT_TRUE(has_non_zero_stream || total_stream_num > 1);
}

// Test 2: 设置其他值，pass 跳过
TEST_F(MiniDAGStreamPassTest, Skip_WithOtherValue) {
  std::map<std::string, std::string> options;
  options["ge.autoMultistreamParallelMode"] = "other_value";
  GetThreadLocalContext().SetGraphOption(options);

  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  std::map<std::string, int32_t> max_parallel_num;
  LogicalStreamAllocator allocator(max_parallel_num);
  int64_t total_stream_num = 0;
  int64_t main_stream_num = 0;

  EnginePartitioner partitioner;
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(partitioner.Partition(compute_graph, EnginePartitioner::Mode::kSecondPartitioning), SUCCESS);

  const auto &graph_2_subgraphlist = partitioner.GetSubGraphMap();
  EXPECT_EQ(allocator.Assign(compute_graph, graph_2_subgraphlist, total_stream_num, main_stream_num), SUCCESS);

  // 验证：MiniDAGStreamPass 跳过，使用默认 stream 分配
  // 默认分配会将所有节点放在 stream 0 或 stream 1
  EXPECT_LE(total_stream_num, 2);
}

// Test 3: 不设置 option，pass 跳过
TEST_F(MiniDAGStreamPassTest, Skip_WithoutOption) {
  // 不设置 option（SetUp 中已清空）

  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  std::map<std::string, int32_t> max_parallel_num;
  LogicalStreamAllocator allocator(max_parallel_num);
  int64_t total_stream_num = 0;
  int64_t main_stream_num = 0;

  EnginePartitioner partitioner;
  AttrUtils::SetStr(compute_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  EXPECT_EQ(partitioner.Partition(compute_graph, EnginePartitioner::Mode::kSecondPartitioning), SUCCESS);

  const auto &graph_2_subgraphlist = partitioner.GetSubGraphMap();
  EXPECT_EQ(allocator.Assign(compute_graph, graph_2_subgraphlist, total_stream_num, main_stream_num), SUCCESS);

  // 验证：MiniDAGStreamPass 跳过
  EXPECT_LE(total_stream_num, 2);
}

}  // namespace ge
```

- [ ] **步骤 2：修改 CMakeLists.txt 添加测试文件**

在 `tests/ge/ut/ge/CMakeLists.txt` 的 `MULTI_PARTS_TEST_FILES` 中添加（约第 481 行之后）：

找到现有 dag 测试文件列表：
```cmake
    "graph/build/dag/dag_test.cc"
    "graph/build/dag/dag_log_test.cc"
    "graph/build/dag/dag_adapter_test.cc"
    "graph/build/dag/dag_adapter_integration_test.cc"
```

添加新测试文件：
```cmake
    "graph/build/dag/dag_stream_allocator_pass_test.cc"
```

完整修改后的列表：
```cmake
    "graph/build/dag/dag_test.cc"
    "graph/build/dag/dag_log_test.cc"
    "graph/build/dag/dag_adapter_test.cc"
    "graph/build/dag/dag_adapter_integration_test.cc"
    "graph/build/dag/dag_stream_allocator_pass_test.cc"
```

- [ ] **步骤 3：Commit 测试文件**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc
git add tests/ge/ut/ge/CMakeLists.txt
git commit -m "test(minidag): add MiniDAGStreamPass switch control unit tests

- Test enable scenario with dag_multi_stream option
- Test skip scenarios with other value or no option
- Verify pass execution/skip behavior"
```

---

### 任务 3：编译并运行测试验证

**文件：**
- 无文件修改，仅执行命令

- [ ] **步骤 1：执行 CMake 生成构建系统**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
BASEPATH=$PWD
ASCEND_INSTALL_PATH=${HOME}/Ascend/ascend-toolkit/latest/
ASCEND_3RD_LIB_PATH="$BASEPATH/output/third_party"

source ${ASCEND_INSTALL_PATH}/bin/setenv.bash

cmake -DCMAKE_BUILD_TYPE=GCOV \
      -DENABLE_OPEN_SRC=True \
      -DENABLE_GE_UT=ON \
      -DENABLE_GE_ST=ON \
      -DENABLE_TEST=True \
      -DENABLE_PKG=ON \
      -DASCEND_INSTALL_PATH=${ASCEND_INSTALL_PATH} \
      -DASCEND_3RD_LIB_PATH=${ASCEND_3RD_LIB_PATH} \
      -S ${BASEPATH} \
      -B ${BASEPATH}/cmake-build-gcov
```

- [ ] **步骤 2：编译测试目标**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/cmake-build-gcov
core_num=$(($(nproc) - 1))
make ut_libge_multiparts_utest -j $core_num
```

预期：编译成功，无错误

- [ ] **步骤 3：运行新增测试用例**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/cmake-build-gcov
unset LD_LIBRARY_PATH
unset ASCEND_OPP_PATH

./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="MiniDAGStreamPassTest.*"
```

预期：4 个测试用例全部 PASS

- [ ] **步骤 4：运行原有 dag 测试验证无影响**

```bash
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="DAGAdapter*"
```

预期：原有测试全部 PASS

- [ ] **步骤 5：Commit 最终验证**

```bash
git status
# 确认所有修改已 commit
```

---

## 验收标准

1. ✅ 设置 `ge.autoMultistreamParallelMode="dag_multi_stream"` 时，MiniDAGStreamPass 正常执行
2. ✅ 不设置或设置其他值时，MiniDAGStreamPass 跳过
3. ✅ 新增测试 `MiniDAGStreamPassTest.*` 全部通过
4. ✅ 原有测试 `DAGAdapter*` 全部通过
5. ✅ 所有修改已 commit
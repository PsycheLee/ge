# minidag 错误码映射实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 在 DAGAdapter 中新增 ToGEStatus 函数，实现 minidag 错误码到 GE 错误码的简单映射。

**架构：** 在 adapter 层添加转换函数，minidag 核心保持独立，通过 switch-case 实现一对一映射。

**技术栈：** C++17、gtest、GE 错误码体系

---

## 文件结构

| 文件 | 职责 | 操作 |
|------|------|------|
| `compiler/graph/build/stream/dag_adapter.h` | DAGAdapter 接口定义 | 修改：添加 ToGEStatus 声明 |
| `compiler/graph/build/stream/dag_adapter.cc` | DAGAdapter 实现 | 修改：添加 ToGEStatus 实现 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc` | ToGEStatus 单元测试 | 创建：新增测试文件 |
| `tests/ge/ut/ge/CMakeLists.txt` | 测试构建配置 | 修改：添加 dag_adapter_test.cc |

---

### 任务 1：编写失败的测试

**文件：**
- 创建：`tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc`

- [ ] **步骤 1：创建测试文件，编写 ToGEStatus 测试用例**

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

#include "graph/build/dag/dag_adapter.h"
#include "graph/build/dag/dag_types.h"
#include "framework/common/ge_inner_error_codes.h"

namespace minidag {

class DAGAdapterToGEStatusTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// Test 1: SUCCESS 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusSuccess) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::SUCCESS), ge::GRAPH_SUCCESS);
}

// Test 2: FAILED 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusFailed) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::FAILED), ge::GRAPH_FAILED);
}

// Test 3: INVALID_NODE 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_NODE), ge::GE_GRAPH_PARAM_NULLPTR);
}

// Test 4: INVALID_EDGE 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidEdge) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_EDGE), ge::GE_GRAPH_PARAM_NULLPTR);
}

// Test 5: DUPLICATE_NODE 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusDuplicateNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::DUPLICATE_NODE), ge::GE_GRAPH_GRAPH_ALREADY_EXIST);
}

// Test 6: NODE_NOT_FOUND 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusNodeNotFound) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::NODE_NOT_FOUND), ge::GE_GRAPH_GRAPH_NOT_EXIST);
}

// Test 7: 未知错误码返回 GRAPH_FAILED
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusUnknown) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(999)), ge::GRAPH_FAILED);
}

}  // namespace minidag
```

- [ ] **步骤 2：添加测试文件到 CMakeLists.txt**

修改 `tests/ge/ut/ge/CMakeLists.txt:479-480`，在 dag 测试文件列表后添加新测试文件：

```cmake
    "graph/build/dag/dag_test.cc"
    "graph/build/dag/dag_log_test.cc"
    "graph/build/dag/dag_adapter_test.cc"
```

- [ ] **步骤 3：运行测试验证失败**

运行：
```bash
source /usr/local/Ascend/ascend-toolkit/set_env.bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
mkdir -p build_ut && cd build_ut
cmake .. -DCMAKE_BUILD_TYPE=Debug
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapterToGEStatusTest*"
```

预期：FAIL，报错 "ToGEStatus is not a member of DAGAdapter"

---

### 任务 2：实现 ToGEStatus 函数

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.h`（添加函数声明）
- 修改：`compiler/graph/build/stream/dag_adapter.cc`（添加函数实现）

- [ ] **步骤 1：在 dag_adapter.h 添加 ToGEStatus 声明**

在 `DAGAdapter` 类的 public 区域添加声明（约第 22-32 行之间）：

```cpp
class DAGAdapter {
 public:
  // 将 minidag graphStatus 转换为 ge::graphStatus
  static ge::graphStatus ToGEStatus(graphStatus status);

  // 从GE Graph转换到DAGGraph
  // ...
```

- [ ] **步骤 2：在 dag_adapter.cc 添加 ToGEStatus 实现**

在文件开头（namespace minidag 内）添加实现：

```cpp
ge::graphStatus DAGAdapter::ToGEStatus(graphStatus status) {
  switch (status) {
    case graphStatus::SUCCESS:
      return ge::GRAPH_SUCCESS;
    case graphStatus::FAILED:
      return ge::GRAPH_FAILED;
    case graphStatus::INVALID_NODE:
    case graphStatus::INVALID_EDGE:
      return ge::GE_GRAPH_PARAM_NULLPTR;
    case graphStatus::DUPLICATE_NODE:
      return ge::GE_GRAPH_GRAPH_ALREADY_EXIST;
    case graphStatus::NODE_NOT_FOUND:
      return ge::GE_GRAPH_GRAPH_NOT_EXIST;
    default:
      return ge::GRAPH_FAILED;  // 未知错误码兜底
  }
}
```

- [ ] **步骤 3：运行测试验证通过**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapterToGEStatusTest*"
```

预期：PASS，7 个测试全部通过

---

### 任务 3：提交代码

- [ ] **步骤 1：检查修改文件**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
git status
git diff
```

预期：显示 4 个文件被修改/新增

- [ ] **步骤 2：提交代码**

```bash
git add compiler/graph/build/stream/dag_adapter.h
git add compiler/graph/build/stream/dag_adapter.cc
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc
git add tests/ge/ut/ge/CMakeLists.txt
git commit -m "$(cat <<'EOF'
feat(minidag): add ToGEStatus for error code mapping

Add simple one-to-one mapping from minidag graphStatus to GE graphStatus
in DAGAdapter. This allows minidag to remain independent while correctly
propagating error states to upper GE layers.

Mapping table:
- SUCCESS -> GRAPH_SUCCESS
- FAILED -> GRAPH_FAILED
- INVALID_NODE/INVALID_EDGE -> GE_GRAPH_PARAM_NULLPTR
- DUPLICATE_NODE -> GE_GRAPH_GRAPH_ALREADY_EXIST
- NODE_NOT_FOUND -> GE_GRAPH_GRAPH_NOT_EXIST
- Unknown -> GRAPH_FAILED (fallback)
EOF
)"
```

- [ ] **步骤 3：验证提交**

运行：
```bash
git log -1 --stat
```

预期：显示 commit 包含 4 个文件变更

---

## 验收标准

1. ToGEStatus 函数正确实现 6 种错误码映射
2. 未知错误码返回 GRAPH_FAILED
3. 7 个单元测试全部通过
4. 代码已 commit
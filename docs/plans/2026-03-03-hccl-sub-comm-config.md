# HCCL Sub-Comm Config Parameter Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 添加 `hccl_sub_comm_config` 参数到 ATC，用于配置 HCCL 子通信，参考 `cluster_config` 参数的实现模式。

**Architecture:** 新参数通过 gflags 定义，在 ATC 命令行解析，通过 options map 传递给 GE 内部组件，最终由 HCCL 引擎处理。

**Tech Stack:** C++, gflags, CMake, gtest

---

## Task 1: 添加常量定义到 ge_api_types.h

**Files:**
- Modify: `inc/graph_metadef/external/ge_common/ge_api_types.h`

**Step 1: 在 ge 命名空间添加常量定义**

在第 152-153 行附近（`CLUSTER_CONFIG` 和 `OPTION_HCCL_COMPILER_OFFLINE` 之后）添加：

```cpp
const std::string HCCL_SUB_COMM_CONFIG = "ge.hccl_sub_comm_config";
```

**Step 2: 在 ir_option 命名空间添加常量定义**

在第 667 行附近（`CLUSTER_CONFIG` 之后）添加：

```cpp
static const char_t *const HCCL_SUB_COMM_CONFIG = ge::HCCL_SUB_COMM_CONFIG.c_str();
```

**Step 3: 添加到 global_options set**

在第 772 行附近（`CLUSTER_CONFIG` 之后）添加：

```cpp
HCCL_SUB_COMM_CONFIG,
```

**Step 4: 验证编译**

Run: `./build.sh --ge_compiler`
Expected: 编译成功，无错误

**Step 5: 提交**

```bash
git add inc/graph_metadef/external/ge_common/ge_api_types.h
git commit -m "feat: add HCCL_SUB_COMM_CONFIG constant definition"
```

---

## Task 2: 添加参数声明到 main_impl.cc

**Files:**
- Modify: `api/atc/main_impl.cc`

**Step 1: 添加 DEFINE_string 参数声明**

在第 383-385 行附近（`cluster_config` 参数定义之后）添加：

```cpp
DEFINE_string(hccl_sub_comm_config, "",
"Optional;"
"HCCL sub-communication configuration file path.");
```

**Step 2: 添加帮助信息**

在 `SetUsageMessage` 中，找到 `cluster_config` 的帮助信息（约第 483-484 行），在其后添加：

```cpp
"  --hccl_sub_comm_config  Set the path of HCCL sub-communication configuration file.\n"
"                           Used to configure HCCL sub-communication parameters.\n"
```

**Step 3: 验证编译**

Run: `./build.sh --ge_compiler`
Expected: 编译成功，无错误

**Step 4: 提交**

```bash
git add api/atc/main_impl.cc
git commit -m "feat: add hccl_sub_comm_config parameter declaration and help info"
```

---

## Task 3: 添加参数传递逻辑

**Files:**
- Modify: `api/atc/main_impl.cc`

**Step 1: 在 GenerateOmModel() 中添加参数传递**

在第 1761 行附近（`CLUSTER_CONFIG` 传递之后）添加：

```cpp
if (!FLAGS_hccl_sub_comm_config.empty()) {
  options.insert(std::pair<std::string, std::string>(
      std::string(HCCL_SUB_COMM_CONFIG), FLAGS_hccl_sub_comm_config));
}
```

**Step 2: 验证编译**

Run: `./build.sh --ge_compiler`
Expected: 编译成功，无错误

**Step 3: 提交**

```bash
git add api/atc/main_impl.cc
git commit -m "feat: add hccl_sub_comm_config parameter passing to options"
```

---

## Task 4: 添加单元测试

**Files:**
- Create: `tests/ut/atc/test_hcl_sub_comm_config.cc`

**Step 1: 创建测试文件**

创建测试文件 `tests/ut/atc/test_hcl_sub_comm_config.cc`：

```cpp
#include "gtest/gtest.h"
#include "graph/utils/graph_utils_ex.h"
#include "framework/omg/omg.h"

namespace ge {
namespace test {

class HcclSubCommConfigTest : public testing::Test {};

TEST_F(HcclSubCommConfigTest, TestConstantDefined) {
  // 验证常量已定义
  EXPECT_EQ(HCCL_SUB_COMM_CONFIG, "ge.hccl_sub_comm_config");
}

TEST_F(HcclSubCommConfigTest, TestIrOptionConstantDefined) {
  // 验证 ir_option 命名空间中的常量已定义
  EXPECT_EQ(ir_option::HCCL_SUB_COMM_CONFIG, "ge.hccl_sub_comm_config");
}

TEST_F(HcclSubCommConfigTest, TestInGlobalOptions) {
  // 验证常量在 global_options 中
  EXPECT_TRUE(ir_option::global_options.find(HCCL_SUB_COMM_CONFIG) !=
              ir_option::global_options.end());
}

} // namespace test
} // namespace ge
```

**Step 2: 更新 CMakeLists.txt**

修改 `tests/ut/atc/CMakeLists.txt`，添加新测试文件到源文件列表。

**Step 3: 运行测试**

Run: `./tests/run_test.sh --ut=atc`
Expected: 测试通过

**Step 4: 提交**

```bash
git add tests/ut/atc/test_hccl_sub_comm_config.cc tests/ut/atc/CMakeLists.txt
git commit -m "test: add unit tests for hccl_sub_comm_config parameter"
```

---

## Task 5: 格式化代码

**Files:**
- Format: `inc/graph_metadef/external/ge_common/ge_api_types.h`
- Format: `api/atc/main_impl.cc`
- Format: `tests/ut/atc/test_hccl_sub_comm_config.cc`

**Step 1: 运行代码格式化**

Run: `./scripts/check_clang_format.sh -c`
Expected: 格式化检查通过，或自动格式化完成

**Step 2: 提交格式化更改（如果有）**

```bash
git add -A
git commit -m "style: format code with clang-format"
```

---

## Task 6: 集成测试

**Step 1: 构建完整组件**

Run: `./build.sh --ge_compiler`
Expected: 构建成功

**Step 2: 运行所有相关测试**

Run: `./tests/run_test.sh --ut=ge_common`
Expected: 所有测试通过

**Step 3: 功能测试（可选）**

手动测试 ATC 命令：
```bash
atc --model=xxx.pb --framework=3 --output=xxx --soc_version=Ascend310 \
     --hccl_sub_comm_config=/path/to/config.json
```

验证参数能正确传递，无错误。

---

## Task 7: 代码审查

**Step 1: 运行代码审查**

使用 `superpowers:code-review` 或 `code-review` 技能进行代码审查。

**Step 2: 根据审查结果修复问题**

如有必要，修复审查中发现的问题并重新提交。

---

## Task 8: 最终验证和清理

**Step 1: 确保所有测试通过**

Run: `./tests/run_test.sh --ut=ge_common --ut=atc`
Expected: 所有测试通过

**Step 2: 检查构建产物**

Run: `ls build_out/`
Expected: 软件包正确生成

**Step 3: 合并到主分支（如需要）**

```bash
git checkout master
git merge feature/hccl_sub_comm_config
```

---

## 完成标准

- [ ] 所有单元测试通过
- [ ] 代码格式符合规范
- [ ] 代码审查通过
- [ ] 功能测试验证
- [ ] 文档更新（由专职资料开发负责）

---

## 注意事项

1. **常量命名一致性**: 确保在 `ge` 命名空间和 `ir_option` 命名空间使用相同的常量名
2. **参数传递条件**: 使用 `!FLAGS_hccl_sub_comm_config.empty()` 条件判断，只在参数非空时传递
3. **测试覆盖**: 确保测试覆盖常量定义和参数传递的基本场景
4. **代码风格**: 遵循 Google C++ 风格，使用 clang-format 格式化
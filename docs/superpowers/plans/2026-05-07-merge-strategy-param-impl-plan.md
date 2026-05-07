# 策略选择参数实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 为 ByPathCover 流分配策略添加参数控制，允许用户通过 StreamAllocConfig 参数和环境变量选择 kStrategy3 或 kStrategy4 算法策略。

**架构：** 在 StreamAllocConfig 结构体中添加 merge_strategy 字段，使用现有枚举类型 CvStreamMergeStrategy。ByPathCover 方法从 config 读取策略替代硬编码。dag_stream_allocator_pass 读取环境变量 MINIDAG_MERGE_STRATEGY 并设置到 config。

**技术栈：** C++11, minidag DAGGraph, GE graph framework

---

## 文件结构

| 文件 | 职责 | 操作 |
|------|------|------|
| `compiler/graph/build/dag/dag_stream_allocator.h` | StreamAllocConfig 结构体定义，添加策略字段 | 修改 |
| `compiler/graph/build/dag/dag_stream_allocator.cc` | ByPathCover 实现，从 config 读取策略 | 修改 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | pass 层环境变量读取和策略设置 | 修改 |

---

## 任务 1：修改 StreamAllocConfig 结构体定义

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.h:20-24`

- [ ] **步骤 1：添加头文件引入**

在 `dag_stream_allocator.h` 头部添加引入（在第17行后）：

```cpp
#include "graph/build/dag/dag_stream_allocator.h"

#include <cstdint>
#include <memory>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/cv_stream_merger.h"  // 新增：引入枚举定义
```

- [ ] **步骤 2：添加 merge_strategy 字段**

修改 `StreamAllocConfig` 结构体（第20-24行），添加新字段：

```cpp
struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限（环境变量MINIDAG_STREAM_LIMIT可覆盖）
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
    int64_t base_stream_id = 0;      // 入参：基准流ID（新增，默认0保持向后兼容）
    CvStreamMergeStrategy merge_strategy = CvStreamMergeStrategy::kStrategy3;  // 新增：策略选择，默认Strategy3
};
```

- [ ] **步骤 3：验证编译**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_stream_allocator`
预期：编译成功，无错误

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.h
git commit -m "feat(minidag): add merge_strategy field to StreamAllocConfig"
```

---

## 任务 2：修改 ByPathCover 实现使用参数化策略

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.cc:110`

- [ ] **步骤 1：替换硬编码策略**

修改 `dag_stream_allocator.cc` 第110行，替换硬编码的 `kStrategy3`：

```cpp
// 修改前（第110行）：
options.strategy = CvStreamMergeStrategy::kStrategy3;

// 修改后：
options.strategy = config.merge_strategy;
```

- [ ] **步骤 2：验证编译**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_stream_allocator`
预期：编译成功，无错误

- [ ] **步骤 3：运行现有集成测试**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_adapter_integration_test && ./out/dag_adapter_integration_test`
预期：测试通过（默认 Strategy3，行为不变）

- [ ] **步骤 4：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.cc
git commit -m "feat(minidag): use config.merge_strategy in ByPathCover"
```

---

## 任务 3：添加环境变量读取逻辑

**文件：**
- 修改：`compiler/graph/build/stream/dag_stream_allocator_pass.cc:99-101`

- [ ] **步骤 1：添加环境变量读取代码**

在 `dag_stream_allocator_pass.cc` 第99-101行之间插入代码（构建 config 之后，调用 ByPathCover 之前）：

```cpp
// 第99-100行（构建 config）：
minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};

// 新增：读取环境变量并设置策略
const char* strategy_str = std::getenv("MINIDAG_MERGE_STRATEGY");
if (strategy_str != nullptr) {
    std::string strategy_val(strategy_str);
    if (strategy_val == "strategy4") {
        config.merge_strategy = minidag::CvStreamMergeStrategy::kStrategy4;
        GELOGI("Environment variable MINIDAG_MERGE_STRATEGY=strategy4 detected, using Strategy4");
    } else if (strategy_val == "strategy3") {
        config.merge_strategy = minidag::CvStreamMergeStrategy::kStrategy3;
        GELOGI("Environment variable MINIDAG_MERGE_STRATEGY=strategy3 detected, using Strategy3");
    } else {
        GELOGW("Invalid MINIDAG_MERGE_STRATEGY value: %s, fallback to default Strategy3", strategy_val.c_str());
    }
}

// 第101行（调用 ByPathCover）：
minidag::DagStreamAllocator::ByPathCover(*dag, config);
```

- [ ] **步骤 2：验证编译**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_stream_allocator_pass`
预期：编译成功，无错误

- [ ] **步骤 3：运行集成测试验证默认行为**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_adapter_integration_test && ./out/dag_adapter_integration_test`
预期：测试通过（不设置环境变量时默认 Strategy3）

- [ ] **步骤 4：手动测试 Strategy4**

运行：
```bash
export MINIDAG_MERGE_STRATEGY=strategy4
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_adapter_integration_test && ./out/dag_adapter_integration_test
unset MINIDAG_MERGE_STRATEGY
```
预期：测试通过，日志中出现 "using Strategy4"

- [ ] **步骤 5：手动测试无效值**

运行：
```bash
export MINIDAG_MERGE_STRATEGY=invalid_value
cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_adapter_integration_test && ./out/dag_adapter_integration_test 2>&1 | grep "Invalid MINIDAG_MERGE_STRATEGY"
unset MINIDAG_MERGE_STRATEGY
```
预期：日志中出现 "Invalid MINIDAG_MERGE_STRATEGY value: invalid_value, fallback to default Strategy3"

- [ ] **步骤 6：Commit**

```bash
git add compiler/graph/build/stream/dag_stream_allocator_pass.cc
git commit -m "feat(minidag): add MINIDAG_MERGE_STRATEGY env variable support"
```

---

## 任务 4：最终验证和清理

**文件：**
- 无新增文件

- [ ] **步骤 1：运行完整编译**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh`
预期：所有相关目标编译成功

- [ ] **步骤 2：运行所有相关测试**

运行：`cd /mnt/workspace/gitCode/lihuachao/ge_9079 && ./build.sh --target dag_adapter_integration_test && ./out/dag_adapter_integration_test`
预期：测试通过

- [ ] **步骤 3：验证 git 状态**

运行：`git status`
预期：所有修改已提交，无未提交的变更

- [ ] **步骤 4：查看提交历史**

运行：`git log --oneline -5`
预期：看到3个新的 commit：
- `feat(minidag): add merge_strategy field to StreamAllocConfig`
- `feat(minidag): use config.merge_strategy in ByPathCover`
- `feat(minidag): add MINIDAG_MERGE_STRATEGY env variable support`

---

## 规格覆盖度检查

| 规格需求 | 实现任务 |
|---------|---------|
| StreamAllocConfig 添加 merge_strategy 字段 | 任务 1 步骤 2 |
| 类型使用 CvStreamMergeStrategy 枚举 | 任务 1 步骤 1（引入头文件）+ 步骤 2（字段定义） |
| 默认值 Strategy3 | 任务 1 步骤 2（字段默认值） |
| ByPathCover 使用 config.merge_strategy | 任务 2 步骤 1 |
| 环境变量 MINIDAG_MERGE_STRATEGY | 任务 3 步骤 1 |
| 环境变量取值 strategy3/strategy4 | 任务 3 步骤 1（if-else 判断） |
| 环境变量优先级 | 任务 3 步骤 1（在 pass 层读取并设置） |
| 无效值处理和警告日志 | 任务 3 步骤 1（else 分支 GELOGW） |
| 向后兼容 | 任务 1 步骤 2（默认 Strategy3） |

---

## 技术说明

### 枚举类型引用

使用 `minidag::CvStreamMergeStrategy` 需要注意命名空间：
- 在 `dag_stream_allocator.h` 中：已在 minidag namespace 内，直接使用 `CvStreamMergeStrategy`
- 在 `dag_stream_allocator_pass.cc` 中：在 minidag namespace 外，需要使用 `minidag::CvStreamMergeStrategy`

### 环境变量风格

对齐现有的 `MINIDAG_STREAM_LIMIT` 处理方式（dag_stream_allocator_pass.cc:77-86）：
- 使用 `std::getenv` 读取
- 使用 `std::string` 包装进行字符串比较
- 使用 `GELOGI` 打印 INFO 日志
- 使用 `GELOGW` 打印 WARN 日志（无效值）

### 测试策略

本实现主要是参数传递和环境变量读取，不涉及算法逻辑变更。现有的集成测试（dag_adapter_integration_test）可以验证：
- 默认行为（Strategy3）保持不变
- 参数传递正确
- 编译无错误

手动测试验证环境变量功能：
- strategy4 生效
- strategy3 显式设置
- 无效值回退并打印警告
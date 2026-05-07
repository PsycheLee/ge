# 添加策略选择参数设计文档

## 概述

为 `ByPathCover` 流分配策略添加参数控制，允许用户选择使用 `kStrategy3` 或 `kStrategy4` 算法策略，支持通过环境变量灵活配置。

## 需求背景

当前 `DagStreamAllocator::ByPathCover` 方法硬编码使用 `kStrategy3` 算法策略（见 `dag_stream_allocator.cc:110`），无法根据不同场景选择更优的 `kStrategy4` 策略。需要提供参数控制机制，允许用户灵活选择策略。

## 策略说明

- **Strategy3**：轻量级策略，基于窗口负载均衡和事件局部性，适合简单的流分配场景
- **Strategy4**：并发优化策略，考虑并行冲突、主流优先、更精细的负载分配，适合复杂的并发场景

## 设计方案

### 1. 参数添加位置

在 `StreamAllocConfig` 结构体中添加 `merge_strategy` 字段：

```cpp
#include "graph/build/dag/cv_stream_merger.h"  // 引入枚举定义

struct StreamAllocConfig {
    int64_t max_stream_id = -1;      // 入参：-1 表示无上限，>=0 表示上限
    int64_t required_streams = 0;    // 出参：策略实际使用的 stream 数量
    int64_t base_stream_id = 0;      // 入参：基准流ID
    CvStreamMergeStrategy merge_strategy = CvStreamMergeStrategy::kStrategy3;  // 新增：策略选择
};
```

**设计决策：**
- 类型：使用现有枚举 `CvStreamMergeStrategy`，类型安全且语义清晰
- 默认值：`kStrategy3`（向后兼容，保持现有行为）

### 2. 环境变量控制

**环境变量名称：** `MINIDAG_MERGE_STRATEGY`

**取值：**
- `strategy3`：使用轻量级策略
- `strategy4`：使用并发优化策略

**优先级：** 环境变量优先，在 pass 层读取并设置到 config

**示例：**
```bash
export MINIDAG_MERGE_STRATEGY=strategy4
```

### 3. 实现逻辑

#### 3.1 dag_stream_allocator.h

引入枚举定义，添加字段：

```cpp
#include "graph/build/dag/cv_stream_merger.h"

struct StreamAllocConfig {
    int64_t max_stream_id = -1;
    int64_t required_streams = 0;
    int64_t base_stream_id = 0;
    CvStreamMergeStrategy merge_strategy = CvStreamMergeStrategy::kStrategy3;  // 新增
};
```

#### 3.2 dag_stream_allocator.cc

替换硬编码策略：

```cpp
// 替换硬编码的 Strategy3（行110）
options.strategy = config.merge_strategy;  // 从 config 读取策略
```

#### 3.3 dag_stream_allocator_pass.cc

新增环境变量读取逻辑（对齐 `MINIDAG_STREAM_LIMIT` 的风格）：

```cpp
// 在构建 config 之后，调用 ByPathCover 之前
const char* strategy_str = std::getenv("MINIDAG_MERGE_STRATEGY");
if (strategy_str != nullptr) {
    std::string strategy_val(strategy_str);
    if (strategy_val == "strategy4") {
        config.merge_strategy = CvStreamMergeStrategy::kStrategy4;
        GELOGI("Environment variable MINIDAG_MERGE_STRATEGY=strategy4 detected, using Strategy4");
    } else if (strategy_val == "strategy3") {
        config.merge_strategy = CvStreamMergeStrategy::kStrategy3;
        GELOGI("Environment variable MINIDAG_MERGE_STRATEGY=strategy3 detected, using Strategy3");
    } else {
        GELOGW("Invalid MINIDAG_MERGE_STRATEGY value: %s, fallback to default Strategy3", strategy_val.c_str());
    }
}
```

## 修改清单

| 文件 | 操作 | 修改内容 |
|------|------|----------|
| `dag_stream_allocator.h` | 修改 | 添加 `#include "cv_stream_merger.h"`，StreamAllocConfig 添加 merge_strategy 字段 |
| `dag_stream_allocator.cc` | 修改 | 行110：替换硬编码为 `config.merge_strategy` |
| `dag_stream_allocator_pass.cc` | 修改 | 新增环境变量读取逻辑 |

## 测试验证

### 功能测试

| 测试场景 | 预期行为 |
|---------|---------|
| 不设置环境变量 | 默认使用 Strategy3，保持现有行为 |
| `MINIDAG_MERGE_STRATEGY=strategy4` | 使用 Strategy4 算法 |
| `MINIDAG_MERGE_STRATEGY=strategy3` | 使用 Strategy3 算法 |
| 设置无效值（如 `strategy5`） | 回退到 Strategy3，打印警告日志 |

### 日志验证

- 环境变量生效时打印 INFO 日志
- 无效值时打印 WARN 日志

### 编译验证

确保所有修改文件编译通过。

## 兼容性分析

- **向后兼容**：默认使用 Strategy3，不改变现有行为
- **接口兼容**：仅添加字段，不修改方法签名，不影响现有调用者
- **环境变量兼容**：新增独立环境变量，不影响现有的 `MINIDAG_STREAM_LIMIT`

## 文档更新

需要在相关文档中说明新增环境变量的使用方法：
- 用户手册：说明 `MINIDAG_MERGE_STRATEGY` 的取值和效果
- API 文档：说明 `StreamAllocConfig.merge_strategy` 字段的作用
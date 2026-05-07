# ByPathCover集成到MiniDAGStreamPass设计文档

## 概述

将已实现的ByPathCover路径覆盖算法集成到MiniDAGStreamPass中，取代现有的BalancedStreamAllocation简单轮询策略。

## 背景

### 现有实现
- `dag_stream_allocator_pass.cc` 注册了 `MiniDAGStreamPass` 自定义PASS
- 使用 `BalancedStreamAllocation`（简单轮询分配）进行流分配
- 通过 `ge.autoMultistreamParallelMode=dag_multi_stream` 开关启用

### 已完成组件
- `Hopcroft_Karp` 算法（`stream_devide.h`）- 最小路径覆盖计算
- `CvStreamMerger`（`cv_stream_merger.h/cc`）- 逻辑流到物理流合并
- `DagStreamAllocator::ByPathCover`（`dag_stream_allocator.h/cc`）- 集成接口

## 设计方案

### 方案选择

采用**方案A2（通过Apply回调）**：
- 使用 `DagStreamAllocator::Apply(*dag, PathCoverStreamAllocation, config)` 包装
- 保持框架一致性，便于后续扩展
- 复用现有Apply逻辑

### 文件修改

| 文件 | 操作 | 修改内容 |
|------|------|----------|
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | 修改 | 移除BalancedStreamAllocation，改用Apply+ByPathCover |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc` | 修改 | 更新测试用例 |

### 数据流

```
GE Graph
    ↓ DAGAdapter::FromGEGraph
DAGGraph
    ↓ DagStreamAllocator::Apply(PathCoverStreamAllocation)
    ↓ DagStreamAllocator::ByPathCover
    ↓ Hopcroft_Karp（最小路径覆盖）
    ↓ CvStreamMerger（流合并）
Stream分配结果
    ↓ DAGAdapter::RefreshStreamIdsToGE
GE Graph（已分配stream）
```

## 代码修改详情

### dag_stream_allocator_pass.cc

**移除代码**（18-41行）：
```cpp
// 移除 BalancedStreamAllocation 函数定义
void BalancedStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    // ... 现有实现
}
```

**新增代码**：
```cpp
namespace {
// 路径覆盖策略：使用ByPathCover算法进行流分配
void PathCoverStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    minidag::DagStreamAllocator::ByPathCover(g, cfg);
}
}  // namespace
```

**修改调用**（第64行）：
```cpp
// 修改前：
minidag::DagStreamAllocator::Apply(*dag, BalancedStreamAllocation, config);

// 修改后：
minidag::DagStreamAllocator::Apply(*dag, PathCoverStreamAllocation, config);
```

### dag_stream_allocator_pass_test.cc

更新测试用例：
- 移除对 `BalancedStreamAllocation` 的直接测试
- 更新期望结果以匹配ByPathCover的流分配逻辑
- 验证路径覆盖算法在复杂DAG图上的效果

## 测试验证

### 验证方式

1. **单元测试**：运行 `dag_stream_allocator_pass_test.cc`
2. **集成测试**：通过 `ge.autoMultistreamParallelMode=dag_multi_stream` 开关验证实际运行
3. **对比测试**：比较ByPathCover与原Balanced策略的分配结果差异

### 测试要点

- 简单链式图：验证单路径覆盖正确
- 并行分支图：验证多路径识别和合并
- 空图：验证边界情况处理
- 流数限制：验证max_stream_id参数生效

## 预期效果

### 相比BalancedStreamAllocation的改进

| 特性 | Balanced | ByPathCover |
|------|----------|-------------|
| 分配策略 | 简单轮询 | 路径覆盖+合并优化 |
| 复杂DAG处理 | 无优化 | 考虑数据依赖关系 |
| 并行度 | 固定分配 | 智能优化并发执行 |
| 适用场景 | 简单模型 | 复杂模型、多分支 |

## 实现步骤

1. 修改 `dag_stream_allocator_pass.cc`：移除Balanced，添加PathCover包装
2. 更新 `dag_stream_allocator_pass_test.cc`：更新测试期望
3. 编译验证
4. 运行单元测试
5. 提交代码
# 简介

## 目的

本文档描述 minidag 错误码与 GE 错误码的映射设计，用于在 adapter 层实现错误码转换，确保 minidag 保持独立性同时能正确向上层 GE 传递错误状态。

## 范围

- 在 `dag_adapter` 中新增错误码转换函数 `ToGEStatus`
- 不修改 minidag 核心错误码定义
- 不涉及 GE 错误码体系的任何改动

# 总体概述

## 软件概述

### 项目介绍

minidag 是 GE 编译器内部的流分配子模块，用于 DAG 图结构管理和流分配策略。当前 minidag 使用独立的 `graphStatus` 错误码体系，与 GE 的 `ge::graphStatus` 不同。

### 产品环境介绍

minidag 作为 GE 的子模块，通过 `DAGAdapter` 与 GE 交互：
- `FromGEGraph`: 从 GE 图转换到 minidag 图
- `RefreshStreamIdsToGE`: 将流分配结果刷新回 GE 图

当前 `RefreshStreamIdsToGE` 直接返回 `ge::graphStatus`，但 minidag 内部错误无法正确传递。

## 软件功能

新增错误码映射函数，将 minidag 的 `graphStatus` 转换为 GE 的 `ge::graphStatus`。

## 设计约束

- 映射必须是一对一的简单映射，不携带额外上下文信息
- minidag 错误码保持独立定义，不依赖 GE 头文件

## 假设和依赖关系

- 依赖 GE 的 `ge_inner_error_codes.h` 中的错误码定义

# 错误码映射设计

## 映射关系表

| minidag 错误码 | 值 | GE 错误码 | 描述 |
|---------------|---|----------|------|
| `SUCCESS` | 0 | `GRAPH_SUCCESS` | 成功 |
| `FAILED` | 1 | `GRAPH_FAILED` | 通用失败 |
| `INVALID_NODE` | 2 | `GE_GRAPH_PARAM_NULLPTR` | 节点指针无效 |
| `INVALID_EDGE` | 3 | `GE_GRAPH_PARAM_NULLPTR` | 边参数无效 |
| `DUPLICATE_NODE` | 4 | `GE_GRAPH_GRAPH_ALREADY_EXIST` | 重复添加节点 |
| `NODE_NOT_FOUND` | 5 | `GE_GRAPH_GRAPH_NOT_EXIST` | 节点不存在 |

## 接口设计

### 新增接口

```cpp
// dag_adapter.h
namespace minidag {
class DAGAdapter {
 public:
  // 将 minidag graphStatus 转换为 ge::graphStatus
  static ge::graphStatus ToGEStatus(graphStatus status);

  // ... 其他已有接口
};
}
```

### 接口说明

| 检查项 | 说明 |
|-------|------|
| 接口原型 | `static ge::graphStatus ToGEStatus(graphStatus status)` |
| 功能 | 将 minidag 内部错误码转换为 GE 错误码 |
| 返回值 | 对应的 GE 错误码，未知错误码返回 `GRAPH_FAILED` |
| 接口兼容 | 新增接口，不影响已有调用 |

## 软件设计

### 关键代码实现

```cpp
// dag_adapter.cc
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

### 错误处理

- 未知错误码（不在映射表中的）统一返回 `GRAPH_FAILED`
- 不会抛出异常，仅返回状态码

## DT 设计

### 测试边界

- 测试入口：`DAGAdapter::ToGEStatus` 函数
- 测试出口：验证返回的 GE 错误码正确性

### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|---------|-----------|---------|---------|
| 功能 | 所有已定义错误码映射正确 | 构造各 minidag 错误码，验证返回对应 GE 错误码 | UT |
| 功能 | 未知错误码返回 GRAPH_FAILED | 使用未定义的错误码值 | UT |
| 边界 | SUCCESS 和 FAILED 基本状态 | 验证 0 和 1 的映射 | UT |

### 测试用例示例

```cpp
TEST(DAGAdapterTest, ToGEStatusSuccess) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::SUCCESS), ge::GRAPH_SUCCESS);
}

TEST(DAGAdapterTest, ToGEStatusInvalidNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_NODE), ge::GE_GRAPH_PARAM_NULLPTR);
}

TEST(DAGAdapterTest, ToGEStatusUnknown) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(999)), ge::GRAPH_FAILED);
}
```

## 验收标准

1. 所有 6 个已定义错误码映射正确
2. 未知错误码返回 `GRAPH_FAILED`
3. 单元测试覆盖率 100%
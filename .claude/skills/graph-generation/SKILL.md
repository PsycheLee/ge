---
name: graph-generation
description: 为 GE 算子生成 share_graph 组合函数。创建包含 ASCIR 算子的融合图函数，支持一元、二元、操作链和广播操作。用于构建测试或算子组合的计算图时使用。
argument-hint: <operations> <inputs> <dtype> <case_name> [--dims N] [--scalars VALUES]
allowed-tools: Read, Edit, Grep
model: sonnet
---

你正在为 GE 框架生成 share_graph 组合函数。这涉及创建两个函数：一个内层 ASC 图构建器和一个外层融合图包装器。

## 配置说明

- `config.json`：项目根目录（绝对路径或为空时自动检测）
- `shared_resources/path.json`：相对路径配置

## 输入参数

从用户输入中解析参数：
- `$0`（必需）：操作列表（逗号分隔，例如 "Add,Abs" 或 "Sqrt"）
- `$1`（必需）：输入数量（1 为一元，2 为二元）
- `$2`（必需）：数据类型（如 DT_FLOAT、DT_FLOAT16、DT_INT8）
- `$3`（必需）：用例名称（小写带下划线，例如 "add_abs_float"）
- `--dims`（可选）：维度数量（默认：3）
- `--scalars`（可选）：标量广播值（逗号分隔，例如 "1.0,2.0"）

## 工作流程

### 步骤 1：解析输入

1. 将操作字符串解析为数组
2. 确定操作类型：
   - **一元操作**：1 个输入，操作如 ["Sqrt"]、["Abs"]
   - **二元操作**：2 个输入，操作如 ["Add"]、["Mul"]
   - **操作链**：多个操作，例如 ["Add", "Abs"]
   - **标量广播**：1 个输入并提供标量值
   - **张量广播**：操作如 ["Broadcast:2", "Add"]，Broadcast:<axis> 指定广播维度
3. 生成函数名：
   - 外层：`{CaseName}FusedGraph`
   - 内层：`Create{CaseName}AscGraph`

### 步骤 2：加载配置

读取 `../shared_resources/path.json` 获取文件路径。

### 步骤 3：检查名称冲突

使用 `Grep` 在 `share_graph_impl` 中搜索函数名，如有冲突添加后缀 `_1`、`_2` 等。

### 步骤 4：生成内层函数

使用模板 `reference/templates/asc_graph_template.md` 生成 ASC 图构建器。

### 步骤 5：生成外层函数

使用模板 `reference/templates/fused_graph_template.md` 生成融合图包装器。

**重要**：根据函数名判断是否传递 dtype 参数
- 函数名包含数据类型（如 `AddAbsBf16`）：不传递 dtype
- 函数名不包含数据类型（如 `AddAbs`）：传递 dtype 参数

### 步骤 6：添加函数声明

使用 `Edit` 在 `share_graph_h` 中添加函数声明。

### 步骤 7：添加函数实现

使用 `Edit` 在 `share_graph_impl` 中添加两个函数实现。

**关键 - Namespace 处理**：
- 文件结构：`namespace ascir { ... }`（从第 317 行左右开始）
- 文件末尾应该有两个 `}`：一个闭合函数，一个闭合 namespace
- 插入新函数时必须保留 namespace 的闭合 `}`
- 使用 `Edit` 时，old_string 应包含最后一个函数的 `}`，new_string 应包含新函数 + `return compute_graph;\n}\n`（保留 namespace 闭合）

## 调用示例

```bash
# 一元操作（默认3维）
/graph-generation Sqrt 1 DT_FLOAT sqrt_float

# 一元操作（4维）
/graph-generation Sqrt 1 DT_FLOAT sqrt_float --dims 4

# 二元操作
/graph-generation Add 2 DT_FLOAT add_float

# 操作链
/graph-generation Add,Abs 2 DT_FLOAT add_abs_float --dims 3

# 标量广播
/graph-generation Add 1 DT_FLOAT add_scalar_float --scalars 1.0

# 张量广播（在维度2上广播）
/graph-generation Broadcast:2,Add 2 DT_FLOAT broadcast_add_dim2
```

## 模板

- `reference/templates/asc_graph_template.md`：内层 ASC 图构建器模板
- `reference/templates/fused_graph_template.md`：外层融合图包装器模板

## 输出

- **头文件**：函数声明
- **实现文件**：内层函数（~30-40 行）+ 外层函数（~20-30 行）

## 错误处理

如果任何步骤失败，停止工作流程并报告错误，不进行部分修改。

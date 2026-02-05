---
name: ascir-dtype-register
description: 为 GE 框架中的 ASCIR 算子注册新的数据类型支持。在为现有 ASCIR 算子添加数据类型支持（DT_FLOAT16、DT_INT8 等）时使用，包括数据类型注册、类型转换逻辑和可选的端到端测试生成。
argument-hint: <ascir_name> <ascir_dtype> <requires_cast> [cast_to_dtype]
disable-model-invocation: true
allowed-tools: Read, Edit, Grep, AskUserQuestion, Skill(end2end-st-generation *)
model: sonnet
---

你正在为 ASCIR 算子注册新的数据类型。这是一个多步骤工作流程，需要在关键阶段获得用户确认。

## 配置说明

- `config.json`：项目根目录（绝对路径或为空时自动检测）
- `shared_resources/path.json`：相对路径配置
- `reference/path.json`：skill 专用相对路径配置

## 输入参数

从用户输入中处理这些参数：
- `$0`（必需）：ASCIR 名称（例如 "Abs"、"Add"）
- `$1`（必需）：目标数据类型（参见[支持的数据类型](docs/dtypes.md)）
- `$2`（必需）：是否需要类型转换（true/false）
- `$3`（可选）：转换的目标数据类型（如果 `$2` 为 true 则必需）

## 工作流程

### 步骤 1：验证输入

如果缺少参数，提示用户输入每个必需的值：
```
- ASCIR 名称（首字母大写，如 "Abs"、"Add"）
- 目标数据类型（支持的数据类型，见文档）
- 是否需要类型转换（true/false）
- 转换目标数据类型（如果需要类型转换=true）
```

### 步骤 2：加载配置

读取 `reference/path.json` 根据版本（默认："v2"）获取文件路径：
- `ascir_registry_file`：ASCIR 算子注册表
- `codegen_feature_registry_file`：代码生成特性注册表

### 步骤 3：验证 ASCIR 是否存在

使用 `Grep` 在 `ascir_registry_file` 中搜索 `$0`：
- 如果未找到：停止并通知用户该 ASCIR 算子不存在
- 如果找到：继续下一步

### 步骤 4：检查数据类型是否已注册

使用 `Grep` 在该 ASCIR 的注册部分搜索 `$1`：
- 如果已注册：停止并通知用户
- 如果未注册：继续注册

### 步骤 5：注册数据类型

使用 `Edit` 将数据类型条目添加到 `ascir_registry_file`。遵循该 ASCIR 算子的现有模式。

### 步骤 6：处理类型转换逻辑（如果需要）

如果 `$2` 为 true：
- 使用 `Edit` 将类型转换逻辑添加到 `codegen_feature_registry_file`
- 确保从 `$1` 到 `$3` 的转换配置正确

### 步骤 7：提供测试生成选项

询问用户是否要生成端到端测试用例：

如果是：
1. 使用 `Grep` 查找 ASCIR 定义并确定输入数量（N）
2. 根据[图模式](../shared_resources/graph_pattern_summary.md)生成 mermaid 图
3. 向用户展示图并询问确认/修改
4. 生成用例名称：`{lower_ascir_name}_{lower_dtype_without_dt_prefix}`
5. 调用 `Skill(end2end-st-generation)` 并传入：
   - operations：从 ASCIR 名称派生
   - inputs：N
   - dtype：$1
   - case_name：上面生成的
   - dim_nums：3

如果否：结束工作流程

## 参考文档

- [支持的数据类型](../shared_resources/dtype.md)
- [图模式](../shared_resources/graph_pattern_summary.md)

## 调用示例

```bash
/ascir-dtype-register Abs DT_FLOAT16 false
/ascir-dtype-register Add DT_INT8 true DT_INT32
```
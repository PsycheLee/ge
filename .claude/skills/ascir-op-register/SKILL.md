---
name: ascir-op-register
description: 为 GE 框架注册完整的 ASCIR 算子。包括算子注册、ATT 和 Codegen 实现类框架、头文件声明和可选的测试用例生成。
argument-hint: <op_name> <inputs> <outputs> <compute_type> [dtype]
allowed-tools: Read, Write, Edit, Grep, AskUserQuestion, Task, Bash
model: sonnet
---

你正在为 GE 框架注册一个新的 ASCIR 算子。这涉及多个文件的修改和新文件的创建。

## 配置说明

- `config.json`：项目根目录（绝对路径或为空时自动检测）
- `shared_resources/path.json`：相对路径配置
- `reference/path.json`：skill 专用相对路径配置

## 输入参数

从用户输入中解析参数：

**必需参数：**
- `$0`（必需）：算子名称（PascalCase，如 "MyOp"）
- `$1`（必需）：输入数量（0, 1, 2, 或 "dynamic"）
- `$2`（必需）：输出数量（1 或 "dynamic"）
- `$3`（必需）：计算类型（elewise, load, store, broadcast, reduction 等）
- `$4`（必需）：支持的数据类型

**可选参数：**
- `--version`：版本 "v1" 或 "v2"（默认："v2"）
- `--no-test`：跳过测试生成
- '--api-call': Bool, 是否需要生成APICall (默认false, 不需要)

## 工作流程

### 步骤 1：验证输入

如果缺少必需参数，使用 `AskUserQuestion` 收集它们。

### 步骤 2：加载配置

1. 读取 `../config.json` 获取 `project_root`
   - 如果为空，使用 `git rev-parse --show-toplevel` 自动检测
2. 读取 `reference/path.json` 获取各文件路径

### 步骤 3：检查算子是否已存在

使用 `Grep` 在 `ascir_registry` 中搜索算子名称：
- 如果已存在：停止并通知用户
- 如果不存在：继续注册

### 步骤 4：确定数据类型

支持的数据类型列表：[dtype.md](../shared_resources/dtype.md)

### 步骤 5：添加常量定义

使用 `Edit` 在 `att_const_values` 中添加常量：
```cpp
inline const std::string k{OpName} = "{OpName}";
```

### 步骤 6：创建 API Call 实现
// todo 暂时不支持


### 步骤 7：添加算子类型映射

使用 `Edit` 在 `ascgraph_info_complete` 的 `kOpTypeToComputeType` 中添加：
```cpp
{{OpName}::Type, ge::ComputeType::kCompute{ComputeType}},
```

### 步骤 8：添加 Python API 声明

使用 `Edit` 在 `pyascir` 的 `OP` 宏定义列表中添加：
```cpp
OP({OpName})            \
```

### 步骤 9：添加 Python API 函数

使用 `Edit` 在 `ascir_api` 中添加 API 函数：
```cpp
def {op_name}(owner_graph: ascir.HintGraph,
              x: ascir.OpsOperatorOutput, // 根据输入数量生成
              *,
              axis: List[ascir.Axis],
              size: Optional[List[ascir.SizeExpr]] = None,
              stride: Optional[List[ascir.SizeExpr]] = None
              ) -> ascir.OpsOperatorOutput:
    return _common_in_{$1}_out_1_normal_op("{op_name}", owner_graph, x, axis=axis, size=size, stride=stride)
```

### 步骤 10：注册 ASCIR 算子

使用 `Edit` 在 `ascir_registry` 中添加算子注册：

```cpp
REG_ASC_IR({OpName})
    .Input("x", "T")  // 根据输入数量生成
    .Output("y", "T") // 根据输出数量生成
    .DataType("T", TensorType{DT_FLOAT})  // 或自定义数据类型
    .ComputeType(ge::ComputeType::kCompute{ComputeType})
    .Impl(v2_soc_versions, {
        ge::ascir::AscIrImplCreator<ge::ascir::{OpName}AscIrAttImplV2>(),
        ge::ascir::AscIrImplCreator<ge::ascir::{OpName}AscIrCodegenImplV2>(),
        {{"T", TensorType{DT_FLOAT}}}
    });
```

### 步骤 11：注册 ATT 实现类

使用 `Edit` 在 `att_ascir_impl` 中添加：
```cpp
REG_ASC_IR_ATT_V2_CLASS_DEFINE({OpName});
```

### 步骤 12：创建 Codegen 实现类

使用 `Edit` 在 `codegen_ascir_impl` 中添加实现类：

```cpp
class {OpName}AscIrCodegenImplV2 : public AscIrCodegenV2 {
public:
  [[nodiscard]] std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcTmpBufSize(const ge::AscNode &node) override {
    return CalcVoidTmpSizeV2(node);
  }
  [[nodiscard]] std::string GetApiCallName() const override {
    return "{OpName}ApiCall";
  }
  [[nodiscard]] std::string GetApiName() const override {
    return "{OpName}";
  }
  [[nodiscard]] std::vector<std::string> LoadApiHeaderFiles() const override {
    return {"{op_name}.h"};
  }
};
```

### 步骤 13：注册性能模型

使用 `Edit` 在 `ascir_api_perf` 中添加：
```cpp
ApiPerfRegister<ApiPerf> {op_name}_api_perf_v2(ApiPerfRegisterV2(k{OpName}, GetPerfFunc(kUnitVector), nullptr,
                                                           &perf_param_table_v2, &tiling_schedule_config_table_v2));
```

### 步骤 14：生成测试用例（可选）
// todo UT/ST
如果未设置 `--no-test`：
1. 确定输入数量
2. 调用 `Task` 执行 `graph-generation` 生成图函数
3. 调用 `Task` 执行 `end2end-st-generation` 生成测试用例

## 参考文档

- [数据类型](../shared_resources/dtype.md)
- [计算类型](reference/compute_types.md)
- [算子示例](reference/op_examples.md)

## 调用示例

```bash
# 注册一元操作（默认 DT_FLOAT）
/ascir-op-register Round 1 1 elewise

# 注册二元操作
/ascir-op-register MyAdd 2 1 elewise

# 指定数据类型
/ascir-op-register Round 1 1 elewise DT_FLOAT,DT_FLOAT16

# 特殊计算类型
/ascir-op-register CustomLoad 1 1 load DT_FLOAT16

# 跳过测试
/ascir-op-register Round 1 1 elewise --no-test
```

## 输出摘要

该 skill 生成/修改：
1. 常量定义（att_const_values.h）
2. API Call 实现（2个文件）
3. 类型映射（ascgraph_info_complete.cpp）
4. Python API（2个文件）
5. ASCIR 注册（ascir_builtin_ops.cpp）
6. ATT 注册（att_ascir_impl.h）
7. Codegen 实现（codegen_ascir_impl.h）
8. 性能模型注册（ascir_api_perf.cpp）
9. 可选的测试用例
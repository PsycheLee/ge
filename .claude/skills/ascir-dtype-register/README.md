# ascir-dtype-register

注册 ASCIR 操作符的新数据类型支持。

## 功能

- 验证 ASCIR 操作符是否存在
- 在 ASCIR registry 中注册新数据类型
- 添加类型转换逻辑（如需要）
- 可选生成端到端测试用例

## 使用方法

```bash
/ascir-dtype-register <ascir_name> <ascir_dtype> <requires_cast> [cast_to_dtype]
```

### 参数

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `ascir_name` | string | 是 | ASCIR 名称，首字母大写（如 "Abs", "Add"） |
| `ascir_dtype` | enum | 是 | 数据类型，见 [dtype.md](../shared_resources/dtype.md) |
| `requires_cast` | bool | 是 | 是否需要类型转换（true/false） |
| `cast_to_dtype` | enum | 条件 | 目标类型，requires_cast=true 时必需 |

### 示例

```bash
# 不需要类型转换
/ascir-dtype-register Abs DT_FLOAT16 false

# 需要类型转换
/ascir-dtype-register Add DT_INT8 true DT_INT32

# BF16 支持
/ascir-dtype-register Sqrt DT_BF16 false
```

## 工作流程

1. **验证输入** - 检查参数完整性
2. **加载配置** - 从 `res/path.json` 读取文件路径
3. **验证 ASCIR** - 确认操作符已存在
4. **检查重复** - 验证 dtype 未被注册
5. **注册 dtype** - 添加到 ASCIR registry
6. **处理转换逻辑** - 如需要，添加 cast 逻辑
7. **询问测试** - 是否生成端到端测试用例

## 输出

### 注册成功

在 `ascir_registry_file` 中添加：

```cpp
// Abs operator
DT_FLOAT16,  // Newly registered
```

### 类型转换（如需要）

在 `codegen_feature_registry_file` 中添加：

```cpp
// Cast DT_INT8 to DT_INT32
AddCastFeature(DT_INT8, DT_INT32);
```

### 可选测试用例

调用 `/end2end-st-generation` 生成完整测试。

## 依赖文件

- `res/path.json` - 文件路径配置
- `../shared_resources/dtype.md` - 数据类型定义
- `../shared_resources/graph_pattern_summary.md` - 图模式

## 配置

编辑 `res/path.json` 设置版本路径：

```json
{
  "v1": {
    "ascir_registry_file": "path/to/v1/registry.h",
    "codegen_feature_registry_file": "path/to/v1/registry.cpp"
  },
  "v2": {
    "ascir_registry_file": "path/to/v2/registry.h",
    "codegen_feature_registry_file": "path/to/v2/registry.cpp"
  }
}
```
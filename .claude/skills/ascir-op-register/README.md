# ascir-op-register

注册完整的 ASCIR（Ascend IR）算子。

## 使用方法

```bash
/ascir-op-register <op_name> <inputs> <outputs> <compute_type> [dtypes]
```

### 参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `op_name` | 算子名称（PascalCase） | `MyOp`, `CustomAdd` |
| `inputs` | 输入数量 | `1`, `2`, `dynamic` |
| `outputs` | 输出数量 | `1`, `dynamic` |
| `compute_type` | 计算类型 | `elewise`, `load`, `store`, `broadcast` |
| `dtypes` | 支持的数据类型（可选） | `DT_FLOAT,DT_FLOAT16` |

### 计算类型

- `elewise` - 逐元素计算
- `load` - 内存加载
- `store` - 内存存储
- `broadcast` - 广播操作

### 示例

```bash
# 简单一元操作
/ascir-op-register MySqrt 1 1 elewise

# 二元操作，指定数据类型
/ascir-op-register MyAdd 2 1 elewise DT_FLOAT,DT_FLOAT16

# 带属性的操作
/ascir-op-register Scale 1 1 elewise --attrs "scale:float"

# 跳过测试
/ascir-op-register TestOp 1 1 elewise --no-test
```

## 生成的文件

1. 算子注册代码（添加到 `ascir_builtin_ops.cpp`）
2. ATT 实现类框架（`{op_name}_asc_ir_att_impl.h`）
3. Codegen 实现类框架（`{op_name}_asc_ir_codegen_impl.h`）
4. 可选的测试用例
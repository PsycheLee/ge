# ASCIR 算子示例 以'v2'为例

## 一元操作

```cpp
REG_ASC_IR(Abs)
    .Input("x", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, ...})
    .ComputeType(ge::ComputeType::kComputeElewise)
    .Impl(v2_soc_versions, {...});
```

## 二元操作

```cpp
REG_ASC_IR(Add)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, ...})
    .ComputeType(ge::ComputeType::kComputeElewise)
    .Impl(v2_soc_versions, {...});
```

## 带属性的操作

```cpp
REG_ASC_IR(Cast)
    .Input("x", "T")
    .Output("y", "V")
    .DataType("T", TensorType{...})
    .DataType("V", TensorType{...})
    .Attr<ge::DataType>("dst_type")
    .ComputeType(ge::ComputeType::kComputeElewise)
    .Impl(v2_soc_versions, {...});
```
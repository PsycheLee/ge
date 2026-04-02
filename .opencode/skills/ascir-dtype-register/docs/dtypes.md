# 数据类型定义

## DataType 枚举

```cpp
enum DataType {
  DT_FLOAT = ::C_DT_FLOAT,
  DT_FLOAT16 = ::C_DT_FLOAT16,
  DT_INT8 = ::C_DT_INT8,
  DT_INT32 = ::C_DT_INT32,
  DT_UINT8 = ::C_DT_UINT8,
  DT_INT16 = ::C_DT_INT16,
  DT_UINT16 = ::C_DT_UINT16,
  DT_UINT32 = ::C_DT_UINT32,
  DT_INT64 = ::C_DT_INT64,
  DT_UINT64 = ::C_DT_UINT64,
  DT_BF16 = ::C_DT_BF16,
};
```

## C++ 类型映射

| DataType | C++ Type |
|----------|----------|
| DT_FLOAT | float |
| DT_FLOAT16 | half |
| DT_BF16 | bfloat16_t |
| DT_INT8 | int8_t |
| DT_INT16 | int16_t |
| DT_INT32 | int |
| DT_INT64 | int64_t |
| DT_UINT8 | uint8_t |
| DT_UINT16 | uint16_t |
| DT_UINT32 | uint32_t |
| DT_UINT64 | uint64_t |

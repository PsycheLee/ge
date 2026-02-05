# 计算类型

## 支持的计算类型

| 类型 | 说明 | 使用场景 |
|------|------|----------|
| `elewise` | 逐元素计算 | Add, Sub, Mul, Abs, Sqrt 等 |
| `load` | 内存加载 | Load 操作 |
| `store` | 内存存储 | Store 操作 |
| `broadcast` | 广播操作 | Broadcast 操作 |
| `reduction` | 归约操作 | ReduceSum, ReduceMax 等 |
| `invalid` | 无效/特殊计算 | Data, Scalar, Output 等 |

## 使用示例

```cpp
// 逐元素计算
.ComputeType(ge::ComputeType::kComputeElewise)

// 内存加载
.ComputeType(ge::ComputeType::kComputeLoad)

// 内存存储
.ComputeType(ge::ComputeType::kComputeStore)

// 广播
.ComputeType(ge::ComputeType::kComputeBroadcast)
```
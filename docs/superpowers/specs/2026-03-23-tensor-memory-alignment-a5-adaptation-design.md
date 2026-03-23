# TensorUtils::GetTensorMemorySizeInBytes 适配 A5 版本内存对齐规则

## 背景

1. A5 之前的版本，算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. A5 版本，算子输出内存分配规则变更，只需要做 **32对齐**

当前 GE 中 `TensorUtils::GetTensorMemorySizeInBytes` 固定使用"32对齐+32"的逻辑，需要适配不同平台的 padding_size 能力。

## 设计方案

### 核心思路

通过 `rtGetSocSpec` 运行时接口查询平台的 `padding_size` 能力：
- 旧平台：`padding_size = 32`
- A5 平台：`padding_size = 0`

### 查询接口

```cpp
rtError_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen);

// 查询参数
label = "AICoreSpec"
key = "padding_size"
```

### 对齐计算公式

```cpp
append_size = 32 + padding_size  // 32对齐 + padding_size
aligned_size = ((size + append_size - 1) / 32) * 32
```

### 平台配置示例

| 平台 | padding_size | 实际对齐规则 |
|------|-------------|-------------|
| Ascend910B | 32 | 32对齐+32 |
| Ascend910B3 | 32 | 32对齐+32 |
| Ascend035B | 16 | 32对齐+16 |
| A5 平台 | 0 | 仅32对齐 |

## 详细设计

### 修改文件

- `graph_metadef/graph/utils/tensor_utils.cc`

### 修改内容

#### 1. 添加头文件引用

```cpp
#include "runtime/rt.h"  // for rtGetSocSpec
```

#### 2. 添加辅助函数

在匿名命名空间中添加 `GetPaddingSizeFromSocSpec` 函数：

```cpp
static bool GetPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Util][GetPaddingSize] rtGetSocSpec failed, ret=%d", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Util][GetPaddingSize] Invalid padding_size value: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    GELOGW("[Util][GetPaddingSize] padding_size %" PRId64 " is negative", padding_size);
    return false;
  }

  return true;
}
```

#### 3. 修改 GetTensorMemorySizeInBytes 函数

```cpp
GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY graphStatus
TensorUtils::GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp) {
  const graphStatus graph_status = GetTensorSizeInBytes(desc_temp, size_temp);
  if (graph_status != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  // 动态获取 padding_size
  int64_t padding_size = 0;
  if (!GetPaddingSizeFromSocSpec(padding_size)) {
    GELOGE(GRAPH_FAILED, "[Get][PaddingSize] Failed to get padding_size from soc spec");
    return GRAPH_FAILED;
  }

  // 计算对齐后的内存大小：32对齐 + padding_size
  const int64_t append_size = kDataMemAlignSize + padding_size;
  if (size_temp > (std::numeric_limits<int64_t>::max() - append_size)) {
    GELOGW("[Util][CalcBytesSize] Mem size %" PRId64 " after alignment is bigger than INT64_MAX", size_temp);
  } else {
    size_temp = ((size_temp + append_size - 1) / kDataMemAlignSize) * kDataMemAlignSize;
  }
  return GRAPH_SUCCESS;
}
```

## 设计决策

| 决策项 | 选择 | 原因 |
|--------|------|------|
| 接口变更 | 不修改接口签名 | 最小化影响调用方 |
| padding_size 缓存 | 每次查询 | 用户指定 |
| 查询失败处理 | 返回错误 | 用户指定 |

## 影响范围

调用 `GetTensorMemorySizeInBytes` 的模块：
- `base/graph/build/memory/var_mem_assign_util.cc`
- `runtime/v1/hybrid/model/hybrid_model_builder.cc`
- `runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc`
- `runtime/v1/hybrid/executor/hybrid_model_executor.cc`
- `compiler/engines/custom_engine/custom_ops_kernel_builder.cc`
- `runtime/v1/single_op/task/op_task.cc`
- `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`

## 测试要点

1. 验证在 padding_size=32 的平台上，内存分配行为与之前一致
2. 验证在 padding_size=0 的平台上，内存分配仅做32对齐
3. 验证 rtGetSocSpec 失败时正确返回错误
4. 验证边界情况（size=0、超大 size 等）
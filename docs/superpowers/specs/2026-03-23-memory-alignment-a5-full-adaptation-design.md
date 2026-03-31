# 内存对齐 A5 平台完整适配设计

## 背景

1. A5 之前的版本，算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. A5 版本，算子输出内存分配规则变更，只需要做 **32对齐**

通过 `rtGetSocSpec` 运行时接口查询平台的 `padding_size` 能力：
- 旧平台：`padding_size = 32`
- A5 平台：`padding_size = 0`

## 已完成适配

`graph_metadef/graph/utils/tensor_utils.cc` - `GetTensorMemorySizeInBytes` 已适配，本次更新缓存方案。

## 本次适配范围

### 需要修改的文件

| 文件 | 函数 | 当前逻辑 |
|------|------|---------|
| `graph_metadef/graph/utils/tensor_utils.cc` | `GetTensorMemorySizeInBytes` | 已适配，需改为缓存方案 |
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | `GetAlignedAndPaddingSize` | `isPadding=true` 时：32对齐+32 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | `AlignOutputMemSize` | 32对齐+32 |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | `CalcAlignedSizeByShape` | `RoundUp` + 32 |
| `tests/ge/st/testcase/test_fm_memory_refresh.cc` | 测试代码 | 硬编码 `32 + 32` |

### 不修改的文件

| 文件 | 原因 |
|------|------|
| `tests/framework/ge_runtime_stub/src/fake_value.cc` | 测试桩代码，保持固定值 |
| `tests/framework/ge_runtime_stub/src/gert_tensor_data_faker.cc` | 测试桩代码，保持固定值 |
| `tests/ge/st/testcase/test_davinci_model_execute.cc` | `32 + 32` 是 stream 数量，非内存对齐 |
| `tests/ge/ut/ge/graph/build/memory/checker/node_checker_utils_unittest.cc` | 单元测试代码，保持固定值 |
| `tests/ge/ut/ge/graph/build/test_memory_shared_graph.cc` | 单元测试代码，保持固定值 |

## 设计方案

### 缓存策略

每个需要适配的文件各自实现独立的缓存：

```cpp
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;  // 默认值

static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    return false;
  }

  return padding_size >= 0;
}

static int64_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = 32;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = 32;  // 查询失败使用默认值
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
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

### 1. tensor_utils.cc - 更新缓存方案

**文件：** `graph_metadef/graph/utils/tensor_utils.cc`

**修改内容：**

```cpp
#include "runtime/rt_external.h"

namespace {
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;

static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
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

static int64_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = 32;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      GELOGW("[Util][GetPaddingSize] Query failed, using default value 32");
      padding_size = 32;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}

// GetTensorMemorySizeInBytes 使用缓存的 padding_size
// 查询失败时 GetPaddingSizeFromSocSpec 返回默认值 32，不会返回错误
}  // namespace
```

`GetTensorMemorySizeInBytes` 函数修改为：

```cpp
GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY graphStatus
TensorUtils::GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp) {
  const graphStatus graph_status = GetTensorSizeInBytes(desc_temp, size_temp);
  if (graph_status != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  // 使用缓存的 padding_size，查询失败时返回默认值 32
  const int64_t padding_size = GetPaddingSizeFromSocSpec();

  // 计算对齐后的内存大小：32对齐 + padding_size
  const int64_t append_size = kDataMemAlignSize + padding_size;
  if (size_temp > (std::numeric_limits<int64_t>::max() - append_size)) {
    GELOGW("[Util][CalcBytesSize] Mem size %" PRId64 " after alignment is bigger than INT64_MAX", size_temp);
  } else {
    size_temp = ((size_temp + append_size - 1) / kDataMemAlignSize) * kDataMemAlignSize;
  }
  return GRAPH_SUCCESS;
}

### 2. stream_executor.cpp - 适配 GetAlignedAndPaddingSize

**文件：** `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp`

**修改内容：**

```cpp
#include "runtime/rt_external.h"

namespace {
static std::once_flag g_padding_size_flag;
static size_t g_cached_padding_size = 32UL;

static bool QueryPaddingSizeFromSocSpec(size_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};
  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] rtGetSocSpec failed, ret=%d", ret);
    return false;
  }
  // 检查是否以负号开头
  if (padding_size_str[0] == '-') {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] padding_size is negative: %s", padding_size_str);
    return false;
  }
  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<size_t>(strtoull(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] Invalid padding_size value: %s", padding_size_str);
    return false;
  }
  return true;
}

static size_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    size_t padding_size = 32UL;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = 32UL;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}

aclError GetAlignedAndPaddingSize(const size_t size, const bool isPadding, size_t &alignedSize) {
  const size_t padding_size = GetPaddingSizeFromSocSpec();
  const size_t max_append = DATA_MEMORY_ALIGN_SIZE + padding_size;

  // check overflow
  if ((size + max_append) < size) {
    ACL_LOG_INNER_ERROR("[Check][Size]size too large: %zu", size);
    return ACL_ERROR_INVALID_PARAM;
  }

  // align size to multiple of 32 and padding_size if needed
  const size_t appendSize = isPadding ? DATA_MEMORY_ALIGN_SIZE + padding_size : DATA_MEMORY_ALIGN_SIZE;
  alignedSize = (size + appendSize - 1UL) / DATA_MEMORY_ALIGN_SIZE * DATA_MEMORY_ALIGN_SIZE;
  return ACL_SUCCESS;
}
}  // namespace
```

### 3. ge_local_ops_kernel_builder.cc - 适配 AlignOutputMemSize

**文件：** `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`

**修改内容：**

```cpp
#include "runtime/rt_external.h"

namespace {
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;

static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};
  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Get][PaddingSize] rtGetSocSpec failed, ret=%d", ret);
    return false;
  }
  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Get][PaddingSize] Invalid padding_size value: %s", padding_size_str);
    return false;
  }
  if (padding_size < 0) {
    GELOGW("[Get][PaddingSize] padding_size %" PRId64 " is negative", padding_size);
    return false;
  }
  return true;
}

static int64_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = 32;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = 32;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}

int64_t AlignOutputMemSize(const int64_t mem_size) {
  const int64_t padding_size = GetPaddingSizeFromSocSpec();
  const int64_t append_size = kMemAlignSize + padding_size;
  GE_ASSERT_TRUE(mem_size < std::numeric_limits<int64_t>::max() - append_size);
  return (mem_size + append_size - 1) / kMemAlignSize * kMemAlignSize;
}
}  // namespace
```

### 4. shape_utils.cc - 适配 CalcAlignedSizeByShape

**文件：** `graph_metadef/exe_graph/lowering/shape_utils.cc`

**修改内容：**

```cpp
#include "runtime/rt_external.h"

namespace gert {
const Shape g_vec_1_shape = {1};

static std::once_flag g_padding_size_flag;
static uint64_t g_cached_padding_size = 32UL;

static bool QueryPaddingSizeFromSocSpec(uint64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};
  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Get][PaddingSize] rtGetSocSpec failed, ret=%d", ret);
    return false;
  }
  // 检查是否以负号开头
  if (padding_size_str[0] == '-') {
    GELOGW("[Get][PaddingSize] padding_size is negative: %s", padding_size_str);
    return false;
  }
  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<uint64_t>(strtoull(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Get][PaddingSize] Invalid padding_size value: %s", padding_size_str);
    return false;
  }
  return true;
}

static uint64_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    uint64_t padding_size = 32UL;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = 32UL;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}

ge::graphStatus CalcAlignedSizeByShape(const Shape &shape, ge::DataType data_type, uint64_t &ret_tensor_size) {
  constexpr uint64_t kAlignBytes = 32U;
  auto shape_size = shape.GetShapeSize();
  int64_t cal_size = 0;
  if (data_type == ge::DT_STRING) {
    uint32_t type_size = 0U;
    GE_ASSERT_TRUE(ge::TypeUtils::GetDataTypeLength(data_type, type_size));
    if (ge::MulOverflow(shape_size, static_cast<int64_t>(type_size), cal_size)) {
      GELOGE(ge::GRAPH_FAILED, "[Calc][TensorSizeByShape] shape_size[%ld] multiplied by type_size[%u] overflowed!",
             shape_size, type_size);
      return ge::GRAPH_FAILED;
    }
  } else {
    cal_size = ge::GetSizeInBytes(shape_size, data_type);
  }
  if (cal_size < 0) {
    GELOGE(ge::GRAPH_FAILED, "[Calc][TensorSizeByShape] shape_size[%" PRId64 "] data_type[%s] failed", shape_size,
           ge::TypeUtils::DataTypeToSerialString(data_type).c_str());
    return ge::GRAPH_FAILED;
  }

  const uint64_t padding_size = GetPaddingSizeFromSocSpec();
  ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + padding_size;
  return ge::GRAPH_SUCCESS;
}
}  // namespace gert
```

### 5. test_fm_memory_refresh.cc - 适配测试代码

**文件：** `tests/ge/st/testcase/test_fm_memory_refresh.cc`

**修改内容：**

将硬编码的 `(output_mem_size + 32 + 32 - 1UL) / 32 * 32` 替换为调用 `TensorUtils::GetTensorMemorySizeInBytes`：

```cpp
// 原代码
int64_t align_size = (output_mem_size + 32 + 32 - 1UL) / 32 * 32;

// 替换为
int64_t align_size = 0;
(void)TensorUtils::GetTensorMemorySizeInBytes(output_tensor, align_size);
```

## 设计决策

| 决策项 | 选择 | 原因 |
|--------|------|------|
| padding_size 缓存 | `std::call_once` 只查询一次 | 用户指定 |
| 缓存位置 | 各文件独立缓存 | 保持私有，最小化影响 |
| GetAlignedAndPaddingSize 的 isPadding 参数 | 保留 | 当 `isPadding=false` 时仅做32对齐 |
| 测试桩代码 | 不修改 | 保持固定值即可 |
| 查询失败时行为 | 使用默认值32 | 保证系统可用性，不中断业务 |
| 负值检查 | 统一检查 | 所有文件都检查负值，防止非法输入 |

### 关于 tensor_utils.cc 行为变更说明

当前 `tensor_utils.cc` 中 `GetTensorMemorySizeInBytes` 在查询失败时返回 `GRAPH_FAILED`。本次适配将改为：

- **缓存层**：查询失败时使用默认值32，不返回错误
- **业务层**：`GetTensorMemorySizeInBytes` 使用缓存的 padding_size 进行计算

这是一个**行为变更**：从"查询失败返回错误"变为"查询失败使用默认值"。这样设计可以保证：
1. 即使 `rtGetSocSpec` 临时不可用，系统仍可正常工作
2. 行为与其他模块（stream_executor.cpp 等）保持一致

### 溢出检查说明

各函数已有溢出检查机制：

| 文件 | 函数 | 溢出检查方式 |
|------|------|-------------|
| tensor_utils.cc | GetTensorMemorySizeInBytes | `size_temp > max - append_size` |
| stream_executor.cpp | GetAlignedAndPaddingSize | `size + max_append < size` |
| ge_local_ops_kernel_builder.cc | AlignOutputMemSize | `GE_ASSERT_TRUE(mem_size < max - append_size)` |
| shape_utils.cc | CalcAlignedSizeByShape | `cal_size` 为 int64，`RoundUp` 结果为 uint64，相加安全 |

## 测试要点

1. 验证 padding_size=32 时行为与之前一致
2. 验证 padding_size=0 时仅做32对齐
3. 验证 `std::call_once` 只查询一次
4. 验证查询失败时使用默认值32
5. 各模块独立测试缓存正确性
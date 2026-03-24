# padding_size 查询函数统一设计方案

## 背景

### 问题背景
1. A5 之前的版本，算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. A5 版本，算子输出内存分配规则变更，只需要做 **32对齐**
3. 通过 `rtGetSocSpec` 运行时接口查询平台的 `padding_size` 能力：
   - 旧平台：`padding_size = 32`
   - A5 平台：`padding_size = 0`

### 现状
当前 `QueryPaddingSizeFromSocSpec` 函数在 6 个文件中重复定义，存在以下差异：
- **参数类型不一致**：`int64_t&`、`uint64_t&`、`size_t&`
- **负值检查方式不一致**：转换后检查数值 vs 转换前检查字符串

## 设计目标

1. 统一所有模块的核心逻辑
2. 参数类型统一为 `int64_t`
3. 负值检查统一为转换后检查数值

## 详细设计

### 统一后的核心逻辑

```cpp
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    // 日志输出（各模块使用各自的日志宏）
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    // 日志输出：Invalid padding_size value
    return false;
  }

  if (padding_size < 0) {
    // 日志输出：padding_size is negative
    return false;
  }

  return true;
}
```

### 需要修改的文件

#### 1. api/acl/acl_op_executor/single_op/executor/stream_executor.cpp

**修改前**：
```cpp
static bool QueryPaddingSizeFromSocSpec(size_t &padding_size) {
  // ...
  // 检查是否以负号开头
  if (padding_size_str[0] == '-') {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] padding_size is negative: %s", padding_size_str);
    return false;
  }
  // ...
  padding_size = static_cast<size_t>(strtoull(padding_size_str, &end_ptr, 10));
  // ...
}
```

**修改后**：
```cpp
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] rtGetSocSpec failed, ret=%d", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] Invalid padding_size value: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    ACL_LOG_INNER_ERROR("[Get][PaddingSize] padding_size %" PRId64 " is negative", padding_size);
    return false;
  }

  return true;
}
```

**调用处适配**：
```cpp
// GetPaddingSizeFromSocSpec 返回类型改为 int64_t
// g_cached_padding_size 类型改为 int64_t
static int64_t g_cached_padding_size = 32;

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

// GetAlignedAndPaddingSize 函数中
const int64_t padding_size = GetPaddingSizeFromSocSpec();
```

#### 2. graph_metadef/exe_graph/lowering/shape_utils.cc

**修改前**：
```cpp
static bool QueryPaddingSizeFromSocSpec(uint64_t &padding_size) {
  // ...
  // 检查是否以负号开头
  if (padding_size_str[0] == '-') {
    GELOGW("[Get][PaddingSize] padding_size is negative: %s", padding_size_str);
    return false;
  }
  // ...
  padding_size = static_cast<uint64_t>(strtoull(padding_size_str, &end_ptr, 10));
  // ...
}
```

**修改后**：
```cpp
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
```

**调用处适配**：
```cpp
// g_cached_padding_size 类型改为 int64_t
static int64_t g_cached_padding_size = 32;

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

// CalcAlignedSizeByShape 函数中
const int64_t padding_size = GetPaddingSizeFromSocSpec();
ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + static_cast<uint64_t>(padding_size);
```

### 不需要修改的文件

以下 4 个文件核心逻辑已符合要求，无需修改：
- `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc`
- `compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc`
- `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`
- `graph_metadef/graph/utils/tensor_utils.cc`

## 测试验证

修改完成后，执行编译验证：
```bash
source /home/hua/Ascend/cann/set_env.sh && bash build.sh
```

## 风险评估

- **影响范围**：仅修改内部函数实现，不影响外部接口
- **兼容性**：返回值语义不变，调用方逻辑无需修改
- **风险等级**：低
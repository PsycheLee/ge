# PR #1755 引发的 size=0 内存检查失败 Bug 分析

## 错误日志

```
[ERROR] GE(303798,python3):2026-04-21-13:12:00.383.414 [node_checker_utils.cc:196] AlignMemSize: ErrorNo: 4294967295(failed)size: 0
[ERROR] GE(303798,python3):2026-04-21-13:12:00.383.439 [node_checker_utils.cc:262] GetStrideForContinuousInput: ErrorNo: 4294967295(failed)size: 0 < 0, node: HcomReduce_1_HcclMemcpyPass_Identity0, out_index: 0
[ERROR] GE(303798,python3):2026-04-21-13:12:00.383.457 [continuous_input_node_checker.cc:38] ContinuousInputNodeChecker: ErrorNo: 4294967295(failed)peer_node: HcomReduce_1_HcclMemcpyPass_Identity0, topo_id: 2, out_index: 0
[ERROR] GE(303798,python3):2026-04-21-13:12:00.383.478 [special_node_checker.cc:41] special node memory check failed. type: ContinuousInput, graph: ge_default_20260421131200, node: HcomReduce_1, topo_id: 4(HcomReduce)
```

## 问题概述

PR #1755 合入后，在 A5 硬件上出现 `size = 0` 导致内存检查失败的 bug。

## 根因分析

### 1. PR #1755 的核心变更

PR #1755 将 `GetTensorMemorySizeInBytes` 替换为 `GetTensorMemorySizeInBytesWithAutoPadding`：

| 文件 | 变更 |
|------|------|
| `graph_prepare.cc` | Data 算子 size 计算 |
| `model_builder.cc` | 节点输出 size 计算 |
| `ge_local_ops_kernel_builder.cc` | 内存计算 |

核心差异：
- **旧接口**：固定 padding = 64 字节（2 × 32）
- **新接口**：动态 padding，通过 RTS 接口 `rtGetSocSpec` 获取硬件平台相关值

### 2. 两个接口的计算逻辑对比

#### 旧接口 `GetTensorMemorySizeInBytes`（tensor_utils.cc:295-308）

```cpp
// 64-byte alignment, if size is 0, align to 32 bytes
size_temp = ((size_temp + (kNum2 * kDataMemAlignSize) - 1) / kDataMemAlignSize) * kDataMemAlignSize;
// kNum2 = 2, kDataMemAlignSize = 32
```

计算公式：`(size + 64 - 1) / 32 × 32`

**当 size = 0 时**：`(0 + 64 - 1) / 32 × 32 = 63 / 32 × 32 = 1 × 32 = **32**`

#### 新接口 `GetTensorMemorySizeInBytesWithAutoPadding`（tensor_size_utils.cc:135-150）

```cpp
const int64_t padding_size = TensorUtilsEx::GetPaddingSize();  // A5 上返回 0
const int64_t append_size = kDataMemAlignSize + padding_size;  // 32 + 0 = 32
size_temp = ((size_temp + append_size - 1) / kDataMemAlignSize) * kDataMemAlignSize;
```

计算公式：`(size + append_size - 1) / 32 × 32`，其中 `append_size = 32 + padding_size`

**A5 硬件场景（padding_size = 0）**：
- `append_size = 32 + 0 = 32`
- 当 `size = 0` 时：`(0 + 32 - 1) / 32 × 32 = 31 / 32 × 32 = 0 × 32 = **0**`

### 3. 数学计算对比表

| 场景 | 原始 size | padding | append_size | 计算 | 结果 |
|------|-----------|---------|-------------|------|------|
| 旧接口（任何硬件） | 0 | 固定 64 | - | (0+63)/32×32 | **32** |
| 新接口（A5） | 0 | 动态 **0** | 32 | (0+31)/32×32 | **0** |
| 新接口（其他硬件） | 0 | 动态 32 | 64 | (0+63)/32×32 | **32** |

### 4. 问题触发路径

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. Data 算子 tensor 原始 size = 0                                │
│    （如 scalar tensor 或特殊 format tensor）                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 2. AdjustDataOpOutput() 调用                                     │
│    GetTensorMemorySizeInBytesWithAutoPadding(desc, size)        │
│    → 在 A5 上返回 size = 0                                       │
│    → TensorUtils::SetSize(output, 0)                            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 3. HcclMemcpyPass 创建 Identity 算子                             │
│    → 复制 Data 的 tensor desc                                    │
│    → Identity 的 size = 0                                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 4. ContinuousInputNodeChecker 检查 HcomReduce                    │
│    → GetStrideForContinuousInput(Identity)                      │
│    → TensorUtils::GetSize 返回 0                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 5. AlignMemSize(0) 失败                                          │
│    → GE_ASSERT_TRUE(size > 0) 触发                               │
│    → 返回 FAILED，报错 "size: 0"                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 5. A5 硬件 padding_size = 0 的来源

```
rtGetSocSpec("AICoreSpec", "padding_size") → 返回 "0"
     ↓
QueryPaddingSizeFromSocSpec() → 成功解析 "0"，返回 true
     ↓
（不触发 fallback，直接使用解析值）
     ↓
GetPaddingSize() → 返回 0（而非默认值 32）
```

代码逻辑（tensor_size_utils.cc:102-115）：
```cpp
// 只有负值才会被拒绝
if (padding_size_str[0] == '-') {
    GELOGW("[Parse][PaddingSize] Got negative value: %s", padding_size_str);
    return false;  // 触发 fallback
}
// "0" 是合法的正整数，被接受
padding_size = strtoll(padding_size_str, &end_ptr, kDecimalBase);  // 0
```

### 6. 根因总结

**新接口 `GetTensorMemorySizeInBytesWithAutoPadding` 移除了旧接口对 `size = 0` 的保护机制。**

旧接口设计意图（tensor_utils.cc:301 注释明确说明）：
```cpp
// 64-byte alignment, if size is 0, align to 32 bytes
```

这保证了即使是空 tensor 或 scalar tensor，也会分配最小 32 字节的内存空间，避免后续内存检查失败。

新接口依赖动态 `padding_size`，在 A5 硬件上该值为 0，导致：
- `append_size = 32 + 0 = 32`
- `(0 + 32 - 1) / 32 = 0`（整数除法向下取整）
- 最终 `size = 0 × 32 = 0`

## 修复方案

### 方案一：在新接口中添加最小 size 保护（推荐）

修改文件：`graph_metadef/graph/utils/tensor_size_utils.cc`

```cpp
GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY graphStatus
TensorUtilsEx::GetTensorMemorySizeInBytesWithAutoPadding(const GeTensorDesc &desc_temp, int64_t &size_temp) {
  const graphStatus graph_status = TensorUtils::GetTensorSizeInBytes(desc_temp, size_temp);
  if (graph_status != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  // 修复：保留旧接口对 size = 0 的保护机制，最小返回 32 字节
  // 这与旧接口 GetTensorMemorySizeInBytes 的设计意图一致：
  // "64-byte alignment, if size is 0, align to 32 bytes"
  if (size_temp == 0) {
    size_temp = kDataMemAlignSize;  // 32 字节
    return GRAPH_SUCCESS;
  }

  const int64_t padding_size = TensorUtilsEx::GetPaddingSize();
  const int64_t append_size = kDataMemAlignSize + padding_size;
  if (size_temp > (std::numeric_limits<int64_t>::max() - append_size)) {
    GELOGW("[Util][CalcBytesSize] Mem size %" PRId64 " after alignment is bigger than INT64_MAX", size_temp);
  } else {
    size_temp = ((size_temp + append_size - 1) / kDataMemAlignSize) * kDataMemAlignSize;
  }
  return GRAPH_SUCCESS;
}
```

**优点**：
- 保持与旧接口语义一致
- 兼容所有硬件平台
- 不影响其他代码路径

### 方案二：在 AlignMemSize 中放宽条件

修改文件：`compiler/graph/build/memory/checker/node_checker_utils.cc`

```cpp
Status NodeCheckerUtils::AlignMemSize(int64_t &size) {
  // 允许 size >= 0，而非仅 size > 0
  GE_ASSERT_TRUE(size >= 0, "size: %" PRId64 "", size);
  if (size == 0) {
    return SUCCESS;  // size = 0 不需要对齐
  }
  GE_ASSERT_TRUE(size < std::numeric_limits<int64_t>::max() - MEM_ALIGN_SIZE);
  size = (size + MEM_ALIGN_SIZE - 1) / MEM_ALIGN_SIZE * MEM_ALIGN_SIZE;
  return SUCCESS;
}
```

**缺点**：
- 可能掩盖其他问题（size = 0 本应是异常情况）
- 需要同时修改多处 size 检查逻辑

### 方案三：确保 GetPaddingSize 最小返回 32

修改文件：`graph_metadef/graph/utils/tensor_size_utils.cc`

```cpp
GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY int64_t TensorUtilsEx::GetPaddingSize() {
  static std::once_flag g_padding_size_flag;
  static int64_t g_cached_padding_size = 0;

  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = kDefaultPaddingSize;  // 32
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = kDefaultPaddingSize;
    }
    // 修复：确保最小 padding 为 32
    if (padding_size < kDefaultPaddingSize) {
      GELOGW("[Query][PaddingSize] padding_size %" PRId64 " less than default %" PRId64
             ", use default value", padding_size, kDefaultPaddingSize);
      padding_size = kDefaultPaddingSize;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
```

**优点**：
- 从源头保证 padding_size >= 32
- 对所有使用 GetPaddingSize 的场景生效

**缺点**：
- 可能违背 A5 硬件的设计意图（A5 可能确实需要 0 padding）

## 推荐修复方案

**推荐采用方案一**：在 `GetTensorMemorySizeInBytesWithAutoPadding` 中添加 `size = 0` 的特殊处理。

理由：
1. 保持与旧接口 `GetTensorMemorySizeInBytes` 的语义一致
2. 注释明确说明旧接口的设计意图："if size is 0, align to 32 bytes"
3. 这是最小侵入的修复，不影响其他代码路径
4. 符合内存分配的基本原则：即使是空 tensor 也应分配最小内存空间

## 相关文件

| 文件路径 | 说明 |
|----------|------|
| `graph_metadef/graph/utils/tensor_size_utils.cc` | 新接口实现（需修复） |
| `graph_metadef/graph/utils/tensor_utils.cc:295-308` | 旧接口实现（参考） |
| `compiler/graph/build/memory/checker/node_checker_utils.cc:196` | AlignMemSize 检查失败点 |
| `compiler/graph/build/memory/checker/node_checker_utils.cc:246-265` | GetStrideForContinuousInput 调用链 |
| `compiler/graph/passes/memory_conflict/hccl_memcpy_pass.cc:175-198` | Identity 算子创建 |
| `compiler/graph/preprocess/graph_prepare.cc:1527-1564` | AdjustDataOpOutput 调用新接口 |
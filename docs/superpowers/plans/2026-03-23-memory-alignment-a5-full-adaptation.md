# 内存对齐 A5 平台完整适配 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 为所有使用"32对齐+32"模式的代码添加 `std::call_once` 缓存，动态查询平台 `padding_size`。

**架构：** 各文件独立实现缓存方案，通过 `rtGetSocSpec` 查询 `padding_size`，使用 `std::call_once` 只查询一次。

**技术栈：** C++、std::call_once、rtGetSocSpec 运行时接口

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `graph_metadef/graph/utils/tensor_utils.cc` | 核心内存对齐计算，已适配，需添加缓存 |
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | ACL workspace 内存对齐 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | GeLocal 算子内存对齐 |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | 执行图 shape 相关内存计算 |
| `tests/ge/st/testcase/test_fm_memory_refresh.cc` | 测试代码适配 |

---

### 任务 1：tensor_utils.cc - 添加缓存方案

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_utils.cc:43-67`（GetPaddingSizeFromSocSpec 函数）
- 修改：`graph_metadef/graph/utils/tensor_utils.cc:320-342`（GetTensorMemorySizeInBytes 函数）

**当前状态：** 已有 `GetPaddingSizeFromSocSpec` 函数，但每次调用都查询 `rtGetSocSpec`。

- [ ] **步骤 1：确保必要的头文件已包含**

确保文件顶部包含以下头文件：
```cpp
#include <mutex>  // for std::once_flag, std::call_once
```

- [ ] **步骤 2：添加缓存变量和 once_flag**

在匿名命名空间中，`GetPaddingSizeFromSocSpec` 函数之前添加：

```cpp
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;
```

- [ ] **步骤 3：重命名并修改查询函数**

将原 `GetPaddingSizeFromSocSpec` 重命名为 `QueryPaddingSizeFromSocSpec`，并修改为：

```cpp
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
```

- [ ] **步骤 4：添加带缓存的获取函数**

```cpp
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
```

- [ ] **步骤 5：修改 GetTensorMemorySizeInBytes 使用缓存**

将 `GetTensorMemorySizeInBytes` 函数中的：
```cpp
int64_t padding_size = 0;
if (!GetPaddingSizeFromSocSpec(padding_size)) {
  GELOGE(GRAPH_FAILED, "[Get][PaddingSize] Failed to get padding_size from soc spec");
  return GRAPH_FAILED;
}
```

替换为：
```cpp
const int64_t padding_size = GetPaddingSizeFromSocSpec();
```

- [ ] **步骤 6：编译验证**

编译命令：
```bash
# 根据项目构建系统选择相应命令
# 示例：ninja -C out 或 make
```
预期：编译通过，无错误

- [ ] **步骤 7：运行现有测试**

运行：`source /home/hua/Ascend/cann/set_env.sh && bash tests/run_test.sh`
预期：现有测试全部通过

- [ ] **步骤 8：Commit**

```bash
git add graph_metadef/graph/utils/tensor_utils.cc
git commit -m "feat(tensor_utils): add std::call_once cache for padding_size

- Add QueryPaddingSizeFromSocSpec for actual query
- Add GetPaddingSizeFromSocSpec with std::call_once cache
- Query rtGetSocSpec only once, use default 32 on failure

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### 任务 2：stream_executor.cpp - 适配 GetAlignedAndPaddingSize

**文件：**
- 修改：`api/acl/acl_op_executor/single_op/executor/stream_executor.cpp`

- [ ] **步骤 1：添加头文件引用**

确保文件顶部包含以下头文件：
```cpp
#include <mutex>  // for std::once_flag, std::call_once
#include "runtime/rt_external.h"
```

- [ ] **步骤 2：添加缓存变量和查询函数**

在匿名命名空间中，`GetAlignedAndPaddingSize` 函数之前，`DATA_MEMORY_ALIGN_SIZE` 常量定义之后添加：

```cpp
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
```

注意：以上代码添加在现有匿名命名空间 `namespace { ... }` 内部。

- [ ] **步骤 3：修改 GetAlignedAndPaddingSize 函数**

将原函数替换为：

```cpp
aclError GetAlignedAndPaddingSize(const size_t size, const bool isPadding, size_t &alignedSize)
{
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
```

- [ ] **步骤 4：编译验证**

编译命令：
```bash
# 根据项目构建系统选择相应命令
# 示例：ninja -C out 或 make
```
预期：编译通过，无错误

- [ ] **步骤 5：运行相关测试**

运行：`source /home/hua/Ascend/cann/set_env.sh && bash tests/run_test.sh`
预期：相关测试通过

- [ ] **步骤 6：Commit**

```bash
git add api/acl/acl_op_executor/single_op/executor/stream_executor.cpp
git commit -m "feat(stream_executor): adapt GetAlignedAndPaddingSize for A5 platform

- Add std::call_once cache for padding_size
- Query rtGetSocSpec only once
- Support dynamic padding_size based on platform

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### 任务 3：ge_local_ops_kernel_builder.cc - 适配 AlignOutputMemSize

**文件：**
- 修改：`compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`

- [ ] **步骤 1：添加头文件引用**

确保文件顶部包含以下头文件：
```cpp
#include <mutex>  // for std::once_flag, std::call_once
#include "runtime/rt_external.h"
```

- [ ] **步骤 2：添加缓存变量和查询函数**

在匿名命名空间中，`AlignOutputMemSize` 函数之前，`kMemAlignSize` 常量定义之后添加：

```cpp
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
```

注意：以上代码添加在现有匿名命名空间 `namespace { ... }` 内部。

- [ ] **步骤 3：修改 AlignOutputMemSize 函数**

将原函数：
```cpp
int64_t AlignOutputMemSize(const int64_t mem_size) {
  GE_ASSERT_TRUE(mem_size < std::numeric_limits<int64_t>::max() - kMemAlignSize);
  return (mem_size + kMemAlignSize - 1) / kMemAlignSize * kMemAlignSize + kMemAlignSize;
}
```

替换为：
```cpp
int64_t AlignOutputMemSize(const int64_t mem_size) {
  const int64_t padding_size = GetPaddingSizeFromSocSpec();
  const int64_t append_size = kMemAlignSize + padding_size;
  GE_ASSERT_TRUE(mem_size < std::numeric_limits<int64_t>::max() - append_size);
  return (mem_size + append_size - 1) / kMemAlignSize * kMemAlignSize;
}
```

- [ ] **步骤 4：编译验证**

编译命令：
```bash
# 根据项目构建系统选择相应命令
# 示例：ninja -C out 或 make
```
预期：编译通过，无错误

- [ ] **步骤 5：运行相关测试**

运行：`source /home/hua/Ascend/cann/set_env.sh && bash tests/run_test.sh`
预期：相关测试通过

- [ ] **步骤 6：Commit**

```bash
git add compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc
git commit -m "feat(ge_local): adapt AlignOutputMemSize for A5 platform

- Add std::call_once cache for padding_size
- Query rtGetSocSpec only once
- Support dynamic padding_size based on platform

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### 任务 4：shape_utils.cc - 适配 CalcAlignedSizeByShape

**文件：**
- 修改：`graph_metadef/exe_graph/lowering/shape_utils.cc`

- [ ] **步骤 1：添加头文件引用**

确保文件顶部包含以下头文件：
```cpp
#include <mutex>  // for std::once_flag, std::call_once
#include "runtime/rt_external.h"
```

- [ ] **步骤 2：添加缓存变量和查询函数**

在 `g_vec_1_shape` 定义之后，`CalcAlignedSizeByShape` 函数之前添加（在 `namespace gert { }` 内部）：

```cpp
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
```

注意：以上代码添加在 `namespace gert { }` 内部，`CalcAlignedSizeByShape` 函数之前。

- [ ] **步骤 3：修改 CalcAlignedSizeByShape 函数**

将原函数中的：
```cpp
ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + kAlignBytes;
```

替换为：
```cpp
const uint64_t padding_size = GetPaddingSizeFromSocSpec();
ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + padding_size;
```

- [ ] **步骤 4：编译验证**

编译命令：
```bash
# 根据项目构建系统选择相应命令
# 示例：ninja -C out 或 make
```
预期：编译通过，无错误

- [ ] **步骤 5：运行相关测试**

运行：`source /home/hua/Ascend/cann/set_env.sh && bash tests/run_test.sh`
预期：相关测试通过

- [ ] **步骤 6：Commit**

```bash
git add graph_metadef/exe_graph/lowering/shape_utils.cc
git commit -m "feat(shape_utils): adapt CalcAlignedSizeByShape for A5 platform

- Add std::call_once cache for padding_size
- Query rtGetSocSpec only once
- Support dynamic padding_size based on platform

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### 任务 5：test_fm_memory_refresh.cc - 适配测试代码

**文件：**
- 修改：`tests/ge/st/testcase/test_fm_memory_refresh.cc:2581`

- [ ] **步骤 1：添加头文件引用**

在文件顶部的头文件区域添加：
```cpp
#include "graph/utils/tensor_utils.h"
```

- [ ] **步骤 2：定位并修改硬编码**

找到第 2581 行附近的代码：
```cpp
int64_t align_size = (output_mem_size + 32 + 32 - 1UL) / 32 * 32;
```

替换为：
```cpp
int64_t align_size = 0;
(void)TensorUtils::GetTensorMemorySizeInBytes(output_tensor, align_size);
```

- [ ] **步骤 3：验证测试**

运行：`source /home/hua/Ascend/cann/set_env.sh && bash tests/run_test.sh`
预期：测试通过

- [ ] **步骤 4：Commit**

```bash
git add tests/ge/st/testcase/test_fm_memory_refresh.cc
git commit -m "test: adapt test_fm_memory_refresh for dynamic padding_size

Replace hardcoded 32+32 alignment with TensorUtils::GetTensorMemorySizeInBytes

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## 完成检查清单

- [ ] tensor_utils.cc 缓存方案已添加
- [ ] stream_executor.cpp 已适配
- [ ] ge_local_ops_kernel_builder.cc 已适配
- [ ] shape_utils.cc 已适配
- [ ] test_fm_memory_refresh.cc 已适配
- [ ] 所有文件编译通过
- [ ] 现有测试通过
- [ ] 所有 Commit 已完成
# padding_size 查询函数统一实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 统一 6 个模块中 `QueryPaddingSizeFromSocSpec` 函数的核心逻辑，参数类型统一为 `int64_t`，负值检查统一为转换后检查数值。

**架构：** 保持各模块独立实现，统一核心逻辑：使用 `strtoll` 解析，转换后检查 `padding_size < 0`。

**技术栈：** C++17, CANN runtime API

**规格文档：** `docs/superpowers/specs/2026-03-24-padding-size-query-unify-design.md`

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | ACL 单算子执行器，参数类型 `size_t` → `int64_t` |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | 执行图形状计算，参数类型 `uint64_t` → `int64_t` |

---

## 任务 1：修改 stream_executor.cpp

**文件：**
- 修改：`api/acl/acl_op_executor/single_op/executor/stream_executor.cpp:26-78`

- [ ] **步骤 1：修改 g_cached_padding_size 类型**

将第 27 行：
```cpp
static size_t g_cached_padding_size = 32UL;
```
改为：
```cpp
static int64_t g_cached_padding_size = 32;
```

- [ ] **步骤 2：修改 QueryPaddingSizeFromSocSpec 函数签名和实现**

将第 29-50 行：
```cpp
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
```
改为：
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

- [ ] **步骤 3：修改 GetPaddingSizeFromSocSpec 返回类型**

将第 52-61 行：
```cpp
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
改为：
```cpp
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

- [ ] **步骤 4：修改 GetAlignedAndPaddingSize 函数**

将第 63-78 行：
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
改为：
```cpp
aclError GetAlignedAndPaddingSize(const size_t size, const bool isPadding, size_t &alignedSize)
{
  const int64_t padding_size = GetPaddingSizeFromSocSpec();
  const size_t max_append = DATA_MEMORY_ALIGN_SIZE + static_cast<size_t>(padding_size);

  // check overflow
  if ((size + max_append) < size) {
    ACL_LOG_INNER_ERROR("[Check][Size]size too large: %zu", size);
    return ACL_ERROR_INVALID_PARAM;
  }

  // align size to multiple of 32 and padding_size if needed
  const size_t appendSize = isPadding ? DATA_MEMORY_ALIGN_SIZE + static_cast<size_t>(padding_size) : DATA_MEMORY_ALIGN_SIZE;
  alignedSize = (size + appendSize - 1UL) / DATA_MEMORY_ALIGN_SIZE * DATA_MEMORY_ALIGN_SIZE;
  return ACL_SUCCESS;
}
```

- [ ] **步骤 5：添加必要的头文件**

在第 18 行 `<mutex>` 后添加：
```cpp
#include <cerrno>
#include <cinttypes>
```

- [ ] **步骤 6：编译验证**

运行：
```bash
source /home/hua/Ascend/cann/set_env.sh && bash build.sh
```
预期：编译成功，无错误

- [ ] **步骤 7：Commit**

```bash
git add api/acl/acl_op_executor/single_op/executor/stream_executor.cpp
git commit -m "refactor: unify QueryPaddingSizeFromSocSpec in stream_executor

- Change parameter type from size_t to int64_t
- Use strtoll instead of strtoull for parsing
- Check negative value after conversion
- Add <cerrno> and <cinttypes> headers

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## 任务 2：修改 shape_utils.cc

**文件：**
- 修改：`graph_metadef/exe_graph/lowering/shape_utils.cc:21-83`

- [ ] **步骤 1：修改 g_cached_padding_size 类型**

将第 22 行：
```cpp
static uint64_t g_cached_padding_size = 32UL;
```
改为：
```cpp
static int64_t g_cached_padding_size = 32;
```

- [ ] **步骤 2：修改 QueryPaddingSizeFromSocSpec 函数签名和实现**

将第 24-45 行：
```cpp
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
```
改为：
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

- [ ] **步骤 3：修改 GetPaddingSizeFromSocSpec 返回类型**

将第 47-56 行：
```cpp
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
改为：
```cpp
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

- [ ] **步骤 4：修改 CalcAlignedSizeByShape 函数中的调用**

将第 80-81 行：
```cpp
  const uint64_t padding_size = GetPaddingSizeFromSocSpec();
  ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + padding_size;
```
改为：
```cpp
  const int64_t padding_size = GetPaddingSizeFromSocSpec();
  ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + static_cast<uint64_t>(padding_size);
```

- [ ] **步骤 5：添加必要的头文件**

在第 12 行 `<mutex>` 后添加：
```cpp
#include <cerrno>
#include <cinttypes>
```

- [ ] **步骤 6：编译验证**

运行：
```bash
source /home/hua/Ascend/cann/set_env.sh && bash build.sh
```
预期：编译成功，无错误

- [ ] **步骤 7：Commit**

```bash
git add graph_metadef/exe_graph/lowering/shape_utils.cc
git commit -m "refactor: unify QueryPaddingSizeFromSocSpec in shape_utils

- Change parameter type from uint64_t to int64_t
- Use strtoll instead of strtoull for parsing
- Check negative value after conversion
- Add <cerrno> and <cinttypes> headers

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## 任务 3：最终验证

- [ ] **步骤 1：完整编译**

运行：
```bash
source /home/hua/Ascend/cann/set_env.sh && bash build.sh
```
预期：编译成功，无错误

- [ ] **步骤 2：查看修改汇总**

运行：
```bash
git log --oneline -3
git diff HEAD~2 --stat
```

- [ ] **步骤 3：确认核心逻辑一致性**

运行：
```bash
grep -A 20 "QueryPaddingSizeFromSocSpec" api/acl/acl_op_executor/single_op/executor/stream_executor.cpp graph_metadef/exe_graph/lowering/shape_utils.cc graph_metadef/graph/utils/tensor_utils.cc compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc | grep -E "(int64_t|strtoll|padding_size <)"
```
预期：所有 6 个文件都使用 `int64_t` 参数类型、`strtoll` 解析、`padding_size < 0` 检查

---

## 完成标准

1. 两个文件编译成功
2. 所有 6 个模块的 `QueryPaddingSizeFromSocSpec` 核心逻辑一致
3. 所有 commits 已创建
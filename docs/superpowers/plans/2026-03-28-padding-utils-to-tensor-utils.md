# 重构 padding_size 到 tensor_utils 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 将 GetPaddingSize() 函数从独立的 padding_utils.h/cc 整合到现有的 tensor_utils.h/cc 中，简化代码结构。

**架构：** 删除独立的 padding_utils 文件，将常量和函数声明添加到 tensor_utils.h，实现添加到 tensor_utils.cc，测试添加到 tensor_ut.cc。

**技术栈：** C++、gtest、rtGetSocSpec runtime API

---

## 文件变更清单

| 操作 | 文件路径 |
|------|----------|
| 删除 | `inc/graph_metadef/graph/utils/padding_utils.h` |
| 删除 | `graph_metadef/graph/utils/padding_utils.cc` |
| 删除 | `tests/graph_metadef/ut/graph/testcase/padding_utils_unittest.cc` |
| 修改 | `inc/graph_metadef/graph/utils/tensor_utils.h` |
| 修改 | `graph_metadef/graph/utils/tensor_utils.cc` |
| 修改 | `graph_metadef/graph/CMakeLists.txt` |
| 修改 | `tests/graph_metadef/ut/graph/testcase/tensor_ut.cc` |
| 修改 | `graph_metadef/exe_graph/lowering/shape_utils.cc` |
| 修改 | `runtime/v1/hybrid/common/npu_memory_allocator.cc` |
| 修改 | `runtime/v1/hybrid/model/infer/node_shape_infer.cc` |
| 修改 | `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` |
| 修改 | `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` |

---

### 任务 1：回滚独立文件并修改 tensor_utils.h

**文件：**
- 删除：`inc/graph_metadef/graph/utils/padding_utils.h`
- 删除：`graph_metadef/graph/utils/padding_utils.cc`
- 删除：`tests/graph_metadef/ut/graph/testcase/padding_utils_unittest.cc`
- 修改：`inc/graph_metadef/graph/utils/tensor_utils.h`
- 修改：`graph_metadef/graph/CMakeLists.txt`

- [ ] **步骤 1：删除独立的 padding_utils 文件**

```bash
rm -f inc/graph_metadef/graph/utils/padding_utils.h
rm -f graph_metadef/graph/utils/padding_utils.cc
rm -f tests/graph_metadef/ut/graph/testcase/padding_utils_unittest.cc
```

- [ ] **步骤 2：从 CMakeLists.txt 移除 padding_utils.cc**

编辑 `graph_metadef/graph/CMakeLists.txt`，找到并删除这一行：

```
"utils/padding_utils.cc"
```

- [ ] **步骤 3：在 tensor_utils.h 添加常量和函数声明**

在 `inc/graph_metadef/graph/utils/tensor_utils.h` 的 `namespace ge {` 开头处（第20行之后），添加常量定义和函数声明：

```cpp
namespace ge {

// SoC specification query key constants for padding
constexpr const char *kSocSpecModuleAICore = "AICoreSpec";
constexpr const char *kSocSpecKeyPaddingSize = "padding_size";

// Default alignment values
constexpr int64_t kDefaultPaddingSize = 32;
constexpr int64_t kDataMemAlignSize = 32;

/**
 * @brief Get the padding size for memory allocation.
 *
 * This function queries the SoC specification to get the actual padding size.
 * If the query fails, it returns the default padding size (32 bytes).
 * The result is cached for subsequent calls.
 *
 * @return The padding size in bytes.
 */
int64_t GetPaddingSize();

class TensorUtils {
```

---

### 任务 2：修改 tensor_utils.cc 添加实现

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_utils.cc`

- [ ] **步骤 1：移除对 padding_utils.h 的 include 并添加 runtime 头文件**

编辑 `graph_metadef/graph/utils/tensor_utils.cc`：
- 删除第12行：`#include "graph/utils/padding_utils.h"`
- 添加必要的 include（如果不存在）：

确保文件开头有这些 include：

```cpp
#include "graph/utils/tensor_utils.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include "framework/common/debug/ge_log.h"
#include "graph/utils/type_utils.h"
#include "mmpa/mmpa_api.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "base/err_msg.h"
#include "common/checker.h"
#include "runtime/rt_external.h"
```

- [ ] **步骤 2：在匿名命名空间内添加 QueryPaddingSizeFromSocSpec 函数**

在 `namespace {` 内（第29行之后，kShapeRangeSample 定义之后），添加：

```cpp
namespace {

// ... existing constants ...

const char_t *const kShapeRangeInvalid = "The format of the shape range is invalid";
const char_t *const kShapeRangeSample = "\"[1~20,3,3~6,-1]\"";

bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec(kSocSpecModuleAICore, kSocSpecKeyPaddingSize,
                                      padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, module=%s, key=%s, ret=0x%X",
           kSocSpecModuleAICore, kSocSpecKeyPaddingSize, ret);
    return false;
  }

  GELOGI("[Query][PaddingSize] rtGetSocSpec success, module=%s, key=%s, value=%s",
         kSocSpecModuleAICore, kSocSpecKeyPaddingSize, padding_size_str);

  // Check for negative value
  if (padding_size_str[0] == '-') {
    GELOGW("[Parse][PaddingSize] Got negative value: %s", padding_size_str);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Parse][PaddingSize] Invalid value string: %s", padding_size_str);
    return false;
  }

  GELOGI("[Query][PaddingSize] Parsed padding_size=%" PRId64, padding_size);
  return true;
}

}  // namespace
```

- [ ] **步骤 3：在匿名命名空间外添加 GetPaddingSize 函数实现**

在 `}  // namespace` 之后，`TensorUtils` 类方法之前，添加：

```cpp
}  // namespace

int64_t GetPaddingSize() {
  static std::once_flag g_padding_size_flag;
  static int64_t g_cached_padding_size = 0;

  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = kDefaultPaddingSize;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      GELOGW("[Query][PaddingSize] Use default value: %" PRId64, kDefaultPaddingSize);
      padding_size = kDefaultPaddingSize;
    }
    g_cached_padding_size = padding_size;
    GELOGI("[Query][PaddingSize] Final cached padding_size=%" PRId64, g_cached_padding_size);
  });
  return g_cached_padding_size;
}

static bool CheckMultiplyOverflowInt64(const int64_t &a, const int64_t &b) {
```

---

### 任务 3：更新调用文件的 include

**文件：**
- 修改：`graph_metadef/exe_graph/lowering/shape_utils.cc`
- 修改：`runtime/v1/hybrid/common/npu_memory_allocator.cc`
- 修改：`runtime/v1/hybrid/model/infer/node_shape_infer.cc`
- 修改：`api/acl/acl_op_executor/single_op/executor/stream_executor.cpp`
- 修改：`compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`

- [ ] **步骤 1：更新 shape_utils.cc**

编辑 `graph_metadef/exe_graph/lowering/shape_utils.cc`：
- 删除：`#include "graph/utils/padding_utils.h"`
- 函数调用 `ge::GetPaddingSize()` 无需修改（tensor_utils.h 已被其他头文件间接包含）

- [ ] **步骤 2：更新 npu_memory_allocator.cc**

编辑 `runtime/v1/hybrid/common/npu_memory_allocator.cc`：
- 删除：`#include "graph/utils/padding_utils.h"`
- 函数调用 `ge::GetPaddingSize()` 无需修改

- [ ] **步骤 3：更新 node_shape_infer.cc**

编辑 `runtime/v1/hybrid/model/infer/node_shape_infer.cc`：
- 删除：`#include "graph/utils/padding_utils.h"`
- 函数调用 `GetPaddingSize()` 无需修改

- [ ] **步骤 4：更新 stream_executor.cpp**

编辑 `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp`：
- 删除：`#include "graph/utils/padding_utils.h"`
- 函数调用 `ge::GetPaddingSize()` 无需修改

- [ ] **步骤 5：更新 ge_local_ops_kernel_builder.cc**

编辑 `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`：
- 删除：`#include "graph/utils/padding_utils.h"`
- 函数调用 `GetPaddingSize()` 无需修改

---

### 任务 4：添加单元测试到 tensor_ut.cc

**文件：**
- 修改：`tests/graph_metadef/ut/graph/testcase/tensor_ut.cc`

- [ ] **步骤 1：在 tensor_ut.cc 文件末尾添加 GetPaddingSize 测试**

在 `}  // namespace ge` 之前添加：

```cpp
TEST_F(TensorUT, GetPaddingSize_ReturnsValidValue) {
  const int64_t padding_size = GetPaddingSize();
  EXPECT_GE(padding_size, 0);
  EXPECT_LE(padding_size, 1024);  // reasonable upper limit
}

TEST_F(TensorUT, GetPaddingSize_ReturnsCachedValue) {
  const int64_t first = GetPaddingSize();
  const int64_t second = GetPaddingSize();
  EXPECT_EQ(first, second);
}

TEST_F(TensorUT, PaddingConstants_Valid) {
  EXPECT_STREQ(kSocSpecModuleAICore, "AICoreSpec");
  EXPECT_STREQ(kSocSpecKeyPaddingSize, "padding_size");
  EXPECT_EQ(kDefaultPaddingSize, 32);
  EXPECT_EQ(kDataMemAlignSize, 32);
}
```

---

### 任务 5：编译验证

- [ ] **步骤 1：执行编译**

```bash
bash build.sh --cann_3rd_lib_path=/home/developer/Ascend/3rd
```

预期：编译成功，无错误。

- [ ] **步骤 2：Commit 变更**

```bash
git add -A
git commit -m "$(cat <<'EOF'
Refactor: integrate GetPaddingSize into tensor_utils

- Remove standalone padding_utils.h/cc files
- Add GetPaddingSize() and constants to tensor_utils.h/cc
- Add UT tests to tensor_ut.cc
- Update include directives in caller files

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
EOF
)"
```

---

## 自检清单

- [x] 规格覆盖度：每个需求都有对应任务
- [x] 无占位符：所有步骤都有具体代码
- [x] 类型一致性：函数签名在各文件中一致
# TensorUtils::GetTensorMemorySizeInBytes 适配 A5 版本内存对齐规则 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 通过 `rtGetSocSpec` 动态查询平台的 `padding_size`，使 `GetTensorMemorySizeInBytes` 支持不同平台的内存对齐规则。

**架构：** 在 `tensor_utils.cc` 中新增 `GetPaddingSizeFromSocSpec` 辅助函数，修改 `GetTensorMemorySizeInBytes` 使用动态查询的 `padding_size` 进行对齐计算。

**技术栈：** C++、gtest、rtGetSocSpec 运行时接口

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `graph_metadef/graph/utils/tensor_utils.cc` | 核心实现：新增辅助函数，修改对齐逻辑 |
| `tests/graph_metadef/ut/graph/testcase/tensor_utils_unittest.cc` | 单元测试：验证 padding_size 不同场景 |

---

### 任务 1：添加 GetPaddingSizeFromSocSpec 辅助函数

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_utils.cc:10-42`

- [ ] **步骤 1：添加头文件引用**

在 `#include "common/checker.h"` 后添加：

```cpp
#include "runtime/rt.h"
```

- [ ] **步骤 2：添加辅助函数到匿名命名空间**

在匿名命名空间中 `kShapeRangeSample` 定义之后、`CheckMultiplyOverflowInt64` 之前添加：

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

- [ ] **步骤 3：编译验证**

运行：`ninja -C out tensor_utils.cc.o` 或相应的编译命令
预期：编译通过，无错误

---

### 任务 2：修改 GetTensorMemorySizeInBytes 函数

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_utils.cc:294-308`

- [ ] **步骤 1：替换函数实现**

将原 `GetTensorMemorySizeInBytes` 函数替换为：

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

- [ ] **步骤 2：删除不再使用的常量**

删除匿名命名空间中的 `const int64_t kNum2 = 2;`，因为不再需要。

- [ ] **步骤 3：编译验证**

运行：`ninja -C out` 或相应的全量编译命令
预期：编译通过，无错误

- [ ] **步骤 4：运行现有测试**

运行：`ctest -R tensor_utils_unittest`
预期：现有测试全部通过

- [ ] **步骤 5：Commit 实现变更**

```bash
git add graph_metadef/graph/utils/tensor_utils.cc
git commit -m "feat(tensor_utils): adapt memory alignment for A5 platform

Query padding_size from rtGetSocSpec to support different platform
requirements:
- Legacy platforms: padding_size=32 (32-align + 32)
- A5 platform: padding_size=0 (32-align only)

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### 任务 3：添加单元测试

**文件：**
- 修改：`tests/graph_metadef/ut/graph/testcase/tensor_utils_unittest.cc`

- [ ] **步骤 1：添加测试头文件引用**

在现有 include 后添加（如果需要 mock rtGetSocSpec）：

```cpp
#include <gmock/gmock.h>
```

- [ ] **步骤 2：添加 rtGetSocSpec mock 测试**

在文件末尾 `}  // namespace ge` 之前添加：

```cpp
// Mock rtGetSocSpec for unit testing
static rtError_t g_mockRtGetSocSpecResult = RT_ERROR_NONE;
static const char* g_mockPaddingSizeValue = "32";

extern "C" {
rtError_t rtGetSocSpec(const char* label, const char* key, char* val, uint32_t maxLen) {
  if (g_mockRtGetSocSpecResult != RT_ERROR_NONE) {
    return g_mockRtGetSocSpecResult;
  }
  if (strcmp(key, "padding_size") == 0) {
    snprintf(val, maxLen, "%s", g_mockPaddingSizeValue);
    return RT_ERROR_NONE;
  }
  return RT_ERROR_INVALID_VALUE;
}
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_PaddingSize32) {
  g_mockRtGetSocSpecResult = RT_ERROR_NONE;
  g_mockPaddingSizeValue = "32";

  GeTensorDesc tensorDesc(GeShape({2, 3, 4, 5}), FORMAT_NCHW, DT_FLOAT);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // 2*3*4*5*4 = 480 bytes, 32-align + 32 = 512
  EXPECT_EQ(size, 512);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_PaddingSize0) {
  g_mockRtGetSocSpecResult = RT_ERROR_NONE;
  g_mockPaddingSizeValue = "0";

  GeTensorDesc tensorDesc(GeShape({2, 3, 4, 5}), FORMAT_NCHW, DT_FLOAT);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // 2*3*4*5*4 = 480 bytes, 32-align only = 480 (already aligned)
  EXPECT_EQ(size, 480);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_PaddingSize16) {
  g_mockRtGetSocSpecResult = RT_ERROR_NONE;
  g_mockPaddingSizeValue = "16";

  GeTensorDesc tensorDesc(GeShape({2, 3, 4, 5}), FORMAT_NCHW, DT_FLOAT);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // 2*3*4*5*4 = 480 bytes, 32-align + 16 = 512
  EXPECT_EQ(size, 512);
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_RtGetSocSpecFailed) {
  g_mockRtGetSocSpecResult = RT_ERROR_INVALID_VALUE;

  GeTensorDesc tensorDesc(GeShape({2, 3, 4, 5}), FORMAT_NCHW, DT_FLOAT);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_FAILED);

  g_mockRtGetSocSpecResult = RT_ERROR_NONE;  // Reset
}

TEST_F(ge_test_tensor_utils, GetTensorMemorySizeInBytes_Size0) {
  g_mockRtGetSocSpecResult = RT_ERROR_NONE;
  g_mockPaddingSizeValue = "32";

  GeTensorDesc tensorDesc(GeShape({0}), FORMAT_ND, DT_FLOAT);
  int64_t size = 0;
  graphStatus ret = TensorUtils::GetTensorMemorySizeInBytes(tensorDesc, size);
  EXPECT_EQ(ret, GRAPH_SUCCESS);
  // size=0, 32-align + 32 = 64
  EXPECT_EQ(size, 64);
}
```

- [ ] **步骤 3：运行测试验证**

运行：`ctest -R tensor_utils_unittest -V`
预期：所有测试通过，包括新增的测试用例

- [ ] **步骤 4：Commit 测试变更**

```bash
git add tests/graph_metadef/ut/graph/testcase/tensor_utils_unittest.cc
git commit -m "test(tensor_utils): add unit tests for padding_size adaptation

Add test cases:
- padding_size=32 (legacy platform)
- padding_size=0 (A5 platform)
- padding_size=16 (Ascend035B)
- rtGetSocSpec failure handling
- size=0 boundary case

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## 完成检查清单

- [ ] 头文件 `runtime/rt.h` 已添加
- [ ] `GetPaddingSizeFromSocSpec` 辅助函数已添加
- [ ] `GetTensorMemorySizeInBytes` 已修改使用动态 padding_size
- [ ] 无用常量 `kNum2` 已删除
- [ ] 编译通过
- [ ] 现有测试通过
- [ ] 新增测试通过
- [ ] Commit 已完成
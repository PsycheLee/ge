# 最小移动方案：解除 graph_base 对 runtime 依赖

## 背景

### 问题描述

`graph_metadef/graph/utils/tensor_utils.cc` 中的 `GetTensorMemorySizeInBytes` 函数依赖 `GetPaddingSize()`，后者调用 `rtGetSocSpec` runtime API。这导致 `graph_base.so` 新增了对 `runtime` 的依赖，违反了检视意见"不要给 graph_base 增加新依赖"的要求。

### 关键发现

`ge_common_base` 已经依赖 `graph_base`（base/CMakeLists.txt 第307行），因此：
- 移动到 `ge_common_base` 的函数可以调用保留在 `graph_base` 中的函数
- 只需移动**依赖 runtime 的函数**，其他函数可保留原位置

### 设计目标

采用**最小移动方案**，只移动 3 个函数，彻底解除 `graph_base` 对 `runtime` 的依赖。

---

## 方案对比

| 对比项 | 方案 A（全量移动） | 方案 B（最小移动） |
|--------|-------------------|-------------------|
| 移动函数数量 | 11个函数+常量 | **3个函数** |
| 修改文件数量 | 较多 | **较少** |
| 风险 | 中 | **低** |
| 代码集中度 | 高 | 中 |
| 解除 graph_base→runtime 依赖 | ✅ | ✅ |

**推荐方案 B**：移动量小，风险低，同样能达到解除依赖的目标。

---

## 依赖链分析

### GetTensorMemorySizeInBytes 依赖链

```
GetTensorMemorySizeInBytes ← 需要移动（依赖 GetPaddingSize）
│
├── GetTensorSizeInBytes ← 保留在 graph_base（不依赖 runtime）
│   ├── CalcTensorMemSizeForNoTiling ← 保留
│   │   └── GetMaxShapeDimsFromNoTilingTensor ← 保留
│   └── CalcTensorMemSize ← 保留
│       └── CalcTensorElementCnt ← 保留
│           ├── CalcElementCntByDims ← 保留
│           └── CalcElementCntOfFixedDims ← 保留
│
├── GetPaddingSize ← 需要移动（调用 rtGetSocSpec）
│   └── QueryPaddingSizeFromSocSpec ← 需要移动（调用 rtGetSocSpec）
│       └── rtGetSocSpec ← runtime API
│
└── kDataMemAlignSize ← 常量，保留在 graph_base
```

### 调用关系可行性

```
ge_common_base 链接 graph_base ✅
       │
       └── 可调用 TensorUtils::GetTensorSizeInBytes() 等保留函数 ✅
```

---

## 设计方案

### 文件位置规划

| 类型 | 新位置 |
|------|--------|
| 头文件 | `base/common/tensor_size_utils/tensor_size_utils.h` |
| 实现文件 | `base/common/tensor_size_utils/tensor_size_utils.cc` |

### 需要移动的函数（共3个）

| # | 函数名 | 类型 | 说明 |
|---|--------|------|------|
| 1 | `GetPaddingSize()` | 全局函数 | 查询 SoC padding_size，调用 rtGetSocSpec |
| 2 | `QueryPaddingSizeFromSocSpec()` | static 函数 | rtGetSocSpec 的封装 |
| 3 | `GetTensorMemorySizeInBytes()` | 新类静态方法 | 带对齐的内存大小计算 |

### 需要移动的常量（共4个）

| # | 常量名 | 值 | 说明 |
|---|--------|---|------|
| 1 | `kSocSpecModuleAICore` | `"AICoreSpec"` | SoC 查询模块名 |
| 2 | `kSocSpecKeyPaddingSize` | `"padding_size"` | SoC 查询键名 |
| 3 | `kDefaultPaddingSize` | `32` | 默认 padding 值 |
| 4 | `kDataMemAlignSize` | `32` | 内存对齐大小 |

### 保留在原位置的函数

以下函数保留在 `graph_metadef/graph/utils/tensor_utils.h/cc`：

- `GetTensorSizeInBytes()` — 被 `GetTensorMemorySizeInBytes` 调用
- `CalcTensorMemSize()` — 基础内存计算
- `CalcTensorMemSizeForNoTiling()` — no-tiling 场景
- `CalcTensorElementCnt()` 及所有静态辅助函数
- `TensorUtils` 类的其他所有方法

---

## 头文件设计

### 新头文件 base/common/tensor_size_utils/tensor_size_utils.h

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ...
 */

#ifndef BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_
#define BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_

#include "graph/ge_error_codes.h"
#include "graph/ge_tensor.h"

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
 * Queries SoC specification to get actual padding size.
 * Returns default value (32) if query fails.
 * Result is cached for subsequent calls.
 *
 * @return The padding size in bytes.
 */
int64_t GetPaddingSize();

/**
 * @brief Tensor memory size utilities that depend on runtime.
 */
class TensorSizeUtils {
 public:
  /**
   * @brief Calculate tensor memory size with alignment and padding.
   *
   * This function calls GetTensorSizeInBytes from graph_base,
   * then adds alignment and platform-specific padding.
   *
   * @param desc_temp Tensor descriptor
   * @param size_temp Output memory size in bytes (with alignment)
   * @return GRAPH_SUCCESS or GRAPH_FAILED
   */
  static graphStatus GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
};

}  // namespace ge

#endif  // BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_
```

### 新实现文件 base/common/tensor_size_utils/tensor_size_utils.cc

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ...
 */

#include "common/tensor_size_utils/tensor_size_utils.h"

#include <cerrno>
#include <cstdlib>
#include <mutex>

#include "framework/common/debug/ge_log.h"
#include "graph/utils/tensor_utils.h"
#include "runtime/rt_external.h"

namespace ge {
namespace {

bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec(kSocSpecModuleAICore, kSocSpecKeyPaddingSize,
                                      padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, label=%s, key=%s, ret=0x%X",
           kSocSpecModuleAICore, kSocSpecKeyPaddingSize, ret);
    return false;
  }

  GELOGI("[Query][PaddingSize] rtGetSocSpec success, label=%s, key=%s, value=%s",
         kSocSpecModuleAICore, kSocSpecKeyPaddingSize, padding_size_str);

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

graphStatus TensorSizeUtils::GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp) {
  // 调用 graph_base 中的函数
  const graphStatus graph_status = TensorUtils::GetTensorSizeInBytes(desc_temp, size_temp);
  if (graph_status != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  // 调用同模块的 GetPaddingSize
  const int64_t padding_size = GetPaddingSize();
  const int64_t append_size = kDataMemAlignSize + padding_size;
  if (size_temp > (std::numeric_limits<int64_t>::max() - append_size)) {
    GELOGW("[Util][CalcBytesSize] Mem size %" PRId64 " after alignment is bigger than INT64_MAX", size_temp);
  } else {
    size_temp = ((size_temp + append_size - 1) / kDataMemAlignSize) * kDataMemAlignSize;
  }
  return GRAPH_SUCCESS;
}

}  // namespace ge
```

---

## 原文件变更

### graph_metadef/graph/utils/tensor_utils.h

**删除内容：**

```cpp
// 删除以下常量（已移动到新位置）
constexpr const char *kSocSpecModuleAICore = "AICoreSpec";
constexpr const char *kSocSpecKeyPaddingSize = "padding_size";
constexpr int64_t kDefaultPaddingSize = 32;
constexpr int64_t kDataMemAlignSize = 32;

// 删除以下函数声明（已移动到新位置）
int64_t GetPaddingSize();
static graphStatus GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
```

**保留内容：**

```cpp
class TensorUtils {
  // 保留以下方法
  static graphStatus GetTensorSizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
  static graphStatus CalcTensorMemSize(const GeShape &shape, const Format format,
                                       const DataType data_type, int64_t &mem_size);
  static graphStatus CalcTensorMemSizeForNoTiling(const GeTensorDesc &tensor, const Format format,
                                                   const DataType data_type, int64_t &mem_size);
  // ... 其他保留方法
};
```

### graph_metadef/graph/utils/tensor_utils.cc

**删除内容：**
- `QueryPaddingSizeFromSocSpec()` 函数实现
- `GetPaddingSize()` 函数实现
- `TensorUtils::GetTensorMemorySizeInBytes()` 函数实现

**保留内容：**
- `TensorUtils::GetTensorSizeInBytes()` 及其依赖的所有静态函数
- `TensorUtils::CalcTensorMemSize()` 等
- 所有其他 TensorUtils 方法

---

## 构建系统变更

### base/CMakeLists.txt

在 `SRC_BASE_LIST` 中添加新源文件：

```cmake
set(SRC_BASE_LIST
    ...
    "common/tensor_size_utils/tensor_size_utils.cc"  # 新增
    ...
)
```

### graph_metadef/graph/CMakeLists.txt

**移除 runtime 链接：**

```cmake
target_link_libraries(graph_base
    PRIVATE
        ...
        # 删除 runtime 链接 ← 解除依赖
        ...
)
```

**同时移除 runtime 头文件依赖（如果有）：**

```cmake
# 删除以下 include 路径（如果存在）
# ${TOP_DIR}/runtime/include/external
```

### parser/parser/common/CMakeLists.txt

新增对 ge_common_base 的依赖：

```cmake
target_link_libraries(parser_common
    PRIVATE
        ...
        ge_common_base  # 新增
        ...
)
```

---

## 调用点修改清单

### 需要修改的调用文件（共15个）

每个文件需要：
1. 新增头文件引用 `#include "common/tensor_size_utils/tensor_size_utils.h"`
2. 修改函数调用 `TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

| # | 文件路径 |
|---|---------|
| 1 | compiler/graph/preprocess/graph_prepare.cc |
| 2 | compiler/graph/build/model_builder.cc |
| 3 | compiler/graph/build/model_data_info.cc |
| 4 | compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc |
| 5 | compiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_builder.cc |
| 6 | compiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_builder.cc |
| 7 | compiler/engines/custom_engine/custom_ops_kernel_builder.cc |
| 8 | parser/parser/common/data_op_parser.cc |
| 9 | runtime/v1/hybrid/executor/hybrid_model_executor.cc |
| 10 | runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc |
| 11 | runtime/v1/hybrid/model/hybrid_model_builder.cc |
| 12 | runtime/v1/graph/manager/memory_api.cc |
| 13 | runtime/v1/graph/load/model_manager/model_args_manager.cc |
| 14 | runtime/v1/single_op/task/op_task.cc |
| 15 | base/graph/build/memory/var_mem_assign_util.cc |

### GetPaddingSize 调用点修改

| # | 文件路径 | 修改内容 |
|---|---------|---------|
| 1 | runtime/v1/hybrid/common/npu_memory_allocator.cc | 新增头文件引用 |
| 2 | runtime/v1/hybrid/model/infer/node_shape_infer.cc | 新增头文件引用 |
| 3 | graph_metadef/exe_graph/lowering/shape_utils.cc | 新增头文件引用 |
| 4 | api/acl/acl_op_executor/single_op/executor/stream_executor.cpp | 新增头文件引用 |
| 5 | compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc | 新增头文件引用 |

---

## 单元测试变更

### 新建测试文件

`tests/base/ut/common/tensor_size_utils_unittest.cc`

```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
#include <gtest/gtest.h>

TEST(TensorSizeUtilsTest, GetPaddingSize_ReturnsValidValue) {
  const int64_t padding_size = GetPaddingSize();
  EXPECT_GE(padding_size, 0);
  EXPECT_LE(padding_size, 1024);  // 合理上限
}

TEST(TensorSizeUtilsTest, GetPaddingSize_ReturnsCachedValue) {
  const int64_t first = GetPaddingSize();
  const int64_t second = GetPaddingSize();
  EXPECT_EQ(first, second);
}

TEST(TensorSizeUtilsTest, GetTensorMemorySizeInBytes_ValidInput) {
  GeTensorDesc desc(GeShape({1, 3, 224, 224}), FORMAT_NCHW, DT_FLOAT);
  int64_t size = 0;
  EXPECT_EQ(TensorSizeUtils::GetTensorMemorySizeInBytes(desc, size), GRAPH_SUCCESS);
  EXPECT_GT(size, 0);
  // 验证对齐
  EXPECT_EQ(size % kDataMemAlignSize, 0);
}
```

### 修改现有测试文件

- `tests/graph_metadef/ut/graph/testcase/tensor_utils_unittest.cc`：删除 `GetTensorMemorySizeInBytes` 测试
- `tests/graph_metadef/ut/graph/testcase/tensor_ut.cc`：删除 `GetPaddingSize` 测试

---

## 依赖关系变更

### 变更前

```
graph_base ──────→ runtime ❌ (新增依赖)
     │
     └──→ GetTensorMemorySizeInBytes → GetPaddingSize → rtGetSocSpec
```

### 变更后

```
ge_common_base ──→ runtime ✅ (原有依赖)
     │
     ├──→ graph_base ✅ (原有依赖)
     │         │
     │         └──→ TensorUtils::GetTensorSizeInBytes
     │                   ↑
     │                   │ 调用
     │                   │
     └──→ TensorSizeUtils::GetTensorMemorySizeInBytes
                  │
                  └──→ GetPaddingSize → rtGetSocSpec

graph_base ──────→ (不依赖 runtime) ✅ 解除依赖
```

---

## 实施步骤

### 步骤顺序

1. **创建新文件**
   - 创建 `base/common/tensor_size_utils/tensor_size_utils.h`
   - 创建 `base/common/tensor_size_utils/tensor_size_utils.cc`

2. **修改构建系统**
   - `base/CMakeLists.txt` 添加新源文件
   - `parser/parser/common/CMakeLists.txt` 新增依赖
   - `graph_metadef/graph/CMakeLists.txt` 移除 runtime 链接

3. **修改原文件**
   - `graph_metadef/graph/utils/tensor_utils.h` 删除已移动内容
   - `graph_metadef/graph/utils/tensor_utils.cc` 删除已移动实现

4. **修改所有调用点**
   - 15个调用文件修改头文件引用和函数调用
   - 5个 GetPaddingSize 调用文件修改头文件引用

5. **单元测试**
   - 创建新测试文件
   - 修改现有测试文件

6. **编译验证**
   - 编译 ge_common_base
   - 编译 graph_base（验证不依赖 runtime）
   - 编译 parser_common
   - 编译所有调用模块

7. **单元测试验证**
   - 运行所有相关单元测试

---

## 验证检查点

| 检查项 | 验证方法 | 期望结果 |
|--------|---------|---------|
| graph_base 不依赖 runtime | `ldd libgraph_base.so` | 无 `libruntime.so` |
| ge_common_base 依赖 runtime | `ldd libge_common_base.so` | 有 `libruntime.so` |
| parser_common 依赖 ge_common_base | `ldd libparser_common.so` | 有 `libge_common_base.so` |
| 函数符号在新位置 | `nm libge_common_base.so` | 包含 `GetPaddingSize`、`GetTensorMemorySizeInBytes` |
| 函数符号在旧位置 | `nm libgraph_base.so` | 包含 `GetTensorSizeInBytes`，不包含 `GetPaddingSize` |
| 单元测试通过 | 运行测试 | 所有 PASS |

---

## 风险与缓解措施

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| 头文件路径变更导致编译失败 | 高 | 逐模块修改，先编译验证再继续 |
| ABI 兼容性问题 | 中 | 保持函数签名不变 |
| 循环依赖 | 低 | ge_common_base→graph_base 是单向依赖，无循环 |
| 测试覆盖不足 | 低 | 移动现有测试到新位置 |

---

## 检视意见解决情况

| 检视意见 | 状态 |
|---------|------|
| 1. `"AICoreSpec", "padding_size"` 用常量定义 | ✅ 已解决 |
| 2. rtGetSocSpec 交互日志需明确 | ✅ 已解决 |
| 3. 公共函数放公共位置 | ✅ 移动到 ge_common_base |
| 4. **不要给 graph_base 增加新依赖** | ✅ 解除 runtime 依赖 |
| 5. 缺少 UT 看护 | ✅ 新建测试文件 |

---

## 与方案 A 的差异总结

| 项目 | 方案 A（全量移动） | 方案 B（最小移动） |
|------|-------------------|-------------------|
| 移动函数数量 | 11个 | **3个** |
| 移动常量数量 | 7个 | **4个** |
| 原文件保留内容 | 较少 | **大部分保留** |
| 代码集中度 | 高 | 中 |
| 实施复杂度 | 中 | **低** |
| 风险 | 中 | **低** |

---

*文档状态：设计完成，待实施*
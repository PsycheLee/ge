# 切换方案：从方案C回滚并实施方案B

## 背景

### 当前状态

方案C已实现（commit `9b449c98`），将依赖runtime的函数移动到 `graph` 模块：

```
graph.so
├── tensor_size_utils.cc（新增）
│   ├── GetPaddingSize()
│   ├── QueryPaddingSizeFromSocSpec()
│   └── GetTensorMemorySizeInBytes()
└── 链接 runtime ✅

graph_base.so
├── tensor_utils.cc（删除了上述函数）
└── 不链接 runtime ✅

lowering.so、ge_common_base.so
└── 新增对 graph 的链接
```

### 目标状态

切换到方案B，将函数移动到公共模块 `ge_common_base`：

```
ge_common_base.so
├── tensor_size_utils/tensor_size_utils.cc（新增）
│   ├── GetPaddingSize()
│   ├── QueryPaddingSizeFromSocSpec()
│   └── GetTensorMemorySizeInBytes()
├── 链接 runtime ✅（原有依赖）
└── 链接 graph_base ✅（原有依赖）

graph_base.so
├── tensor_utils.cc（保留其他函数）
└── 不链接 runtime ✅

parser_common.so
└── 新增对 ge_common_base 的链接
```

### 切换原因

方案B架构更合理：依赖runtime的函数应放在公共模块 `ge_common_base`，而非 `graph`。

---

## 第一阶段：回滚方案C

### 需要回滚的commit

- `9b449c98`: Refactor: move runtime-dependent functions from graph_base to graph

### 回滚文件清单

| 文件 | 回滚操作 |
|------|---------|
| `graph_metadef/graph/utils/tensor_size_utils.cc` | **删除**（方案C新建） |
| `graph_metadef/graph/utils/tensor_utils.cc` | **恢复**三个函数实现 |
| `graph_metadef/graph/CMakeLists.txt` | **恢复**原始链接配置 |
| `base/CMakeLists.txt` | **移除** graph 依赖 |
| `graph_metadef/exe_graph/CMakeLists.txt` | **移除** graph 依赖 |

### 回滚后状态

回滚后恢复到方案C之前的状态（即 `d8216dce` 引入问题的状态）：

- `graph_base` 依赖 `runtime`（原始问题）
- `GetPaddingSize`、`QueryPaddingSizeFromSocSpec`、`GetTensorMemorySizeInBytes` 在 `tensor_utils.cc` 中
- `lowering`、`ge_common_base` 不依赖 `graph`

---

## 第二阶段：实施方案B

### 新建文件

#### 1. base/common/tensor_size_utils/tensor_size_utils.h

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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

#### 2. base/common/tensor_size_utils/tensor_size_utils.cc

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/tensor_size_utils/tensor_size_utils.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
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

### 修改文件

#### 1. base/CMakeLists.txt

在 `SRC_BASE_LIST` 中添加新源文件：

```cmake
set(SRC_BASE_LIST
    ...
    "common/tensor_size_utils/tensor_size_utils.cc"  # 新增
    ...
)
```

#### 2. graph_metadef/graph/utils/tensor_utils.h

**删除以下内容：**

```cpp
// 删除以下常量（已移动到新位置）
constexpr const char *kSocSpecModuleAICore = "AICoreSpec";
constexpr const char *kSocSpecKeyPaddingSize = "padding_size";
constexpr int64_t kDefaultPaddingSize = 32;
constexpr int64_t kDataMemAlignSize = 32;

// 删除以下函数声明（已移动到新位置）
int64_t GetPaddingSize();

// 在 TensorUtils 类中删除以下方法声明
static graphStatus GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
```

**保留其他所有内容。**

#### 3. graph_metadef/graph/utils/tensor_utils.cc

**删除以下内容：**

- `QueryPaddingSizeFromSocSpec()` 函数实现
- `GetPaddingSize()` 函数实现
- `TensorUtils::GetTensorMemorySizeInBytes()` 函数实现

**保留其他所有内容：**
- `TensorUtils::GetTensorSizeInBytes()` 及其依赖的所有静态函数
- `TensorUtils::CalcTensorMemSize()` 等
- 所有其他 TensorUtils 方法

#### 4. graph_metadef/graph/CMakeLists.txt

**移除 runtime 链接：**

```cmake
target_link_libraries(graph_base
    PRIVATE
        ...
        # 删除 runtime 和 ascend_hal_stub 链接
        ...
)
```

**移除 runtime 头文件路径：**

```cmake
target_include_directories(graph_base PRIVATE
    ...
    # 删除以下路径（如果存在）
    # ${ASCEND_INSTALL_PATH}/pkg_inc/runtime
    # ${ASCEND_INSTALL_PATH}/pkg_inc/profiling
    # ${ASCEND_INSTALL_PATH}/pkg_inc/toolchain
)
```

#### 5. parser/parser/common/CMakeLists.txt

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

### 调用点修改清单

#### GetTensorMemorySizeInBytes 调用点（共15个文件）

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

#### GetPaddingSize 调用点（共5个文件）

每个文件需要：
1. 新增头文件引用 `#include "common/tensor_size_utils/tensor_size_utils.h"`

| # | 文件路径 |
|---|---------|
| 1 | runtime/v1/hybrid/common/npu_memory_allocator.cc |
| 2 | runtime/v1/hybrid/model/infer/node_shape_infer.cc |
| 3 | graph_metadef/exe_graph/lowering/shape_utils.cc |
| 4 | api/acl/acl_op_executor/single_op/executor/stream_executor.cpp |
| 5 | compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc |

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

## UT Stub 变更

### tests/acl_ut/depends/ge/src/ge_stub.cpp

已添加的 `GetPaddingSize()` stub 需要保留，但需确保使用 `kDefaultPaddingSize` 常量：

```cpp
int64_t GetPaddingSize()
{
    return kDefaultPaddingSize;
}
```

---

## 依赖关系变更对比

### 方案C（当前状态）

```
                    runtime
                       ↑
                       │ 新增依赖
                       │
┌─────────────────────────────────────┐
│              graph.so               │
│  ┌─────────────────────────────┐    │
│  │    tensor_size_utils.cc     │    │
│  │  - GetPaddingSize()         │    │
│  │  - QueryPaddingSizeFrom...  │    │
│  │  - GetTensorMemorySize...   │    │
│  └─────────────────────────────┘    │
└─────────────────────────────────────┘
                       ↑
                       │ 新增链接（方案C）
                       │
┌─────────────────────────────────────┐
│          ge_common_base.so          │
└─────────────────────────────────────┘
```

### 方案B（目标状态）

```
                    runtime
                       ↑
                       │ 原有依赖
                       │
┌─────────────────────────────────────┐
│          ge_common_base.so          │
│  ┌─────────────────────────────┐    │
│  │  tensor_size_utils.cc       │    │
│  │  - GetPaddingSize()         │    │
│  │  - QueryPaddingSizeFrom...  │    │
│  │  - GetTensorMemorySize...   │    │
│  └─────────────────────────────┘    │
│                                     │
│  链接 graph_base ✅（原有）          │
└─────────────────────────────────────┘
                       ↑
                       │ 新增链接（方案B）
                       │
┌─────────────────────────────────────┐
│          parser_common.so           │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│            graph_base.so            │
│  不链接 runtime ✅                   │
└─────────────────────────────────────┘
```

---

## 实施步骤

### 步骤 1：回滚方案C

```bash
git revert 9b449c98 --no-commit
```

手动处理：
- 删除 `graph_metadef/graph/utils/tensor_size_utils.cc`
- 恢复 `graph_metadef/graph/utils/tensor_utils.cc` 中的三个函数
- 恢复 `graph_metadef/graph/CMakeLists.txt` 原始链接
- 移除 `base/CMakeLists.txt` 中的 graph 依赖
- 移除 `graph_metadef/exe_graph/CMakeLists.txt` 中的 graph 依赖

### 步骤 2：创建新文件

- 创建 `base/common/tensor_size_utils/tensor_size_utils.h`
- 创建 `base/common/tensor_size_utils/tensor_size_utils.cc`

### 步骤 3：修改构建系统

- `base/CMakeLists.txt` 添加新源文件
- `parser/parser/common/CMakeLists.txt` 新增 ge_common_base 依赖

### 步骤 4：修改原文件

- `graph_metadef/graph/utils/tensor_utils.h` 删除已移动内容
- `graph_metadef/graph/utils/tensor_utils.cc` 删除已移动实现
- `graph_metadef/graph/CMakeLists.txt` 移除 runtime 链接

### 步骤 5：修改所有调用点（20个文件）

- 15个 GetTensorMemorySizeInBytes 调用点
- 5个 GetPaddingSize 调用点

### 步骤 6：单元测试

- 创建 `tests/base/ut/common/tensor_size_utils_unittest.cc`
- 修改现有测试文件

### 步骤 7：编译验证

```bash
source /home/developer/Ascend/cann/set_env.sh && bash build.sh --cann_3rd_lib_path=/home/developer/Ascend/3rd

# 验证依赖关系
ldd libgraph_base.so | grep runtime  # 应该无输出
ldd libge_common_base.so | grep runtime  # 应该有输出
ldd libparser_common.so | grep ge_common_base  # 应该有输出
```

### 步骤 8：UT验证

```bash
bash tests/run_test.sh --ut=acl -cann_3rd_lib_path=/home/developer/Ascend/3rd/
```

---

## 验证检查点

| 检查项 | 验证方法 | 期望结果 |
|--------|---------|---------|
| graph_base 不依赖 runtime | `ldd libgraph_base.so` | 无 `libruntime.so` |
| ge_common_base 依赖 runtime | `ldd libge_common_base.so` | 有 `libruntime.so` |
| parser_common 依赖 ge_common_base | `ldd libparser_common.so` | 有 `libge_common_base.so` |
| 函数符号在新位置 | `nm libge_common_base.so` | 包含 `GetPaddingSize`、`GetTensorMemorySizeInBytes` |
| 函数符号不在 graph_base | `nm libgraph_base.so` | 不包含 `GetPaddingSize`、`GetTensorMemorySizeInBytes` |
| 头文件路径正确 | 编译测试 | 调用点编译通过 |
| 单元测试通过 | 运行测试 | 所有 PASS |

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

*文档状态：设计完成，待实施*
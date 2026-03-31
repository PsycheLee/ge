# 切换方案：从方案C回滚并实施方案B 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 从方案C（函数在graph模块）切换到方案B（函数在ge_common_base模块）

**架构：** 回滚方案C的改动，删除graph模块中的tensor_size_utils.cc，在ge_common_base模块创建新文件，修改20个调用点的头文件引用和函数调用方式。

**技术栈：** CMake, C++, runtime API (rtGetSocSpec)

---

## 文件结构

### 新建文件

| 文件 | 职责 |
|------|------|
| `base/common/tensor_size_utils/tensor_size_utils.h` | 头文件，声明GetPaddingSize()和TensorSizeUtils类 |
| `base/common/tensor_size_utils/tensor_size_utils.cc` | 实现文件，包含依赖runtime的三个函数 |

### 删除文件

| 文件 | 原因 |
|------|------|
| `graph_metadef/graph/utils/tensor_size_utils.cc` | 方案C创建，需删除 |

### 修改文件

| 文件 | 修改内容 |
|------|---------|
| `inc/graph_metadef/graph/utils/tensor_utils.h` | 删除4个常量和GetPaddingSize声明，删除GetTensorMemorySizeInBytes声明 |
| `graph_metadef/graph/utils/tensor_utils.cc` | 无需修改（方案C已删除相关函数） |
| `graph_metadef/graph/CMakeLists.txt` | 删除tensor_size_utils.cc，移除runtime链接 |
| `base/CMakeLists.txt` | 添加新源文件，移除graph依赖 |
| `graph_metadef/exe_graph/CMakeLists.txt` | 移除graph依赖 |
| `parser/parser/common/CMakeLists.txt` | 添加ge_common_base依赖 |
| 20个调用点文件 | 修改头文件引用和函数调用方式 |

---

### 任务 1：回滚方案C - 删除tensor_size_utils.cc

**文件：**
- 删除：`graph_metadef/graph/utils/tensor_size_utils.cc`

- [ ] **步骤 1：删除方案C创建的文件**

```bash
rm graph_metadef/graph/utils/tensor_size_utils.cc
```

- [ ] **步骤 2：从GRAPH_SOURCE_LIST中移除**

编辑 `graph_metadef/graph/CMakeLists.txt`，删除第133行的 `"utils/tensor_size_utils.cc"`：

```cmake
# 删除这一行
    "utils/tensor_size_utils.cc"
```

- [ ] **步骤 3：Commit**

```bash
git add graph_metadef/graph/utils/tensor_size_utils.cc graph_metadef/graph/CMakeLists.txt
git commit -m "Revert option C: remove tensor_size_utils.cc from graph module"
```

---

### 任务 2：回滚方案C - 修改graph模块CMakeLists

**文件：**
- 修改：`graph_metadef/graph/CMakeLists.txt`

- [ ] **步骤 1：移除runtime链接**

编辑 `graph_metadef/graph/CMakeLists.txt`，修改 `target_link_libraries(graph ...)` 部分（约第249-267行），删除 `runtime` 和 `ascend_hal_stub`：

**修改前：**
```cmake
target_link_libraries(graph
    PRIVATE
        intf_pub
        static_mmpa
        -Wl,--no-as-needed
        c_sec
        slog
        json
        platform
        metadef
        runtime
        ascend_hal_stub
        -Wl,--as-needed
        ascend_protobuf_shared_headers
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
    PUBLIC
        metadef_headers
)
```

**修改后：**
```cmake
target_link_libraries(graph
    PRIVATE
        intf_pub
        static_mmpa
        -Wl,--no-as-needed
        c_sec
        slog
        json
        platform
        metadef
        -Wl,--as-needed
        ascend_protobuf_shared_headers
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
    PUBLIC
        metadef_headers
)
```

- [ ] **步骤 2：移除runtime头文件路径**

编辑 `graph_metadef/graph/CMakeLists.txt`，修改 `target_include_directories(graph PRIVATE ...)` 部分（约第233-243行），删除runtime相关路径：

**修改前：**
```cmake
target_include_directories(graph PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
    ${AIR_CODE_DIR}/inc/graph_metadef
    ${ASCEND_INSTALL_PATH}/include/graph
    ${ASCEND_INSTALL_PATH}/include
    ${ASCEND_INSTALL_PATH}/pkg_inc/runtime
    ${ASCEND_INSTALL_PATH}/pkg_inc/profiling
    ${ASCEND_INSTALL_PATH}/pkg_inc/toolchain
)
```

**修改后：**
```cmake
target_include_directories(graph PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
    ${AIR_CODE_DIR}/inc/graph_metadef
    ${ASCEND_INSTALL_PATH}/include/graph
    ${ASCEND_INSTALL_PATH}/include
)
```

- [ ] **步骤 3：Commit**

```bash
git add graph_metadef/graph/CMakeLists.txt
git commit -m "Revert option C: remove runtime dependency from graph module"
```

---

### 任务 3：回滚方案C - 移除base和exe_graph对graph的依赖

**文件：**
- 修改：`base/CMakeLists.txt`
- 修改：`graph_metadef/exe_graph/CMakeLists.txt`

- [ ] **步骤 1：修改base/CMakeLists.txt**

编辑 `base/CMakeLists.txt`，找到 `target_link_libraries(ge_common_base ...)` 部分（约第295-326行），删除 `graph` 链接：

**修改前（第307-308行）：**
```cmake
        graph_base
        graph
```

**修改后：**
```cmake
        graph_base
```

- [ ] **步骤 2：修改graph_metadef/exe_graph/CMakeLists.txt**

编辑 `graph_metadef/exe_graph/CMakeLists.txt`，找到 `target_link_libraries(lowering ...)` 部分（约第68-73行），删除 `graph` 链接：

**修改前：**
```cmake
target_link_libraries(lowering PRIVATE
    ascend_protobuf
    graph_base
    graph
    register
)
```

**修改后：**
```cmake
target_link_libraries(lowering PRIVATE
    ascend_protobuf
    graph_base
    register
)
```

- [ ] **步骤 3：Commit**

```bash
git add base/CMakeLists.txt graph_metadef/exe_graph/CMakeLists.txt
git commit -m "Revert option C: remove graph dependency from ge_common_base and lowering"
```

---

### 任务 4：创建新目录和头文件

**文件：**
- 创建：`base/common/tensor_size_utils/tensor_size_utils.h`

- [ ] **步骤 1：创建目录**

```bash
mkdir -p base/common/tensor_size_utils
```

- [ ] **步骤 2：创建头文件**

创建 `base/common/tensor_size_utils/tensor_size_utils.h`：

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

- [ ] **步骤 3：Commit**

```bash
git add base/common/tensor_size_utils/tensor_size_utils.h
git commit -m "feat(tensor_size_utils): add header file for runtime-dependent functions"
```

---

### 任务 5：创建实现文件

**文件：**
- 创建：`base/common/tensor_size_utils/tensor_size_utils.cc`

- [ ] **步骤 1：创建实现文件**

创建 `base/common/tensor_size_utils/tensor_size_utils.cc`：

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

- [ ] **步骤 2：Commit**

```bash
git add base/common/tensor_size_utils/tensor_size_utils.cc
git commit -m "feat(tensor_size_utils): add implementation file with runtime-dependent functions"
```

---

### 任务 6：修改base/CMakeLists.txt添加新源文件

**文件：**
- 修改：`base/CMakeLists.txt`

- [ ] **步骤 1：添加新源文件到SRC_BASE_LIST**

编辑 `base/CMakeLists.txt`，在 `SRC_BASE_LIST` 中添加新文件（在第175行 `"common/error_registry/error_registry.cc"` 之前）：

**修改前（约第170-175行）：**
```cmake
    "common/helper/mobile/model.cc"
    "common/error_registry/error_registry.cc"
)
```

**修改后：**
```cmake
    "common/helper/mobile/model.cc"
    "common/tensor_size_utils/tensor_size_utils.cc"
    "common/error_registry/error_registry.cc"
)
```

- [ ] **步骤 2：Commit**

```bash
git add base/CMakeLists.txt
git commit -m "build: add tensor_size_utils.cc to ge_common_base"
```

---

### 任务 7：修改tensor_utils.h删除已移动内容

**文件：**
- 修改：`inc/graph_metadef/graph/utils/tensor_utils.h`

- [ ] **步骤 1：删除常量和GetPaddingSize声明**

编辑 `inc/graph_metadef/graph/utils/tensor_utils.h`，删除第22-39行：

**删除以下内容：**
```cpp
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
```

- [ ] **步骤 2：删除GetTensorMemorySizeInBytes声明**

编辑 `inc/graph_metadef/graph/utils/tensor_utils.h`，在 `TensorUtils` 类中删除第85行：

**删除：**
```cpp
  static ge::graphStatus GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
```

- [ ] **步骤 3：Commit**

```bash
git add inc/graph_metadef/graph/utils/tensor_utils.h
git commit -m "refactor(tensor_utils): remove moved functions from header"
```

---

### 任务 8：添加parser_common对ge_common_base的依赖

**文件：**
- 修改：`parser/parser/common/CMakeLists.txt`

- [ ] **步骤 1：查看parser_common的CMakeLists.txt**

运行：查看文件内容，找到 `target_link_libraries` 部分

- [ ] **步骤 2：添加ge_common_base依赖**

在 `target_link_libraries(parser_common ...)` 中添加 `ge_common_base`

- [ ] **步骤 3：Commit**

```bash
git add parser/parser/common/CMakeLists.txt
git commit -m "build: add ge_common_base dependency to parser_common"
```

---

### 任务 9：修改GetTensorMemorySizeInBytes调用点（第一批）

**文件：**
- 修改：`compiler/graph/preprocess/graph_prepare.cc`
- 修改：`compiler/graph/build/model_builder.cc`
- 修改：`compiler/graph/build/model_data_info.cc`
- 修改：`compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`
- 修改：`compiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_builder.cc`

- [ ] **步骤 1：修改compiler/graph/preprocess/graph_prepare.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 2：修改compiler/graph/build/model_builder.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 3：修改compiler/graph/build/model_data_info.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 4：修改compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 5：修改compiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_builder.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 6：Commit**

```bash
git add compiler/graph/preprocess/graph_prepare.cc \
        compiler/graph/build/model_builder.cc \
        compiler/graph/build/model_data_info.cc \
        compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc \
        compiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_builder.cc
git commit -m "refactor: update GetTensorMemorySizeInBytes calls to use TensorSizeUtils (batch 1)"
```

---

### 任务 10：修改GetTensorMemorySizeInBytes调用点（第二批）

**文件：**
- 修改：`compiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_builder.cc`
- 修改：`compiler/engines/custom_engine/custom_ops_kernel_builder.cc`
- 修改：`parser/parser/common/data_op_parser.cc`
- 修改：`runtime/v1/hybrid/executor/hybrid_model_executor.cc`
- 修改：`runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc`

- [ ] **步骤 1：修改compiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_builder.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 2：修改compiler/engines/custom_engine/custom_ops_kernel_builder.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 3：修改parser/parser/common/data_op_parser.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 4：修改runtime/v1/hybrid/executor/hybrid_model_executor.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 5：修改runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 6：Commit**

```bash
git add compiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_builder.cc \
        compiler/engines/custom_engine/custom_ops_kernel_builder.cc \
        parser/parser/common/data_op_parser.cc \
        runtime/v1/hybrid/executor/hybrid_model_executor.cc \
        runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc
git commit -m "refactor: update GetTensorMemorySizeInBytes calls to use TensorSizeUtils (batch 2)"
```

---

### 任务 11：修改GetTensorMemorySizeInBytes调用点（第三批）

**文件：**
- 修改：`runtime/v1/hybrid/model/hybrid_model_builder.cc`
- 修改：`runtime/v1/graph/manager/memory_api.cc`
- 修改：`runtime/v1/graph/load/model_manager/model_args_manager.cc`
- 修改：`runtime/v1/single_op/task/op_task.cc`
- 修改：`base/graph/build/memory/var_mem_assign_util.cc`

- [ ] **步骤 1：修改runtime/v1/hybrid/model/hybrid_model_builder.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 2：修改runtime/v1/graph/manager/memory_api.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 3：修改runtime/v1/graph/load/model_manager/model_args_manager.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 4：修改runtime/v1/single_op/task/op_task.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 5：修改base/graph/build/memory/var_mem_assign_util.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

修改函数调用：`TensorUtils::GetTensorMemorySizeInBytes` → `TensorSizeUtils::GetTensorMemorySizeInBytes`

- [ ] **步骤 6：Commit**

```bash
git add runtime/v1/hybrid/model/hybrid_model_builder.cc \
        runtime/v1/graph/manager/memory_api.cc \
        runtime/v1/graph/load/model_manager/model_args_manager.cc \
        runtime/v1/single_op/task/op_task.cc \
        base/graph/build/memory/var_mem_assign_util.cc
git commit -m "refactor: update GetTensorMemorySizeInBytes calls to use TensorSizeUtils (batch 3)"
```

---

### 任务 12：修改GetPaddingSize调用点

**文件：**
- 修改：`runtime/v1/hybrid/common/npu_memory_allocator.cc`
- 修改：`runtime/v1/hybrid/model/infer/node_shape_infer.cc`
- 修改：`graph_metadef/exe_graph/lowering/shape_utils.cc`
- 修改：`api/acl/acl_op_executor/single_op/executor/stream_executor.cpp`

注意：`compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` 已在任务9中修改。

- [ ] **步骤 1：修改runtime/v1/hybrid/common/npu_memory_allocator.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

- [ ] **步骤 2：修改runtime/v1/hybrid/model/infer/node_shape_infer.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

- [ ] **步骤 3：修改graph_metadef/exe_graph/lowering/shape_utils.cc**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

- [ ] **步骤 4：修改api/acl/acl_op_executor/single_op/executor/stream_executor.cpp**

添加头文件引用：
```cpp
#include "common/tensor_size_utils/tensor_size_utils.h"
```

- [ ] **步骤 5：Commit**

```bash
git add runtime/v1/hybrid/common/npu_memory_allocator.cc \
        runtime/v1/hybrid/model/infer/node_shape_infer.cc \
        graph_metadef/exe_graph/lowering/shape_utils.cc \
        api/acl/acl_op_executor/single_op/executor/stream_executor.cpp
git commit -m "refactor: update GetPaddingSize calls to use new header"
```

---

### 任务 13：更新UT Stub

**文件：**
- 修改：`tests/acl_ut/depends/ge/src/ge_stub.cpp`

- [ ] **步骤 1：确认GetPaddingSize stub已存在**

检查 `tests/acl_ut/depends/ge/src/ge_stub.cpp` 中是否已有 `GetPaddingSize` stub实现。如果已存在，无需修改。

- [ ] **步骤 2：确保使用kDefaultPaddingSize常量**

如果stub存在但未使用常量，修改为：
```cpp
int64_t GetPaddingSize()
{
    return kDefaultPaddingSize;
}
```

注意：由于常量已移动到新头文件，可能需要在stub文件中直接使用 `32` 或添加头文件引用。

- [ ] **步骤 3：Commit**

```bash
git add tests/acl_ut/depends/ge/src/ge_stub.cpp
git commit -m "test: update GetPaddingSize stub for option B"
```

---

### 任务 14：编译验证

- [ ] **步骤 1：运行完整编译**

```bash
source /home/developer/Ascend/cann/set_env.sh && bash build.sh --cann_3rd_lib_path=/home/developer/Ascend/3rd
```

预期：编译成功，无错误

- [ ] **步骤 2：验证依赖关系**

```bash
# 验证 graph_base 不依赖 runtime
ldd build/libgraph_base.so | grep runtime
# 预期：无输出

# 验证 ge_common_base 依赖 runtime
ldd build/libge_common_base.so | grep runtime
# 预期：有输出

# 验证 parser_common 依赖 ge_common_base（如果parser_common存在）
ldd build/libparser_common.so | grep ge_common_base
# 预期：有输出
```

- [ ] **步骤 3：验证符号位置**

```bash
# 验证 GetPaddingSize 和 GetTensorMemorySizeInBytes 在 ge_common_base 中
nm build/libge_common_base.so | grep -E "GetPaddingSize|GetTensorMemorySizeInBytes"
# 预期：有输出

# 验证这些符号不在 graph_base 中
nm build/libgraph_base.so | grep -E "GetPaddingSize|GetTensorMemorySizeInBytes"
# 预期：无输出
```

---

### 任务 15：运行UT验证

- [ ] **步骤 1：运行ACL UT**

```bash
bash tests/run_test.sh --ut=acl -cann_3rd_lib_path=/home/developer/Ascend/3rd/
```

预期：测试通过，无编译错误

- [ ] **步骤 2：Commit最终验证**

```bash
git add -A
git commit -m "test: verify option B implementation passes UT"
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

*文档状态：实现计划完成，待执行*
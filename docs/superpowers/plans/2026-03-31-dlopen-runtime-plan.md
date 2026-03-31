# 使用 dlopen 动态加载 runtime 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 解除 graph 对 runtime 的直接链接依赖，改用 mmDlopen 动态加载 libruntime.so

**架构：** 在 tensor_size_utils.cc 中使用 mmDlopen + mmDlsym 动态获取 rtGetSocSpec 函数指针，首次调用时懒加载，失败时使用默认值。移除 graph 对 runtime 的链接和头文件依赖。

**技术栈：** C++、CMake、mmDlopen（mmpa）

**编译验证命令：** `source /home/developer/Ascend/cann/set_env.sh && bash build.sh --cann_3rd_lib_path=/home/developer/Ascend/3rd`

---

## 文件结构

| 文件 | 职责 | 操作 |
|------|------|------|
| `graph_metadef/graph/utils/tensor_size_utils.cc` | 包含三个依赖 runtime 的函数实现，改用 dlopen | **修改** |
| `graph_metadef/graph/CMakeLists.txt` | graph 的构建配置，移除 runtime 链接 | **修改** |

---

## 任务 1：修改 tensor_size_utils.cc - 头文件和类型定义

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_size_utils.cc`

- [ ] **步骤 1：移除 runtime 头文件引用，添加新头文件**

将文件开头的头文件引用部分修改：

**原代码（第18-19行）：**
```cpp
#include "framework/common/debug/ge_log.h"
#include "runtime/rt_external.h"
```

**修改为：**
```cpp
#include "framework/common/debug/ge_log.h"
#include "mmpa/mmpa_api.h"
#include "graph_metadef/common/plugin/plugin_manager.h"
```

- [ ] **步骤 2：在匿名命名空间中添加 rtError_t 类型定义和函数指针类型**

在匿名命名空间开头（第22行 `namespace {` 之后）添加：

**在第23行之前插入：**
```cpp
// rtError_t 类型定义（来自 runtime，避免直接依赖 runtime 头文件）
typedef int32_t rtError_t;
constexpr rtError_t RT_ERROR_NONE = 0;

// rtGetSocSpec 函数指针类型
using RtGetSocSpecFunc = rtError_t (*)(const char*, const char*, char*, uint32_t);

```

---

## 任务 2：实现 GetRuntimeLibPath 函数

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_size_utils.cc`

- [ ] **步骤 1：在匿名命名空间中添加 GetRuntimeLibPath 函数**

在任务 1 添加的函数指针类型定义之后，`QueryPaddingSizeFromSocSpec` 函数之前添加：

```cpp
std::string GetRuntimeLibPath() {
  // GetModelPath() 返回当前库所在目录路径，例如 ${ASCEND_INSTALL_PATH}/lib64/
  std::string lib_dir = ge::GetModelPath();
  if (lib_dir.empty()) {
    GELOGW("[Runtime][Path] Failed to get lib directory path");
    return "";
  }
  return lib_dir + "libruntime.so";
}

```

- [ ] **步骤 2：验证函数位置正确**

确认 `GetRuntimeLibPath` 函数在匿名命名空间内，位于 `QueryPaddingSizeFromSocSpec` 函数之前。

---

## 任务 3：实现 GetRtGetSocSpecFunc 懒加载函数

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_size_utils.cc`

- [ ] **步骤 1：在 GetRuntimeLibPath 函数之后添加 GetRtGetSocSpecFunc 函数**

```cpp
RtGetSocSpecFunc GetRtGetSocSpecFunc() {
  static std::once_flag load_flag;
  static RtGetSocSpecFunc func = nullptr;
  static void* runtime_handle = nullptr;

  std::call_once(load_flag, []() {
    std::string runtime_path = GetRuntimeLibPath();
    if (runtime_path.empty()) {
      GELOGW("[Runtime][Load] Runtime lib path is empty");
      return;
    }

    GELOGI("[Runtime][Load] Loading runtime from: %s", runtime_path.c_str());
    runtime_handle = mmDlopen(runtime_path.c_str(), MMPA_RTLD_NOW);
    if (runtime_handle == nullptr) {
      const char_t* error = mmDlerror();
      GELOGW("[Runtime][Load] mmDlopen failed, path=%s, error=%s",
             runtime_path.c_str(), error ? error : "");
      return;
    }

    func = reinterpret_cast<RtGetSocSpecFunc>(mmDlsym(runtime_handle, "rtGetSocSpec"));
    if (func == nullptr) {
      const char_t* error = mmDlerror();
      GELOGW("[Runtime][Symbol] mmDlsym rtGetSocSpec failed, error=%s",
             error ? error : "");
      return;
    }

    GELOGI("[Runtime][Load] Successfully loaded rtGetSocSpec");
  });

  return func;
}

```

---

## 任务 4：修改 QueryPaddingSizeFromSocSpec 函数使用函数指针

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_size_utils.cc`

- [ ] **步骤 1：修改 QueryPaddingSizeFromSocSpec 函数开头**

**原代码：**
```cpp
bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec(kSocSpecModuleAICore, kSocSpecKeyPaddingSize,
                                      padding_size_str, kMaxValueLen);
```

**修改为：**
```cpp
bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  auto rt_get_soc_spec = GetRtGetSocSpecFunc();
  if (rt_get_soc_spec == nullptr) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec function not available");
    return false;
  }

  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rt_get_soc_spec(kSocSpecModuleAICore, kSocSpecKeyPaddingSize,
                                         padding_size_str, kMaxValueLen);
```

- [ ] **步骤 2：验证其余代码保持不变**

确认函数的其余部分（错误处理、日志、解析逻辑）保持不变。

---

## 任务 5：修改 CMakeLists.txt 移除 runtime 链接

**文件：**
- 修改：`graph_metadef/graph/CMakeLists.txt`

- [ ] **步骤 1：移除 graph 对 runtime 和 ascend_hal_stub 的链接**

**找到第249-267行的 `target_link_libraries(graph` 部分：**

**原代码：**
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

**修改为：**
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

即：删除 `runtime` 和 `ascend_hal_stub` 两行。

- [ ] **步骤 2：移除 graph 的 runtime 头文件路径**

**找到第233-243行的 `target_include_directories(graph PRIVATE` 部分：**

**原代码：**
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

**修改为：**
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

即：删除 `${ASCEND_INSTALL_PATH}/pkg_inc/runtime`、`${ASCEND_INSTALL_PATH}/pkg_inc/profiling`、`${ASCEND_INSTALL_PATH}/pkg_inc/toolchain` 三行。

---

## 任务 6：编译验证

- [ ] **步骤 1：执行编译**

运行：
```bash
source /home/developer/Ascend/cann/set_env.sh && bash build.sh --cann_3rd_lib_path=/home/developer/Ascend/3rd
```

预期：编译成功，无错误。

- [ ] **步骤 2：验证 graph 不链接 runtime**

运行：
```bash
ldd build/graph_metadef/graph/libgraph.so | grep runtime
```

预期：无输出（确认 graph 不链接 runtime）。

- [ ] **步骤 3：验证 graph_base 不链接 runtime**

运行：
```bash
ldd build/graph_metadef/graph/libgraph_base.so | grep runtime
```

预期：无输出（确认 graph_base 不链接 runtime）。

---

## 任务 7：提交代码

- [ ] **步骤 1：查看修改的文件**

运行：
```bash
git status
```

预期：显示修改的文件列表。

- [ ] **步骤 2：提交变更**

```bash
git add graph_metadef/graph/utils/tensor_size_utils.cc
git add graph_metadef/graph/CMakeLists.txt
git commit -m "$(cat <<'EOF'
Refactor: use dlopen to dynamically load runtime in graph module

Replace direct runtime linkage with mmDlopen dynamic loading in
tensor_size_utils.cc. This removes the compile-time dependency on
runtime and allows the module to work without runtime (using default
values) or with alternative runtime implementations.

Changes:
- Remove runtime header include, add mmpa and plugin_manager headers
- Define rtError_t type locally to avoid runtime header dependency
- Add GetRuntimeLibPath() to infer runtime library path
- Add GetRtGetSocSpecFunc() for lazy loading of rtGetSocSpec
- Modify QueryPaddingSizeFromSocSpec() to use function pointer
- Remove runtime and ascend_hal_stub from graph linkage
- Remove runtime header paths from graph include directories

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
EOF
)"
```

---

## 验证检查点汇总

| 检查项 | 验证方法 | 期望结果 |
|--------|---------|---------|
| graph 不链接 runtime | `ldd libgraph.so \| grep runtime` | 无输出 |
| graph_base 不链接 runtime | `ldd libgraph_base.so \| grep runtime` | 无输出 |
| 编译成功 | 运行 build.sh | 无错误 |
| 函数符号存在 | `nm libgraph.so \| grep GetPaddingSize` | 有输出 |

---

## 完整修改后的 tensor_size_utils.cc 参考代码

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

#include "graph/utils/tensor_utils.h"

#include <cerrno>
#include <cstdlib>
#include <limits>
#include <mutex>

#include "framework/common/debug/ge_log.h"
#include "mmpa/mmpa_api.h"
#include "graph_metadef/common/plugin/plugin_manager.h"

namespace ge {
namespace {

// rtError_t 类型定义（来自 runtime，避免直接依赖 runtime 头文件）
typedef int32_t rtError_t;
constexpr rtError_t RT_ERROR_NONE = 0;

// rtGetSocSpec 函数指针类型
using RtGetSocSpecFunc = rtError_t (*)(const char*, const char*, char*, uint32_t);

// Unknown shape element num
const int64_t kElementCntUnknownShape = -1;

std::string GetRuntimeLibPath() {
  // GetModelPath() 返回当前库所在目录路径，例如 ${ASCEND_INSTALL_PATH}/lib64/
  std::string lib_dir = ge::GetModelPath();
  if (lib_dir.empty()) {
    GELOGW("[Runtime][Path] Failed to get lib directory path");
    return "";
  }
  return lib_dir + "libruntime.so";
}

RtGetSocSpecFunc GetRtGetSocSpecFunc() {
  static std::once_flag load_flag;
  static RtGetSocSpecFunc func = nullptr;
  static void* runtime_handle = nullptr;

  std::call_once(load_flag, []() {
    std::string runtime_path = GetRuntimeLibPath();
    if (runtime_path.empty()) {
      GELOGW("[Runtime][Load] Runtime lib path is empty");
      return;
    }

    GELOGI("[Runtime][Load] Loading runtime from: %s", runtime_path.c_str());
    runtime_handle = mmDlopen(runtime_path.c_str(), MMPA_RTLD_NOW);
    if (runtime_handle == nullptr) {
      const char_t* error = mmDlerror();
      GELOGW("[Runtime][Load] mmDlopen failed, path=%s, error=%s",
             runtime_path.c_str(), error ? error : "");
      return;
    }

    func = reinterpret_cast<RtGetSocSpecFunc>(mmDlsym(runtime_handle, "rtGetSocSpec"));
    if (func == nullptr) {
      const char_t* error = mmDlerror();
      GELOGW("[Runtime][Symbol] mmDlsym rtGetSocSpec failed, error=%s",
             error ? error : "");
      return;
    }

    GELOGI("[Runtime][Load] Successfully loaded rtGetSocSpec");
  });

  return func;
}

bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  auto rt_get_soc_spec = GetRtGetSocSpecFunc();
  if (rt_get_soc_spec == nullptr) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec function not available");
    return false;
  }

  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rt_get_soc_spec(kSocSpecModuleAICore, kSocSpecKeyPaddingSize,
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

GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY graphStatus
TensorUtils::GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp) {
  const graphStatus graph_status = GetTensorSizeInBytes(desc_temp, size_temp);
  if (graph_status != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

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

*文档状态：计划完成，待执行*
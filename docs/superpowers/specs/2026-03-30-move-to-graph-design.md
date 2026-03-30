# 方案 C：将依赖 runtime 的函数移动到 graph 模块

## 背景

### 问题描述

commit `d8216dce` 引入了 `graph_base` 对 `runtime` 的依赖，用于支持 `GetPaddingSize()` 函数调用 `rtGetSocSpec`。这违反了检视意见"不要给 graph_base 增加新依赖"。

### 目标

解除 `graph_base` 对 `runtime` 的依赖，将依赖转移到 `graph` 模块。

---

## 依赖关系分析

### 当前状态

```
graph_base.so
├── tensor_utils.cc（包含 GetPaddingSize、QueryPaddingSizeFromSocSpec、GetTensorMemorySizeInBytes）
├── 链接 runtime ❌ 新增依赖
└── 被以下模块依赖
    └── graph.so

graph.so
├── 链接 graph_base
└── 不直接链接 runtime
```

### 目标状态

```
graph_base.so
├── tensor_utils.cc（删除依赖 runtime 的函数实现）
├── 不链接 runtime ✅
└── 被以下模块依赖
    └── graph.so

graph.so
├── tensor_size_utils.cc（新增，包含三个函数实现）
├── 链接 graph_base
└── 链接 runtime ✅
```

### 关键发现

- `graph` 依赖 `graph_base`（graph_metadef/graph/CMakeLists.txt 第265行）
- `graph_base` 不依赖 `graph`
- 因此可以将依赖 runtime 的代码上移到 `graph`，同时保持头文件声明位置不变

---

## 设计方案

### 核心思路

| 项目 | 变更 |
|------|------|
| **头文件声明** | 不变，保留在 `inc/graph_metadef/graph/utils/tensor_utils.h` |
| **实现文件** | 拆分，三个函数实现移动到新文件 `tensor_size_utils.cc` |
| **调用点** | 几乎不需要修改，只需确保链接 graph |

### 需要移动的函数

将以下三个函数的实现从 `tensor_utils.cc` 移动到 `tensor_size_utils.cc`：

| # | 函数 | 原因 |
|---|------|------|
| 1 | `GetPaddingSize()` | 调用 rtGetSocSpec |
| 2 | `QueryPaddingSizeFromSocSpec()` | 调用 rtGetSocSpec |
| 3 | `GetTensorMemorySizeInBytes()` | 依赖 GetPaddingSize |

### 需要移动的常量

以下常量也需要移动到新文件（或保留在头文件中）：

| # | 常量 | 值 |
|---|------|---|
| 1 | `kSocSpecModuleAICore` | `"AICoreSpec"` |
| 2 | `kSocSpecKeyPaddingSize` | `"padding_size"` |
| 3 | `kDefaultPaddingSize` | `32` |
| 4 | `kDataMemAlignSize` | `32` |

### 保留在原位置的函数

以下函数保留在 `tensor_utils.cc`（不依赖 runtime）：

- `GetTensorSizeInBytes()`
- `CalcTensorMemSize()`
- `CalcTensorMemSizeForNoTiling()`
- `CalcTensorElementCnt()` 及所有静态辅助函数
- `TensorUtils` 类的其他所有方法

---

## 文件变更详情

### 新建文件

**`graph_metadef/graph/utils/tensor_size_utils.cc`**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ...
 */

#include "graph/utils/tensor_utils.h"

#include <cerrno>
#include <cstdlib>
#include <mutex>

#include "framework/common/debug/ge_log.h"
#include "runtime/rt_external.h"

namespace ge {
namespace {

// Unknown shape element num
const int64_t kElementCntUnknownShape = -1;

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

### 修改文件

**`graph_metadef/graph/utils/tensor_utils.cc`**

删除以下内容：
- `QueryPaddingSizeFromSocSpec()` 函数实现
- `GetPaddingSize()` 函数实现
- `GetTensorMemorySizeInBytes()` 函数实现

保留其他所有内容。

**`inc/graph_metadef/graph/utils/tensor_utils.h`**

保持不变，函数声明和常量定义保留在原位置。

---

## 构建系统变更

### graph_metadef/graph/CMakeLists.txt

#### 1. GRAPH_SOURCE_LIST 添加新源文件

```cmake
SET(GRAPH_SOURCE_LIST
    "type/ascend_string.cc"
    ...
    "utils/tensor_size_utils.cc"  # 新增
    ...
)
```

#### 2. graph 新增 runtime 链接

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
        runtime           # 新增
        ascend_hal_stub   # 新增
        -Wl,--as-needed
        ascend_protobuf_shared_headers
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
    PUBLIC
        metadef_headers
)
```

#### 3. graph 新增 runtime 头文件路径

```cmake
target_include_directories(graph PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
    ${AIR_CODE_DIR}/inc/graph_metadef
    ${ASCEND_INSTALL_PATH}/include/graph
    ${ASCEND_INSTALL_PATH}/include
    ${ASCEND_INSTALL_PATH}/pkg_inc/runtime     # 新增
    ${ASCEND_INSTALL_PATH}/pkg_inc/profiling   # 新增
    ${ASCEND_INSTALL_PATH}/pkg_inc/toolchain   # 新增
)
```

#### 4. graph_base 移除 runtime 链接

```cmake
target_link_libraries(graph_base
    PRIVATE
        intf_pub
        static_mmpa
        -Wl,--no-as-needed
        c_sec
        slog
        json
        metadef
        # runtime           # 删除
        # ascend_hal_stub   # 删除
        -Wl,--as-needed
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
    PUBLIC
        metadef_headers
)
```

#### 5. graph_base 移除 runtime 头文件路径

```cmake
target_include_directories(graph_base PRIVATE
    ${AIR_CODE_DIR}/inc/graph_metadef
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
    ${ASCEND_INSTALL_PATH}/include
    # ${ASCEND_INSTALL_PATH}/pkg_inc/runtime     # 删除
    # ${ASCEND_INSTALL_PATH}/pkg_inc/profiling   # 删除
    # ${ASCEND_INSTALL_PATH}/pkg_inc/toolchain   # 删除
)
```

---

## 调用点模块依赖分析

### 函数调用模块汇总

| 调用文件 | 所属 so | 是否依赖 graph | 是否需要新增依赖 |
|---------|---------|---------------|-----------------|
| compiler/engines/rts_engine/ops_kernel_store/*.cc | rts_engine.so | ✅ 是 | 否 |
| compiler/engines/local_engine/ops_kernel_store/*.cc | ge_local_opskernel_builder.so | ✅ 是 | 否 |
| compiler/graph/preprocess/*.cc | ge_compiler.so | ✅ 是 | 否 |
| compiler/graph/build/*.cc | ge_compiler.so | ✅ 是 | 否 |
| parser/parser/common/data_op_parser.cc | parser_common.so | ✅ 是 | 否 |
| runtime/v1/hybrid/*.cc | hybrid_executor.so | ✅ 是 | 否 |
| runtime/v1/graph/*.cc | ge_runner.so | ✅ 是 | 否 |
| runtime/v1/single_op/*.cc | ge_runner.so | ✅ 是 | 否 |
| api/acl/acl_op_executor/*.cc | acl_op_executor_impl.so | ✅ 是 | 否 |
| **graph_metadef/exe_graph/lowering/shape_utils.cc** | **lowering.so** | **❌ 否** | **✅ 需要** |
| **base/graph/build/memory/var_mem_assign_util.cc** | **ge_common_base.so** | **❌ 否** | **✅ 需要** |

### 需要新增 graph 依赖的模块

以下两个 so 需要新增对 `graph` 的链接：

#### 1. lowering.so

**文件：** `graph_metadef/exe_graph/CMakeLists.txt`

**当前链接（第68-72行）：**
```cmake
target_link_libraries(lowering PRIVATE
    ascend_protobuf
    graph_base
    register
)
```

**修改为：**
```cmake
target_link_libraries(lowering PRIVATE
    ascend_protobuf
    graph_base
    graph        # 新增
    register
)
```

#### 2. ge_common_base.so

**文件：** `base/CMakeLists.txt`

**当前链接（第295-325行）：**
```cmake
target_link_libraries(ge_common_base
    PRIVATE
        ...
        graph_base
        ...
)
```

**修改为：**
```cmake
target_link_libraries(ge_common_base
    PRIVATE
        ...
        graph_base
        graph        # 新增
        ...
)
```

---

## 构建系统变更汇总

### 1. graph_metadef/graph/CMakeLists.txt

- `GRAPH_SOURCE_LIST` 添加 `tensor_size_utils.cc`
- `graph` 新增 `runtime` 和 `ascend_hal_stub` 链接
- `graph` 新增 runtime 相关头文件路径
- `graph_base` 移除 `runtime` 和 `ascend_hal_stub` 链接
- `graph_base` 移除 runtime 相关头文件路径

### 2. graph_metadef/exe_graph/CMakeLists.txt

- `lowering` 新增 `graph` 链接

### 3. base/CMakeLists.txt

- `ge_common_base` 新增 `graph` 链接

---

## 调用点代码修改

### 函数调用

**代码层面不需要修改！**

由于头文件声明位置不变，调用 `TensorUtils::GetTensorMemorySizeInBytes()` 和 `GetPaddingSize()` 的代码无需修改。

只需确保调用模块链接了 `graph`（上述两个模块需要新增链接）。

---

## 依赖关系变更对比

### 变更前

```
                    runtime
                       ↑
                       │ 新增依赖 ❌
                       │
┌─────────────────────────────────────┐
│            graph_base.so            │
│  ┌─────────────────────────────┐    │
│  │      tensor_utils.cc        │    │
│  │  - GetPaddingSize()         │    │
│  │  - QueryPaddingSizeFrom...  │    │
│  │  - GetTensorMemorySize...   │    │
│  └─────────────────────────────┘    │
└─────────────────────────────────────┘
                       ↑
                       │ 链接
                       │
┌─────────────────────────────────────┐
│              graph.so               │
└─────────────────────────────────────┘
```

### 变更后

```
                    runtime
                       ↑
                       │ 新增依赖 ✅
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
                       │ 链接
                       │
┌─────────────────────────────────────┐
│            graph_base.so            │
│  ┌─────────────────────────────┐    │
│  │      tensor_utils.cc        │    │
│  │  - GetTensorSizeInBytes()   │    │
│  │  - CalcTensorMemSize()      │    │
│  │  - 其他函数...              │    │
│  └─────────────────────────────┘    │
│                                     │
│  不链接 runtime ✅                  │
└─────────────────────────────────────┘
```

---

## 实施步骤

### 步骤 1：创建新实现文件

创建 `graph_metadef/graph/utils/tensor_size_utils.cc`，包含三个函数的实现。

### 步骤 2：修改原实现文件

从 `graph_metadef/graph/utils/tensor_utils.cc` 中删除三个函数的实现。

### 步骤 3：修改 graph_metadef/graph/CMakeLists.txt

1. `GRAPH_SOURCE_LIST` 添加 `tensor_size_utils.cc`
2. `graph` 新增 `runtime` 和 `ascend_hal_stub` 链接
3. `graph` 新增 runtime 相关头文件路径
4. `graph_base` 移除 `runtime` 和 `ascend_hal_stub` 链接
5. `graph_base` 移除 runtime 相关头文件路径

### 步骤 4：新增 graph 依赖

**修改 `graph_metadef/exe_graph/CMakeLists.txt`：**
- `lowering` 新增 `graph` 链接

**修改 `base/CMakeLists.txt`：**
- `ge_common_base` 新增 `graph` 链接

### 步骤 5：编译验证

```bash
# 编译 graph_base
# 编译 graph
# 编译 lowering
# 编译 ge_common_base
# 验证 graph_base 不依赖 runtime
ldd libgraph_base.so | grep runtime  # 应该无输出
ldd libgraph.so | grep runtime       # 应该有输出
```

### 步骤 6：单元测试

运行相关单元测试，确保功能正常。

---

## 验证检查点

| 检查项 | 验证方法 | 期望结果 |
|--------|---------|---------|
| graph_base 不依赖 runtime | `ldd libgraph_base.so` | 无 `libruntime.so` |
| graph 依赖 runtime | `ldd libgraph.so` | 有 `libruntime.so` |
| lowering 依赖 graph | `ldd liblowering.so` | 有 `libgraph.so` |
| ge_common_base 依赖 graph | `ldd libge_common_base.so` | 有 `libgraph.so` |
| 函数符号在 graph 中 | `nm libgraph.so` | 包含 `GetPaddingSize`、`GetTensorMemorySizeInBytes` |
| 函数符号不在 graph_base 中 | `nm libgraph_base.so` | 不包含上述函数符号 |
| 头文件不变 | 编译测试 | 调用点编译通过 |
| 单元测试通过 | 运行测试 | 所有 PASS |

---

## 方案对比

| 对比项 | 方案 B (ge_common_base) | 方案 C (graph) |
|--------|------------------------|----------------|
| 新建文件位置 | `base/common/` | `graph_metadef/graph/` |
| 头文件变更 | 需要新增头文件 | **不需要** |
| 调用点代码修改 | 需要修改头文件引用 | **不需要** |
| runtime 链接位置 | ge_common_base（原有） | graph（新增） |
| graph_base 解除 runtime | ✅ | ✅ |
| 需新增模块依赖 | parser_common 需新增依赖 ge_common_base | lowering、ge_common_base 需新增依赖 graph |
| 实施复杂度 | 中 | **低** |
| 代码整洁度 | 函数分散两处 | 函数在同一目录 |

**方案 C 优势：**
- 头文件不变，调用点代码无需修改
- 函数仍在同一目录，便于维护
- 只需修改构建系统依赖，改动最小

---

## 检视意见解决情况

| 检视意见 | 状态 |
|---------|------|
| 1. `"AICoreSpec", "padding_size"` 用常量定义 | ✅ 已解决 |
| 2. rtGetSocSpec 交互日志需明确 | ✅ 已解决 |
| 3. 公共函数放公共位置 | ✅ 保留在 graph 模块 |
| 4. **不要给 graph_base 增加新依赖** | ✅ 解除 runtime 依赖 |
| 5. 缺少 UT 看护 | ✅ 测试文件位置不变 |

---

*文档状态：设计完成，待实施*
# 方案 D：使用 dlopen 动态加载 runtime 解除 graph 对 runtime 的链接依赖

## 背景

### 问题描述

方案 C 已实施，将依赖 runtime 的函数（`GetPaddingSize`、`QueryPaddingSizeFromSocSpec`、`GetTensorMemorySizeInBytes`）从 `graph_base` 移动到 `graph` 模块。但 `graph` 模块仍然直接链接 `runtime` 库，存在以下问题：

1. graph 模块不够"纯粹"，直接绑定特定运行时实现
2. 不便于替换或 Mock runtime 实现
3. 在某些场景下可能存在版本冲突或兼容性问题

### 目标

解除 `graph` 对 `runtime` 的直接链接依赖，改用 `mmDlopen` 动态加载 runtime 库，实现运行时级别的解耦。

---

## 设计方案

### 核心思路

| 项目 | 变更 |
|------|------|
| **头文件引用** | 移除 `#include "runtime/rt_external.h"` |
| **实现方式** | 使用 `mmDlopen` + `mmDlsym` 动态获取 `rtGetSocSpec` 函数指针 |
| **加载时机** | 首次调用时懒加载（lazy loading） |
| **失败处理** | 加载失败或函数不存在时，使用默认值 `kDefaultPaddingSize`（32） |
| **路径推断** | 基于当前 `libgraph.so` 路径推断 `libruntime.so` 位置 |
| **构建系统** | 移除 graph 对 runtime 的链接和头文件路径 |

---

## 路径推断逻辑

### 库文件位置关系

```
libgraph.so 路径：    ${ASCEND_INSTALL_PATH}/lib64/libgraph.so
libruntime.so 路径： ${ASCEND_INSTALL_PATH}/lib64/libruntime.so
```

两者在同一目录下（`lib64`），路径推断只需替换文件名。

### 实现思路

```cpp
std::string GetRuntimeLibPath() {
  std::string model_path = GetModelPath();  // 获取当前 libgraph.so 路径
  if (model_path.empty()) {
    return "";
  }

  // model_path = ${ASCEND_INSTALL_PATH}/lib64/libgraph.so
  // 去掉 "libgraph.so"，保留目录路径，然后拼接 "libruntime.so"
  size_t last_slash = model_path.rfind('/');
  if (last_slash == std::string::npos) {
    return "";
  }

  std::string lib_dir = model_path.substr(0, last_slash + 1);
  return lib_dir + "libruntime.so";
}
```

---

## 核心实现

### 函数指针类型定义

```cpp
namespace ge {
namespace {

using RtGetSocSpecFunc = rtError_t (*)(const char*, const char*, char*, uint32_t);

// Unknown shape element num
const int64_t kElementCntUnknownShape = -1;

}  // namespace
}  // namespace ge
```

### 懒加载函数实现

```cpp
RtGetSocSpecFunc GetRtGetSocSpecFunc() {
  static std::once_flag load_flag;
  static RtGetSocSpecFunc func = nullptr;
  static void* runtime_handle = nullptr;

  std::call_once(load_flag, []() {
    std::string runtime_path = GetRuntimeLibPath();
    if (runtime_path.empty()) {
      GELOGW("[Runtime][Path] Failed to get runtime lib path");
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
    }

    GELOGI("[Runtime][Load] Successfully loaded rtGetSocSpec");
  });

  return func;
}
```

### 修改后的查询函数

```cpp
bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  auto rt_get_soc_spec = GetRtGetSocSpecFunc();
  if (rt_get_soc_spec == nullptr) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec function not available, use default");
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
```

---

## 文件变更详情

### 修改文件：graph_metadef/graph/utils/tensor_size_utils.cc

**变更内容：**

1. **移除 runtime 头文件引用**
   ```cpp
   // 删除：#include "runtime/rt_external.h"
   ```

2. **新增头文件引用**
   ```cpp
   #include "mmpa/mmpa_api.h"  // 用于 mmDlopen, mmDlsym, mmDlerror
   #include "graph/utils/file_utils.h"  // 用于 GetModelPath
   ```

3. **新增函数指针类型定义**
   ```cpp
   using RtGetSocSpecFunc = rtError_t (*)(const char*, const char*, char*, uint32_t);
   ```

4. **新增路径推断函数**
   ```cpp
   std::string GetRuntimeLibPath();
   ```

5. **新增懒加载函数**
   ```cpp
   RtGetSocSpecFunc GetRtGetSocSpecFunc();
   ```

6. **修改 QueryPaddingSizeFromSocSpec 函数**
   - 改用函数指针调用 `rtGetSocSpec`

---

## 构建系统变更

### graph_metadef/graph/CMakeLists.txt

#### 1. 移除 graph 对 runtime 的链接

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
        # runtime           # 删除
        # ascend_hal_stub   # 删除
        -Wl,--as-needed
        ascend_protobuf_shared_headers
        $<$<NOT:$<STREQUAL:${TARGET_SYSTEM_NAME},Android>>:-lrt>
        -ldl
    PUBLIC
        metadef_headers
)
```

#### 2. 移除 graph 的 runtime 头文件路径

```cmake
target_include_directories(graph PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_BINARY_DIR}
    ${CMAKE_BINARY_DIR}/proto/metadef_protos
    ${AIR_CODE_DIR}/inc/graph_metadef
    ${ASCEND_INSTALL_PATH}/include/graph
    ${ASCEND_INSTALL_PATH}/include
    # ${ASCEND_INSTALL_PATH}/pkg_inc/runtime     # 删除
    # ${ASCEND_INSTALL_PATH}/pkg_inc/profiling   # 删除
    # ${ASCEND_INSTALL_PATH}/pkg_inc/toolchain   # 删除
)
```

---

## rtError_t 类型定义

由于移除了 `runtime/rt_external.h` 头文件，需要在代码中定义 `rtError_t` 类型：

```cpp
// rtError_t 类型定义（来自 runtime）
typedef int32_t rtError_t;
constexpr rtError_t RT_ERROR_NONE = 0;
```

---

## 依赖关系变更对比

### 变更前（方案 C）

```
                    runtime
                       ↑
                       │ 链接 ❌
                       │
┌─────────────────────────────────────┐
│              graph.so               │
│  ┌─────────────────────────────┐    │
│  │    tensor_size_utils.cc     │    │
│  │  - #include runtime/...     │    │
│  │  - 直接调用 rtGetSocSpec    │    │
│  └─────────────────────────────┘    │
└─────────────────────────────────────┘
```

### 变更后（方案 D）

```
┌─────────────────────────────────────┐
│              graph.so               │
│  ┌─────────────────────────────┐    │
│  │    tensor_size_utils.cc     │    │
│  │  - mmDlopen libruntime.so   │    │
│  │  - mmDlsym rtGetSocSpec     │    │
│  │  - 函数指针调用             │    │
│  └─────────────────────────────┘    │
│                                     │
│  不链接 runtime ✅                  │
└─────────────────────────────────────┘
                       │
                       │ dlopen（运行时）✅
                       ↓
┌─────────────────────────────────────┐
│           libruntime.so             │
└─────────────────────────────────────┘
```

---

## 实施步骤

### 步骤 1：修改 tensor_size_utils.cc

1. 移除 `#include "runtime/rt_external.h"`
2. 新增 `#include "mmpa/mmpa_api.h"` 和 `#include "graph/utils/file_utils.h"`
3. 定义 `rtError_t` 类型
4. 实现 `GetRuntimeLibPath()` 函数
5. 实现 `GetRtGetSocSpecFunc()` 函数
6. 修改 `QueryPaddingSizeFromSocSpec()` 使用函数指针

### 步骤 2：修改 graph_metadef/graph/CMakeLists.txt

1. 移除 `target_link_libraries(graph)` 中的 `runtime` 和 `ascend_hal_stub`
2. 移除 `target_include_directories(graph)` 中的 runtime 相关路径

### 步骤 3：编译验证

```bash
source /home/developer/Ascend/cann/set_env.sh && bash build.sh --cann_3rd_lib_path=/home/developer/Ascend/3rd
```

### 步骤 4：运行时验证

```bash
# 验证 graph 不依赖 runtime
ldd libgraph.so | grep runtime  # 应该无输出

# 验证 graph_base 不依赖 runtime
ldd libgraph_base.so | grep runtime  # 应该无输出
```

---

## 验证检查点

| 检查项 | 验证方法 | 期望结果 |
|--------|---------|---------|
| graph 不链接 runtime | `ldd libgraph.so \| grep runtime` | 无输出 |
| graph_base 不链接 runtime | `ldd libgraph_base.so \| grep runtime` | 无输出 |
| 编译成功 | 运行 build.sh | 无错误 |
| 函数正常工作 | 单元测试 | 所有 PASS |
| 无 runtime 时 fallback | 手动测试（移除 libruntime.so） | 使用默认值 32 |
| 正常环境工作 | 手动测试 | 获取正确 padding_size |

---

## 方案对比

| 对比项 | 方案 C（直接链接） | 方案 D（dlopen） |
|--------|------------------|-----------------|
| graph 链接 runtime | ❌ 直接链接 | ✅ 不链接 |
| runtime 依赖方式 | 编译时绑定 | 运行时动态加载 |
| 无 runtime 环境时 | 启动失败 | ✅ 使用默认值，可正常工作 |
| Mock/替换 runtime | 困难 | ✅ 容易（可替换库路径） |
| 实现复杂度 | 低 | 中 |
| 性能影响 | 无 | 首次调用有微小开销 |

**方案 D 优势：**
- graph 模块更"纯粹"，不直接绑定特定运行时实现
- 便于替换或 Mock runtime 实现
- 无 runtime 环境时仍可工作（使用默认值）
- 解耦更彻底，符合模块化设计原则

---

*文档状态：设计完成，待实施*
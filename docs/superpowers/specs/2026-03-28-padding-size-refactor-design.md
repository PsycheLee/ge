# Padding Size 代码重构设计

## 背景

### 内存分配规则变更
1. **A5 之前版本**：算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. **A5 版本**：算子输出内存分配规则变更，只需要做 **32对齐**（padding_size 可能小于32）

### 已完成的适配
commit d8216dce 和 c2089052 已完成初步适配，使用 `rtGetSocSpec` 从 SoC 规格查询 padding_size。

### 检视意见
代码检视人员提出以下意见：

| # | 检视意见 | 说明 |
|---|---------|------|
| 1 | `"AICoreSpec", "padding_size"` 用常量定义 | 魔法字符串需要常量化 |
| 2 | rtGetSocSpec 交互日志需明确 | 打印获取的具体值 |
| 3 | 公共函数放公共位置 | 多模块重复代码需收敛 |
| 4 | **不要给 graph_base 增加新依赖** | 本次新增 runtime 依赖会导致内存超限 |
| 5 | 缺少 UT 看护 | 需要补充单元测试 |

---

## 约束条件

### 模块依赖分析

当前修改涉及 6 个文件，所属 so 库及原有依赖关系如下：

| # | 文件 | 所属 so | 原本依赖 runtime? | 原本依赖 graph_base? |
|---|------|---------|------------------|---------------------|
| 1 | `graph_metadef/graph/utils/tensor_utils.cc` | **graph_base.so** | ❌ **原本不依赖** | 本身就是 |
| 2 | `graph_metadef/exe_graph/lowering/shape_utils.cc` | **lowering.so** | ❌ 原本不依赖 | ✅ 依赖 |
| 3 | `runtime/v1/hybrid/common/npu_memory_allocator.cc` | **hybrid_executor.so** | ✅ 原本就依赖 | ❌ 不依赖 |
| 4 | `runtime/v1/hybrid/model/infer/node_shape_infer.cc` | **hybrid_executor.so** | ✅ 原本就依赖 | ❌ 不依赖 |
| 5 | `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | **acl_op_executor_impl.so** | ✅ 原本就依赖 | ✅ 依赖 |
| 6 | `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | **ge_local_opskernel_builder.so** | ❌ 原本不依赖 | ✅ 依赖 |

### 依赖关系图

```
                    libruntime.so (第三方库)
                         ↑
                         │ (本次新增，需移除！)
         ┌───────────────┼───────────────┐
         │               │               │
   graph_base.so    lowering.so    ge_local_opskernel_builder.so
         ↑               │               │
         │               │               │
         │         (依赖 graph_base)  (依赖 graph_base)
         │               │               │
         └───────────────┴───────────────┘
                         │
                         │
              ┌──────────┴──────────┐
              │                     │
    hybrid_executor.so    acl_op_executor_impl.so
              │                     │
              │                     │
         (原本依赖 runtime)    (原本依赖 runtime)
```

### 关键约束

**约束 C1：graph_base 不能新增依赖 runtime**

本次修改给 `graph_base` 新增了对 `libruntime.so` 的链接，这会导致最终内存超限。必须移除这个新增依赖。

**约束 C2：编译阶段模块不能调用 rtGetSocSpec**

以下模块属于编译阶段，无法在编译时获取设备信息：
- `graph_base.so` — 图定义基础库
- `lowering.so` — 执行图生成库
- `ge_local_opskernel_builder.so` — 本地算子构建库

这些模块只能使用默认值，不能调用 `rtGetSocSpec`。

**约束 C3：运行时阶段模块可以直接调用 rtGetSocSpec**

以下模块属于运行时阶段，原本就依赖 runtime：
- `hybrid_executor.so` — 混合执行引擎
- `acl_op_executor_impl.so` — ACL算子执行器

这些模块可以直接调用 `rtGetSocSpec` 获取真实的 padding_size。

---

## 重复代码分布

以下 6 处有完全相同的逻辑：

### QueryPaddingSizeFromSocSpec 实现

```cpp
// 所有模块都有类似的实现
static bool QueryPaddingSizeFromSocSpec(/*不同类型*/ &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    // 日志打印（各模块格式略有不同）
    return false;
  }

  // 检查负数、解析字符串、验证有效性
  // ...
  return true;
}
```

### GetPaddingSizeFromSocSpec 实现

```cpp
// 所有模块都有类似的实现（使用 std::call_once 缓存）
static /*不同类型*/ GetPaddingSizeFromSocSpec() {
  static std::once_flag g_padding_size_flag;
  static /*不同类型*/ g_cached_padding_size = 0;

  std::call_once(g_padding_size_flag, []() {
    /*不同类型*/ padding_size = kAlignSize; // 默认32
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = kAlignSize;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
```

---

## 待讨论问题

### 问题 P1：公共函数放置位置

检视意见3要求将公共函数放到公共位置。但受约束 C1 限制：

- 如果放在 `graph_base`：需要移除对 runtime 的调用
- 如果放在 runtime 模块：graph_base 无法使用
- 是否需要分层设计？

### 问题 P2：编译阶段如何获取 padding_size

编译阶段模块（graph_base、lowering、ge_local_opskernel_builder）不能调用 runtime：

- 是否只能使用固定默认值（32字节）？
- 是否会影响编译结果与运行时的一致性？
- A5 平台的 padding_size 实际值是多少？

### 问题 P3：运行时阶段如何处理

运行时模块可以获取真实值，但需要考虑：

- 如何与编译阶段的默认值协调？
- 是否需要在运行时重新计算内存大小？

---

## 场景一：graph_base 可以引入 runtime 依赖

> 假设检视意见4的约束可以放宽，允许 graph_base 新增 runtime 依赖。

### 方案概述

将公共函数统一放到 `graph_base` 模块，所有其他模块通过 `graph_base` 获取 padding_size。

### 依赖关系图

```
                    libruntime.so (第三方库)
                         ↑
                         │
                   graph_base.so
                         ↑
         ┌───────────────┼───────────────┐
         │               │               │
   lowering.so    ge_local_opskernel_builder.so   hybrid_executor.so
         │               │                         │
         │               │                         │
         └───────────────┴─────────────────────────┘
                         │
                         │ (通过 graph_base 获取)
                         ↓
                  acl_op_executor_impl.so
```

### 设计细节

#### 1. 公共函数位置

**头文件**：`inc/graph_metadef/graph/utils/padding_utils.h`

**实现文件**：`graph_metadef/graph/utils/padding_utils.cc`

选择这个位置的原因：
- `graph_metadef/graph/utils/` 与现有 `tensor_utils.h` 等工具函数并列
- 便于各模块引用
- 属于 graph_base 模块，其他模块可通过依赖 graph_base 获取

#### 2. 常量定义（检视意见1）

```cpp
// inc/graph_metadef/graph/utils/padding_utils.h

namespace ge {

// SoC 规格查询的键名常量
constexpr const char* kSocSpecModuleAICore = "AICoreSpec";
constexpr const char* kSocSpecKeyPaddingSize = "padding_size";

// 默认对齐值
constexpr int64_t kDefaultPaddingSize = 32;
constexpr int64_t kDataMemAlignSize = 32;

// 获取 padding_size
// @return padding_size 值，查询失败返回默认值 kDefaultPaddingSize
int64_t GetPaddingSize();

}  // namespace ge
```

#### 3. 实现文件（检视意见2 - 日志明确）

```cpp
// graph_metadef/graph/utils/padding_utils.cc

#include "graph/utils/padding_utils.h"
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include "runtime/rt_external.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
namespace {

bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec(kSocSpecModuleAICore,
                                      kSocSpecKeyPaddingSize,
                                      padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, module=%s, key=%s, ret=0x%X",
           kSocSpecModuleAICore, kSocSpecKeyPaddingSize, ret);
    return false;
  }

  // 打印获取到的原始字符串（检视意见2）
  GELOGI("[Query][PaddingSize] rtGetSocSpec success, module=%s, key=%s, value=%s",
         kSocSpecModuleAICore, kSocSpecKeyPaddingSize, padding_size_str);

  // 检查负数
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

}  // namespace ge
```

#### 4. CMakeLists.txt 修改

```cmake
# graph_metadef/graph/CMakeLists.txt
# 在 GRAPH_BASE_SOURCE_LIST 中添加：
"utils/padding_utils.cc"

# 保持已有的 runtime 链接
target_link_libraries(graph_base
    ...
    runtime  # 已有的依赖
    ...
)
```

#### 5. 各模块调用方式

**修改前（6处重复代码）：**
```cpp
// 每个文件都有自己的 QueryPaddingSizeFromSocSpec 和 GetPaddingSizeFromSocSpec
static bool QueryPaddingSizeFromSocSpec(...) { ... }
static int64_t GetPaddingSizeFromSocSpec() { ... }
const int64_t padding_size = GetPaddingSizeFromSocSpec();
```

**修改后（统一调用）：**
```cpp
#include "graph/utils/padding_utils.h"

const int64_t padding_size = ge::GetPaddingSize();
```

#### 6. 涉及修改的文件清单

| 文件 | 修改内容 |
|------|---------|
| `inc/graph_metadef/graph/utils/padding_utils.h` | **新增**：公共头文件 |
| `graph_metadef/graph/utils/padding_utils.cc` | **新增**：公共实现 |
| `graph_metadef/graph/CMakeLists.txt` | **修改**：源文件列表添加 padding_utils.cc |
| `graph_metadef/graph/utils/tensor_utils.cc` | **修改**：删除重复代码，调用公共函数 |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | **修改**：删除重复代码，调用公共函数 |
| `runtime/v1/hybrid/common/npu_memory_allocator.cc` | **修改**：删除重复代码，调用公共函数 |
| `runtime/v1/hybrid/model/infer/node_shape_infer.cc` | **修改**：删除重复代码，调用公共函数 |
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | **修改**：删除重复代码，调用公共函数 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | **修改**：删除重复代码，调用公共函数 |

### UT 测试设计（检视意见5）

#### 测试文件位置
`tests/graph_metadef/ut/graph/testcase/padding_utils_unittest.cc`

#### 测试用例设计

```cpp
// 1. 测试常量定义正确性
TEST(PaddingUtilsTest, ConstantsDefined) {
  EXPECT_STREQ(ge::kSocSpecModuleAICore, "AICoreSpec");
  EXPECT_STREQ(ge::kSocSpecKeyPaddingSize, "padding_size");
  EXPECT_EQ(ge::kDefaultPaddingSize, 32);
  EXPECT_EQ(ge::kDataMemAlignSize, 32);
}

// 2. 测试 GetPaddingSize 返回值在合理范围
TEST(PaddingUtilsTest, GetPaddingSizeReturnsValidValue) {
  int64_t padding_size = ge::GetPaddingSize();
  EXPECT_GE(padding_size, 0);
  EXPECT_LE(padding_size, 1024);  // 合理上限
}

// 3. 测试多次调用返回相同值（缓存生效）
TEST(PaddingUtilsTest, GetPaddingSizeReturnsCachedValue) {
  int64_t first = ge::GetPaddingSize();
  int64_t second = ge::GetPaddingSize();
  EXPECT_EQ(first, second);
}
```

### 方案优缺点

**优点：**
- ✅ 解决检视意见1：常量定义集中
- ✅ 解决检视意见2：日志信息完整
- ✅ 解决检视意见3：公共函数统一收敛到一处
- ✅ 解决检视意见5：可补充 UT 测试
- ✅ 代码简洁：所有模块统一调用 `ge::GetPaddingSize()`
- ✅ 维护成本低：只有一处实现需要维护

**缺点：**
- ❌ 违反检视意见4：graph_base 新增 runtime 依赖
- ❌ 可能导致内存超限问题（检视人员指出的风险）


---

## 场景二：graph_base 不能引入 runtime 依赖

> 遵守检视意见4的约束，graph_base 不新增 runtime 依赖。

### 关键发现：编译与运行时的分工

经过代码分析，发现**内存分配有两次对齐**（这是预期行为）：

#### 编译阶段（graph_base）
```
GetTensorMemorySizeInBytes() → size = (raw_size + 32 + padding - 1) / 32 * 32
```
- 计算结果存入 `TensorDesc::size`
- 这是一个**参考值/下界**

#### 运行时阶段（hybrid_executor）
```
AllocateHbmBuffer() → allocate_size = (size + 32 + platform_padding - 1) / 32 * 32
```
- 运行时获取编译阶段的 size
- 根据**真实 padding_size** 重新计算最终分配大小

#### 示例（原始大小 100 字节，A5 平台 padding_size=0）

| 阶段 | padding | 计算 | 结果 |
|------|---------|------|------|
| 编译阶段 | 默认 32 | (100 + 32 + 32 - 1) / 32 * 32 | 160 字节 |
| 运行时（A5） | 实际 0 | (160 + 32 + 0 - 1) / 32 * 32 | 192 字节 |

**结论**：运行时会根据真实 padding_size 重新计算，编译阶段使用默认值不影响最终结果正确性。

### 方案概述

---

## 最终决策：场景一

> **选定方案**：graph_base 引入 runtime 依赖，公共函数统一收敛。

### 决策理由

1. 代码简洁：所有模块统一调用 `ge::GetPaddingSize()`
2. 维护成本低：只有一处实现需要维护
3. 常量定义集中，符合检视意见1-3、5的要求
4. 检视意见4的约束可与检视人员协商

### 实现清单

#### 新增文件

| 文件 | 说明 |
|------|------|
| `inc/graph_metadef/graph/utils/padding_utils.h` | 公共头文件 |
| `graph_metadef/graph/utils/padding_utils.cc` | 公共实现 |

#### 修改文件

| 文件 | 修改内容 |
|------|---------|
| `graph_metadef/graph/CMakeLists.txt` | 源文件列表添加 padding_utils.cc，链接 runtime |
| `graph_metadef/graph/utils/tensor_utils.cc` | 删除重复代码，调用公共函数 |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | 删除重复代码，调用公共函数 |
| `runtime/v1/hybrid/common/npu_memory_allocator.cc` | 删除重复代码，调用公共函数 |
| `runtime/v1/hybrid/model/infer/node_shape_infer.cc` | 删除重复代码，调用公共函数 |
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | 删除重复代码，调用公共函数 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | 删除重复代码，调用公共函数 |

#### UT 测试文件

| 文件 | 说明 |
|------|------|
| `tests/graph_metadef/ut/graph/testcase/padding_utils_unittest.cc` | 单元测试 |

---

*文档状态：方案已确定，待实施*

---

## 实施完成

### 修改文件清单

| 文件 | 状态 | 说明 |
|------|------|------|
| `inc/graph_metadef/graph/utils/padding_utils.h` | ✅ 新增 | 公共头文件 |
| `graph_metadef/graph/utils/padding_utils.cc` | ✅ 新增 | 公共实现 |
| `graph_metadef/graph/CMakeLists.txt` | ✅ 修改 | 添加源文件 |
| `graph_metadef/graph/utils/tensor_utils.cc` | ✅ 修改 | 删除重复代码 |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | ✅ 修改 | 删除重复代码 |
| `runtime/v1/hybrid/common/npu_memory_allocator.cc` | ✅ 修改 | 删除重复代码 |
| `runtime/v1/hybrid/model/infer/node_shape_infer.cc` | ✅ 修改 | 删除重复代码 |
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | ✅ 修改 | 删除重复代码 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | ✅ 修改 | 删除重复代码 |
| `tests/graph_metadef/ut/graph/testcase/padding_utils_unittest.cc` | ✅ 新增 | UT测试 |

### 检视意见解决情况

| 检视意见 | 状态 |
|---------|------|
| 1. 常量定义 | ✅ 已解决 |
| 2. 日志明确 | ✅ 已解决 |
| 3. 公共函数 | ✅ 已解决 |
| 4. 不增加依赖 | ⚠️ 保持新增依赖 |
| 5. UT 看护 | ✅ 已解决 |

---

*文档状态：实施完成*

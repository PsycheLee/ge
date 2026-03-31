# 将 TensorUtils 内存计算函数移动到 ge_common_base 设计文档

## 背景

### 问题描述

`graph_metadef/graph/utils/tensor_utils.cc` 中的 `GetTensorMemorySizeInBytes` 函数依赖 `GetPaddingSize()`，后者调用 `rtGetSocSpec` runtime API。这导致 `graph_base.so` 新增了对 `runtime` 的依赖，违反了检视意见"不要给 graph_base 增加新依赖"的要求。

### 已有设计参考

参见 `docs/superpowers/specs/2026-03-28-padding-size-refactor-design.md`，该文档分析了问题的约束条件和方案选择。

### 本次设计目标

将依赖 runtime 的内存计算函数从 `graph_base` 移动到 `ge_common_base`，彻底解除 `graph_base` 对 `runtime` 的依赖。

---

## 模块依赖分析

### ge_common_base 原有依赖

根据 `base/CMakeLists.txt` 第295-325行，`ge_common_base` **原本就依赖 runtime**：

```cmake
target_link_libraries(ge_common_base
    PRIVATE
        ...
        runtime      # 原有依赖
        acl_rt       # 原有依赖
        graph_base   # 原有依赖
        ...
)
```

因此，将函数移动到 `ge_common_base` **不会新增依赖**。

### GetTensorMemorySizeInBytes 依赖链

```
GetTensorMemorySizeInBytes
│
├── GetTensorSizeInBytes
│   ├── CalcTensorMemSizeForNoTiling
│   │   └── GetMaxShapeDimsFromNoTilingTensor (static)
│   └── CalcTensorMemSize
│       └── CalcTensorElementCnt (static)
│           ├── CalcElementCntByDims (static)
│           └── CalcElementCntOfFixedDims (static)
│
├── GetPaddingSize ← 调用 rtGetSocSpec ⚠️
│   └── QueryPaddingSizeFromSocSpec (static)
│       └── rtGetSocSpec ← runtime API ⚠️
│
└── kDataMemAlignSize (常量)
```

### 外部依赖分析

所有依赖的外部类型都来自 `graph_base`（`GeTensorDesc`、`GeShape`、`Format`、`DataType` 等），而 `ge_common_base` 已经链接 `graph_base`，因此可以正常使用这些类型。

---

## 设计方案

### 文件位置规划

| 类型 | 原位置 | 新位置 |
|------|--------|--------|
| 头文件 | `inc/graph_metadef/graph/utils/tensor_utils.h` | `base/common/tensor_size_utils/tensor_size_utils.h` |
| 实现文件 | `graph_metadef/graph/utils/tensor_utils.cc` | `base/common/tensor_size_utils/tensor_size_utils.cc` |

**命名选择 `tensor_size_utils` 的原因：**
- 避免与现有 `tensor_utils.h` 命名冲突
- 明确职责：专注内存大小计算
- 与 `ge_common_base` 其他源文件并列（如 `b_cast/`、`fp16_t/` 等）

### 需要移动的函数列表

| # | 函数/常量 | 类型 |
|---|----------|------|
| 1 | `GetPaddingSize()` | 全局函数 |
| 2 | `QueryPaddingSizeFromSocSpec()` | static 函数 |
| 3 | `GetTensorMemorySizeInBytes()` | TensorUtils 静态方法 |
| 4 | `GetTensorSizeInBytes()` | TensorUtils 静态方法 |
| 5 | `CalcTensorMemSizeForNoTiling()` | TensorUtils 静态方法 |
| 6 | `CalcTensorMemSize()` | TensorUtils 静态方法 |
| 7 | `CalcTensorElementCnt()` | static 函数 |
| 8 | `CalcElementCntByDims()` | static 函数 |
| 9 | `CalcElementCntOfFixedDims()` | static 函数 |
| 10 | `GetMaxShapeDimsFromNoTilingTensor()` | static 函数 |
| 11 | `CheckMultiplyOverflowInt64()` | static 函数 |
| 12 | `kSocSpecModuleAICore` | 常量 |
| 13 | `kSocSpecKeyPaddingSize` | 常量 |
| 14 | `kDefaultPaddingSize` | 常量 |
| 15 | `kDataMemAlignSize` | 常量 |
| 16 | `kElementCntUnknownShape` | 常量 |
| 17 | `kUnknownShapeMemSize` | 常量 |

### 保留在原位置的函数

以下函数不依赖 runtime，保留在 `graph_metadef/graph/utils/tensor_utils.h/cc`：

- `CreateShareTensor()` / `ShareTensor()` / `ShareTensorData()`
- `CopyTensor()`
- `GetSize()` / `SetSize()` / `GetWeightSize()` / `SetWeightSize()`
- `GetReuseInput()` / `SetReuseInput()`
- `GetOutputTensor()` / `SetOutputTensor()`
- `GetDeviceType()` / `SetDeviceType()`
- `GetInputTensor()` / `SetInputTensor()`
- `GetRealDimCnt()` / `SetRealDimCnt()`
- `GetReuseInputIndex()` / `SetReuseInputIndex()`
- `GetDataOffset()` / `SetDataOffset()`
- `GetRC()` / `SetRC()`
- `IsOriginShapeInited()`
- `CheckShapeByShapeRange()`
- `IsShapeEqual()`
- `IsMemorySizeCalcTypeAlwaysEmpty()`

---

## 头文件设计

### 新头文件 base/common/tensor_size_utils/tensor_size_utils.h

```cpp
#ifndef BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_
#define BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_

#include <vector>
#include "graph/attr_value_serializable.h"
#include "graph/def_types.h"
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
 */
int64_t GetPaddingSize();

/**
 * @brief Tensor memory size calculation utilities.
 */
class TensorSizeUtils {
 public:
  static graphStatus GetTensorMemorySizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
  static graphStatus GetTensorSizeInBytes(const GeTensorDesc &desc_temp, int64_t &size_temp);
  static graphStatus CalcTensorMemSize(const GeShape &shape, const Format format,
                                       const DataType data_type, int64_t &mem_size);
  static graphStatus CalcTensorMemSizeForNoTiling(const GeTensorDesc &tensor, const Format format,
                                                   const DataType data_type, int64_t &mem_size);
};

}  // namespace ge

#endif  // BASE_COMMON_TENSOR_SIZE_UTILS_TENSOR_SIZE_UTILS_H_
```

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

移除 runtime 链接：

```cmake
target_link_libraries(graph_base
    PRIVATE
        ...
        # 删除 runtime 链接 ← 解除依赖
        ...
)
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

| # | 文件 | 头文件修改 | 函数调用修改 |
|---|------|-----------|-------------|
| 1 | compiler/graph/preprocess/graph_prepare.cc | 改引用新头文件 | `TensorSizeUtils::` |
| 2 | compiler/graph/build/model_builder.cc | 同上 | 同上 |
| 3 | compiler/graph/build/model_data_info.cc | 同上 | 同上 |
| 4 | compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc | 同上 | 同上 |
| 5 | compiler/engines/rts_engine/ops_kernel_store/rts_ops_kernel_builder.cc | 同上 | 同上 |
| 6 | compiler/engines/rts_engine/ops_kernel_store/rts_ffts_plus_ops_kernel_builder.cc | 同上 | 同上 |
| 7 | compiler/engines/custom_engine/custom_ops_kernel_builder.cc | 同上 | 同上 |
| 8 | parser/parser/common/data_op_parser.cc | 同上 | 同上 |
| 9 | runtime/v1/hybrid/executor/hybrid_model_executor.cc | 同上 | 同上 |
| 10 | runtime/v1/hybrid/executor/hybrid_model_rt_v2_executor.cc | 同上 | 同上 |
| 11 | runtime/v1/hybrid/model/hybrid_model_builder.cc | 同上 | 同上 |
| 12 | runtime/v1/graph/manager/memory_api.cc | 同上 | 同上 |
| 13 | runtime/v1/graph/load/model_manager/model_args_manager.cc | 同上 | 同上 |
| 14 | runtime/v1/single_op/task/op_task.cc | 同上 | 同上 |
| 15 | base/graph/build/memory/var_mem_assign_util.cc | 同上 | 同上 |

---

## 单元测试变更

### 新建测试文件

`tests/base/ut/common/tensor_size_utils_unittest.cc`

测试内容：
- `GetPaddingSize()` 返回值有效性
- `GetPaddingSize()` 缓存机制
- `GetTensorMemorySizeInBytes()` 计算正确性
- `CalcTensorMemSize()` 各 format 计算正确性

### 修改现有测试文件

- `tests/graph_metadef/ut/graph/testcase/tensor_utils_unittest.cc`：删除已移动函数的测试
- `tests/graph_metadef/ut/graph/testcase/tensor_ut.cc`：移动 `GetPaddingSize` 相关测试

---

## 依赖关系变更对比

### 变更前

```
graph_base → tensor_utils.cc → GetPaddingSize() → rtGetSocSpec → runtime
                    ↑
              新增依赖 ❌
```

### 变更后

```
ge_common_base → tensor_size_utils.cc → GetPaddingSize() → rtGetSocSpec → runtime
                              ↑
                       原有依赖 ✅

graph_base → (不包含依赖 runtime 的代码) → 不链接 runtime ✅
```

---

## 实施步骤

### 步骤顺序

1. **创建新文件**
   - 创建 `base/common/tensor_size_utils.h`
   - 创建 `base/common/tensor_size_utils.cc`

2. **修改构建系统**
   - `base/CMakeLists.txt` 添加新源文件
   - `parser/parser/common/CMakeLists.txt` 新增依赖
   - `graph_metadef/graph/CMakeLists.txt` 移除 runtime 链接

3. **修改原文件**
   - `graph_metadef/graph/utils/tensor_utils.h` 删除已移动函数声明
   - `graph_metadef/graph/utils/tensor_utils.cc` 删除已移动函数实现

4. **修改所有调用点**
   - 15个调用文件修改头文件引用和函数调用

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
| 函数符号在新位置 | `nm libge_common_base.so` | 包含目标函数符号 |
| 函数符号不在旧位置 | `nm libgraph_base.so` | 不包含目标函数符号 |
| 单元测试通过 | 运行测试 | 所有 PASS |

---

## 风险与缓解措施

| 风险 | 影响 | 缓解措施 |
|------|------|---------|
| 头文件路径变更导致编译失败 | 高 | 逐模块修改，先编译验证再继续 |
| ABI 兼容性问题 | 中 | 保持函数签名不变 |
| 测试覆盖不足 | 低 | 移动现有测试到新位置 |
| 循环依赖 | 高 | ge_common_base 已依赖 graph_base，需验证无新增循环 |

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
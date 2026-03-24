# HCCL 和 nn_engine 内存对齐 A5 平台适配设计

## 背景

1. A5 之前的版本，算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. A5 版本，算子输出内存分配规则变更，只需要做 **32对齐**

通过 `rtGetSocSpec` 运行时接口查询平台的 `padding_size` 能力：
- 旧平台：`padding_size = 32`
- A5 平台：`padding_size = 0`

## 已完成适配

详见 `docs/superpowers/specs/2026-03-23-memory-alignment-a5-full-adaptation-design.md`，已完成以下模块的适配：
- `graph_metadef/graph/utils/tensor_utils.cc` - `GetTensorMemorySizeInBytes`
- `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` - `GetAlignedAndPaddingSize`
- `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` - `AlignOutputMemSize`
- `graph_metadef/exe_graph/lowering/shape_utils.cc` - `CalcAlignedSizeByShape`

## 本次适配范围

### HCCL 引擎模块

| 文件 | 函数 | 当前逻辑 |
|------|------|---------|
| `hcom_op_utils.cc` | `GetTensorMemSize` | `(size + 64 - 1) / 32 * 32` |
| `hcom_graph_optimizer.cc` | `CalcHCCLOutputMemSize` | `(size + 64 - 1) / 32 * 32` |
| `auto_tuning_hcom_graph_optimizer.cc` | `CalcHCCLOutputMemSize` | `(size + 64 - 1) / 32 * 32` |
| `ops_kernel_builder_base.cc` | `CalcHCCLOutputMemSize` | `(size + 64 - 1) / 32 * 32` |

### nn_engine 模块

| 文件 | 函数 | 当前逻辑 |
|------|------|---------|
| `tensor_compute_util.cc` | `GetTensorSizeByDataType` | 32对齐 + 32 |
| `tensor_compute_util.cc` | `CalcTensorSize` | 调用 `GetTensorSizeByDataType` |

## 设计方案

### 模块策略

- **HCCL 模块**：在 `hcom_op_utils.h` 中提取公共函数，统一管理 padding_size 查询
- **nn_engine 模块**：独立实现缓存，保持模块独立性

### 对齐计算公式

**重要说明：** HCCL 和 nn_engine 使用不同的对齐公式，这是**现有的行为差异**。本次适配保持各自风格，只将固定的 32 改为动态 padding_size。

#### HCCL 公式（一次性对齐）

```cpp
append_size = 32 + padding_size  // 合并计算
aligned_size = ((size + append_size - 1) / 32) * 32
```

当前实现：`((size + 64 - 1) / 32) * 32`（固定 padding_size=32）

#### nn_engine 公式（先对齐后加 padding）

```cpp
aligned_size = ((size + 32 - 1) / 32) * 32  // 先对齐
final_size = aligned_size + padding_size     // 后加 padding
```

当前实现：`((size + 31) / 32) * 32 + 32`（固定 padding_size=32）

#### 行为差异分析

| size | padding_size | HCCL 结果 | nn_engine 结果 | 差异 |
|------|-------------|-----------|----------------|------|
| 33   | 32          | 96        | 96             | 相同 |
| 64   | 32          | 128       | 96             | 不同 |
| 33   | 0           | 64        | 64             | 相同 |
| 64   | 0           | 64        | 64             | 相同 |
| 33   | 16          | 80        | 80             | 相同 |
| 64   | 16          | 96        | 80             | 不同 |

**结论：** 两种公式在 padding_size=32 时结果有时相同有时不同（取决于 size），在 padding_size=0 时完全相同。这是模块各自的实现选择，本次适配不做统一。

### 平台配置示例

| 平台 | padding_size | 实际对齐规则 |
|------|-------------|-------------|
| Ascend910B | 32 | 32对齐+32 |
| Ascend910B3 | 32 | 32对齐+32 |
| Ascend035B | 16 | 32对齐+16 |
| A5 平台 | 0 | 仅32对齐 |

## 详细设计

### 1. HCCL 公共函数

**文件：** `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.h`

**新增声明：**

```cpp
class HcomOpUtils {
public:
  // 新增：获取平台 padding_size
  static HcclResult GetPaddingSizeFromSocSpec(int64_t &padding_size);
  // ... 其他已有函数
};
```

**实现文件：** `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc`

```cpp
#include "runtime/rt_external.h"
#include <mutex>

namespace {
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;  // 默认值

static HcclResult QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    HCCL_ERROR("[Get][PaddingSize] rtGetSocSpec failed, ret=%d", ret);
    return HCCL_E_PARA;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    HCCL_ERROR("[Get][PaddingSize] Invalid padding_size value: %s", padding_size_str);
    return HCCL_E_PARA;
  }

  if (padding_size < 0) {
    HCCL_ERROR("[Get][PaddingSize] padding_size %" PRId64 " is negative", padding_size);
    return HCCL_E_PARA;
  }

  return HCCL_SUCCESS;
}
}  // namespace

HcclResult HcomOpUtils::GetPaddingSizeFromSocSpec(int64_t &padding_size) {
  std::call_once(g_padding_size_flag, []() {
    int64_t queried_padding_size = 32;
    if (QueryPaddingSizeFromSocSpec(queried_padding_size) != HCCL_SUCCESS) {
      // 查询失败，使用默认值 32
      HCCL_WARN("[Get][PaddingSize] Query failed, using default value 32");
      queried_padding_size = 32;
    }
    g_cached_padding_size = queried_padding_size;
  });
  padding_size = g_cached_padding_size;
  return HCCL_SUCCESS;
}
```

### 2. HcomOpUtils::GetTensorMemSize 适配

**文件：** `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc`

```cpp
HcclResult HcomOpUtils::GetTensorMemSize(const ge::GeTensorDesc &tensorDesc, uint64_t &memSize) {
  // 获取 padding_size
  int64_t padding_size = 0;
  HcclResult ret = GetPaddingSizeFromSocSpec(padding_size);
  if (ret != HCCL_SUCCESS) {
    return ret;
  }

  auto shape = tensorDesc.GetShape();
  auto format = tensorDesc.GetFormat();
  auto dataType = tensorDesc.GetDataType();
  int64_t size = 0;
  bool bErr = (ge::GRAPH_SUCCESS != ge::TensorUtils::CalcTensorMemSize(shape, format, dataType, size));
  CHK_PRT_RET((bErr) || (size < 0),
              HCCL_ERROR("[Get][TensorMemSize]In GetTensorMemSize, CalcTensorMemSize"
                         "failed, Format[%d], dataType[%d], size[%lld]",
                         format, dataType, size),
              HCCL_E_PARA);

  // 计算对齐后的内存大小：32对齐 + padding_size
  constexpr u32 memoryAlignSize = 32;
  const int64_t append_size = memoryAlignSize + padding_size;
  memSize = ((size + append_size - 1) / memoryAlignSize) * memoryAlignSize;
  return HCCL_SUCCESS;
}
```

### 3. HcomGraphOptimizer::CalcHCCLOutputMemSize 适配

**文件：** `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc`

```cpp
HcclResult HcomGraphOptimizer::CalcHCCLOutputMemSize(const std::string &sCollectiveType, int64_t &memSize) {
  HCCL_DEBUG("[HcomGraphOptimizer][CalcHCCLOutputMemSize] sCollectiveType[%s] memSize[%lld]",
             sCollectiveType.c_str(), memSize);

  int64_t padding_size = 0;
  HcclResult ret = HcomOpUtils::GetPaddingSizeFromSocSpec(padding_size);
  if (ret != HCCL_SUCCESS) {
    return ret;
  }

  constexpr u32 MEMORY_ALIGN_SIZE = 32;
  const int64_t append_size = MEMORY_ALIGN_SIZE + padding_size;
  memSize = ((memSize + append_size - 1) / MEMORY_ALIGN_SIZE) * MEMORY_ALIGN_SIZE;
  return HCCL_SUCCESS;
}
```

### 4. AutoTuningHcomGraphOptimizer::CalcHCCLOutputMemSize 适配

**文件：** `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/auto_tuning/auto_tuning_hcom_graph_optimizer.cc`

```cpp
HcclResult AutoTuningHcomGraphOptimizer::CalcHCCLOutputMemSize(const std::string &sCollectiveType, int64_t &memSize) {
  HCCL_DEBUG("[HcomGraphOptimizer][CalcHCCLOutputMemSize] sCollectiveType[%s] memSize[%lld]",
             sCollectiveType.c_str(), memSize);

  int64_t padding_size = 0;
  HcclResult ret = HcomOpUtils::GetPaddingSizeFromSocSpec(padding_size);
  if (ret != HCCL_SUCCESS) {
    return ret;
  }

  constexpr u32 MEMORY_ALIGN_SIZE = 32;
  const int64_t append_size = MEMORY_ALIGN_SIZE + padding_size;
  memSize = ((memSize + append_size - 1) / MEMORY_ALIGN_SIZE) * MEMORY_ALIGN_SIZE;
  return HCCL_SUCCESS;
}
```

### 5. HCCLOpsKernelBuilder::CalcHCCLOutputMemSize 适配

**文件：** `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/ops_kernel_builder_base.cc`

```cpp
HcclResult HCCLOpsKernelBuilder::CalcHCCLOutputMemSize(const std::string &sCollectiveType, int64_t &memSize) {
  HCCL_DEBUG("[HCCLOpsKernelBuilder][CalcHCCLOutputMemSize] sCollectiveType[%s], memSize[%lld]",
             sCollectiveType.c_str(), memSize);

  int64_t padding_size = 0;
  HcclResult ret = HcomOpUtils::GetPaddingSizeFromSocSpec(padding_size);
  if (ret != HCCL_SUCCESS) {
    return ret;
  }

  constexpr u32 MEMORY_ALIGN_SIZE = 32;
  const int64_t append_size = MEMORY_ALIGN_SIZE + padding_size;
  memSize = ((memSize + append_size - 1) / MEMORY_ALIGN_SIZE) * MEMORY_ALIGN_SIZE;
  return HCCL_SUCCESS;
}
```

### 6. TensorComputeUtil::GetTensorSizeByDataType 适配

**文件：** `compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc`

**新增头文件：**

```cpp
#include "runtime/rt_external.h"
#include <mutex>
```

**新增缓存函数：**

```cpp
namespace {
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;

static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    FE_LOGW("rtGetSocSpec failed, ret=%d", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    FE_LOGW("Invalid padding_size value: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    FE_LOGW("padding_size %" PRId64 " is negative", padding_size);
    return false;
  }

  return true;
}

static int64_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = 32;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = 32;  // 使用默认值
      FE_LOGW("Query padding_size failed, using default value 32");
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
}  // namespace
```

**修改 GetTensorSizeByDataType 函数：**

```cpp
Status TensorComputeUtil::GetTensorSizeByDataType(int64_t &element_cnt, ge::DataType &data_type,
                                                   int64_t &tensor_size, int32_t &output_real_calc_flag) {
  FE_LOGD("The element count is %ld, and the data type is %s.", element_cnt,
          ge::TypeUtils::DataTypeToSerialString(data_type).c_str());
  if (element_cnt <= 0) {
    REPORT_FE_ERROR("[SubGraphOpt][CalcTensorSize][GetTensorSize] The count of element should be nonnegative integer.");
    return FAILED;
  }
  tensor_size = ge::GetSizeInBytes(element_cnt, data_type);
  if (tensor_size < 0) {
    REPORT_FE_ERROR("GetSizeInBytes operation failed!");
    return FAILED;
  }
  if (!output_real_calc_flag) {
    const int64_t padding_size = GetPaddingSizeFromSocSpec();
    tensor_size = (tensor_size + DATA_MEMORY_ALIGN_SIZE - 1) / DATA_MEMORY_ALIGN_SIZE;
    FE_MUL_OVERFLOW(tensor_size, DATA_MEMORY_ALIGN_SIZE, tensor_size);
    tensor_size += padding_size;  // 使用动态 padding_size
  }

  return SUCCESS;
}
```

## 设计决策

| 决策项 | 选择 | 原因 |
|--------|------|------|
| HCCL 公共函数位置 | `hcom_op_utils.h` | 已有工具类，适合放置公共函数 |
| HCCL 查询失败处理 | 缓存默认值 32，返回成功 | 保证系统可用性 |
| nn_engine 缓存策略 | 独立缓存 | 模块独立，错误码类型不同 |
| 缓存机制 | `std::call_once` | 与之前适配一致 |
| 溢出检查 | 保持现有逻辑 | 各函数已有溢出检查 |
| 对齐公式 | 保持各模块现有风格 | HCCL 和 nn_engine 历史上使用不同公式，不做统一 |

## 测试要点

1. 验证 padding_size=32 时行为与之前一致
2. 验证 padding_size=0 时仅做32对齐
3. 验证 `std::call_once` 只查询一次
4. 验证查询失败时使用默认值32
5. 各模块独立测试缓存正确性
6. 验证 HCCL 公共函数被正确调用
7. 验证 Ascend035B 平台（padding_size=16）的计算结果符合各模块预期
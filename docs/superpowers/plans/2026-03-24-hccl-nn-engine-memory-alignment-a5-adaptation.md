# HCCL 和 nn_engine 内存对齐 A5 适配实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 适配 HCCL 引擎和 nn_engine 的内存对齐函数，支持 A5 平台的动态 padding_size 查询。

**架构：** HCCL 模块在 hcom_op_utils.h 提取公共函数 GetPaddingSizeFromSocSpec，各 CalcHCCLOutputMemSize 函数调用此公共函数；nn_engine 模块独立实现缓存。

**技术栈：** C++、rtGetSocSpec 运行时接口、std::call_once 缓存机制

---

## 文件结构

### 修改文件

| 文件 | 职责 |
|------|------|
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.h` | 新增 GetPaddingSizeFromSocSpec 函数声明 |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc` | 实现 GetPaddingSizeFromSocSpec，修改 GetTensorMemSize |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc` | 修改 CalcHCCLOutputMemSize |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/auto_tuning/auto_tuning_hcom_graph_optimizer.cc` | 修改 CalcHCCLOutputMemSize |
| `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/ops_kernel_builder_base.cc` | 修改 CalcHCCLOutputMemSize |
| `compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc` | 新增缓存函数，修改 GetTensorSizeByDataType |

---

## 任务 1：HCCL 公共函数 - GetPaddingSizeFromSocSpec

**文件：**
- 修改：`compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.h:92`（在 GetTensorMemSize 声明前添加新声明）
- 修改：`compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc:11-24`（添加头文件和缓存函数）

- [ ] **步骤 1：在 hcom_op_utils.h 添加函数声明**

在 `GetTensorMemSize` 声明前添加：

```cpp
  static HcclResult GetPaddingSizeFromSocSpec(int64_t &padding_size);
```

- [ ] **步骤 2：在 hcom_op_utils.cc 添加头文件**

在文件顶部的 `#include` 区域添加：

```cpp
#include "runtime/rt_external.h"
#include <mutex>
#include <cerrno>
```

- [ ] **步骤 3：在 hcom_op_utils.cc 添加缓存函数实现**

在 `namespace hccl {` 之后、第一个函数定义之前添加：

```cpp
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
```

- [ ] **步骤 4：实现 GetPaddingSizeFromSocSpec 函数**

在 `QueryPaddingSizeFromSocSpec` 之后添加：

```cpp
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

- [ ] **步骤 5：Commit**

```bash
git add compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.h
git add compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc
git commit -m "feat(hccl): add GetPaddingSizeFromSocSpec public function

Add padding_size query function for A5 platform memory alignment.
Uses std::call_once for thread-safe caching with default value 32."
```

---

## 任务 2：修改 HcomOpUtils::GetTensorMemSize

**文件：**
- 修改：`compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc:169-184`

- [ ] **步骤 1：修改 GetTensorMemSize 函数**

将现有函数修改为：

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

- [ ] **步骤 2：Commit**

```bash
git add compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc
git commit -m "feat(hccl): adapt GetTensorMemSize for A5 platform

Use dynamic padding_size from GetPaddingSizeFromSocSpec instead of
fixed 32 for memory alignment calculation."
```

---

## 任务 3：修改 HcomGraphOptimizer::CalcHCCLOutputMemSize

**文件：**
- 修改：`compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc:1108-1116`

- [ ] **步骤 1：添加头文件**

在文件顶部的 `#include` 区域检查是否已包含 `hcom_op_utils.h`。如果没有，添加：

```cpp
#include "hcom_op_utils.h"
```

- [ ] **步骤 2：修改 CalcHCCLOutputMemSize 函数**

将现有函数修改为：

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

- [ ] **步骤 3：Commit**

```bash
git add compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc
git commit -m "feat(hccl): adapt HcomGraphOptimizer::CalcHCCLOutputMemSize for A5

Use dynamic padding_size from GetPaddingSizeFromSocSpec instead of
fixed MEMORY_ALIGN_RATIO=2 for memory alignment calculation."
```

---

## 任务 4：修改 AutoTuningHcomGraphOptimizer::CalcHCCLOutputMemSize

**文件：**
- 修改：`compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/auto_tuning/auto_tuning_hcom_graph_optimizer.cc:152-160`

- [ ] **步骤 1：添加头文件**

在文件顶部的 `#include` 区域检查是否已包含 `hcom_op_utils.h`。如果没有，添加：

```cpp
#include "hcom_op_utils.h"
```

- [ ] **步骤 2：修改 CalcHCCLOutputMemSize 函数**

将现有函数修改为：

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

- [ ] **步骤 3：Commit**

```bash
git add compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/auto_tuning/auto_tuning_hcom_graph_optimizer.cc
git commit -m "feat(hccl): adapt AutoTuningHcomGraphOptimizer::CalcHCCLOutputMemSize for A5

Use dynamic padding_size from GetPaddingSizeFromSocSpec instead of
fixed MEMORY_ALIGN_RATIO=2 for memory alignment calculation."
```

---

## 任务 5：修改 HCCLOpsKernelBuilder::CalcHCCLOutputMemSize

**文件：**
- 修改：`compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/ops_kernel_builder_base.cc:91-99`

- [ ] **步骤 1：添加头文件**

在文件顶部的 `#include` 区域检查是否已包含 `hcom_op_utils.h`。如果没有，添加：

```cpp
#include "hcom_op_utils.h"
```

- [ ] **步骤 2：修改 CalcHCCLOutputMemSize 函数**

将现有函数修改为：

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

- [ ] **步骤 3：Commit**

```bash
git add compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/ops_kernel_builder_base.cc
git commit -m "feat(hccl): adapt HCCLOpsKernelBuilder::CalcHCCLOutputMemSize for A5

Use dynamic padding_size from GetPaddingSizeFromSocSpec instead of
fixed MEMORY_ALIGN_RATIO=2 for memory alignment calculation."
```

---

## 任务 6：修改 TensorComputeUtil::GetTensorSizeByDataType

**文件：**
- 修改：`compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc`

- [ ] **步骤 1：添加头文件**

在文件顶部的 `#include` 区域添加：

```cpp
#include "runtime/rt_external.h"
#include <mutex>
#include <cerrno>
```

- [ ] **步骤 2：添加缓存函数**

在 `namespace fe {` 之后、第一个函数定义之前添加：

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

- [ ] **步骤 3：修改 GetTensorSizeByDataType 函数**

将现有函数修改为：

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

- [ ] **步骤 4：Commit**

```bash
git add compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc
git commit -m "feat(nn_engine): adapt TensorComputeUtil::GetTensorSizeByDataType for A5

Add local padding_size query with std::call_once cache.
Use dynamic padding_size instead of fixed DATA_MEMORY_ALIGN_SIZE
for the final padding addition."
```

---

## 任务 7：编译验证

**目标：** 确保所有修改的文件能正常编译。

- [ ] **步骤 1：编译 HCCL 模块**

```bash
# 编译 HCCL 引擎模块
./build.sh --target=hccl_engine
```

预期：编译成功，无错误。

- [ ] **步骤 2：编译 nn_engine 模块**

```bash
# 编译 nn_engine 模块
./build.sh --target=nn_engine
```

预期：编译成功，无错误。

- [ ] **步骤 3：全量编译验证**

```bash
# 执行全量编译
./build.sh
```

预期：编译成功，无错误。

- [ ] **步骤 4：Commit（如有修复）**

如果编译过程中发现问题并修复：

```bash
git add <修改的文件>
git commit -m "fix: resolve compilation errors in memory alignment adaptation"
```

---

## 任务 8：更新 todolist.md

**目标：** 更新 `docs/superpowers/todolist.md` 标记任务已完成。

- [ ] **步骤 1：更新 todolist.md**

将当前任务标记为已完成，或添加完成说明。

- [ ] **步骤 2：Commit**

```bash
git add docs/superpowers/todolist.md
git commit -m "docs: mark HCCL and nn_engine memory alignment tasks as completed"
```
# padding_size 动态查询代码优化 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 修复 padding_size 动态查询代码的日志级别、类型定义不一致和超大函数问题。

**架构：** 修改 6 个 .cc 文件，将错误日志改为警告日志，根据上下文调整 padding_size 类型定义，拆分 NpuMemoryAllocator::Allocate() 超大函数。

**技术栈：** C++, CANN

---

## 文件结构

| 文件 | 职责 |
|------|------|
| `runtime/v1/hybrid/common/npu_memory_allocator.cc` | 日志级别、类型定义(size_t)、函数拆分 |
| `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp` | 日志级别、类型定义(size_t) |
| `graph_metadef/graph/utils/tensor_utils.cc` | 日志级别 |
| `runtime/v1/hybrid/model/infer/node_shape_infer.cc` | 日志级别 |
| `graph_metadef/exe_graph/lowering/shape_utils.cc` | 日志级别、类型定义(uint64_t) |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | 日志级别 |

---

### 任务 1：修改 npu_memory_allocator.cc

**文件：**
- 修改：`runtime/v1/hybrid/common/npu_memory_allocator.cc`

#### 1.1 修改 QueryPaddingSizeFromSocSpec 日志级别

- [ ] **步骤 1：修改日志级别为 GELOGW**

修改第 30-54 行，将 `GELOGE` 改为 `GELOGW`：

```cpp
static bool QueryPaddingSizeFromSocSpec(size_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<size_t>(strtoull(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  return true;
}
```

#### 1.2 修改 GetPaddingSizeFromSocSpec 类型定义

- [ ] **步骤 2：修改类型定义为 size_t**

```cpp
static size_t GetPaddingSizeFromSocSpec() {
  static std::once_flag g_padding_size_flag;
  static size_t g_cached_padding_size = 0U;

  std::call_once(g_padding_size_flag, []() {
    size_t padding_size = kAlignSize;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = kAlignSize;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
```

#### 1.3 添加 AllocateHbmBuffer 匿名函数

- [ ] **步骤 3：在 GetPaddingSizeFromSocSpec 后添加 AllocateHbmBuffer 函数**

```cpp
static void *AllocateHbmBuffer(const NpuMemoryAllocator &allocator,
                               const size_t size,
                               const AllocationAttr *const attr,
                               size_t &allocate_size) {
  void *try_reuse_addr = nullptr;
  int32_t padding = kDefaultPadding;
  bool user_specified_padding = false;
  if (attr != nullptr) {
    try_reuse_addr = attr->try_reuse_addr_;
    if (attr->padding_ > 0) {
      padding = attr->padding_;
      user_specified_padding = true;
    }
  }

  if (user_specified_padding) {
    allocate_size = ((size + (kPaddingUnit * static_cast<size_t>(padding)) - 1U) /
                     static_cast<size_t>(padding)) * static_cast<size_t>(padding);
    GELOGD("Padding size [%zu] by user specified %d. final size = [%zu].", size, padding, allocate_size);
  } else {
    const size_t platform_padding = GetPaddingSizeFromSocSpec();
    const size_t append_size = kAlignSize + platform_padding;
    allocate_size = ((size + append_size - 1U) / kAlignSize) * kAlignSize;
    GELOGD("Padding size [%zu] by platform padding [%zu]. final size = [%zu].", size, platform_padding, allocate_size);
  }

  void *buffer = allocator.AllocateCachingMem(allocate_size, try_reuse_addr);
  if (buffer == nullptr) {
    (void)allocator.TryFreeAndMalloc(allocate_size, &buffer);
  }
  return buffer;
}
```

#### 1.4 重构 Allocate 函数

- [ ] **步骤 4：重构 Allocate 函数调用 AllocateHbmBuffer**

注意：`allocate_size` 在 HBM 分支中使用 `size_t` 类型，与 `AllocateHbmBuffer` 参数类型一致。

```cpp
void *NpuMemoryAllocator::Allocate(const uint64_t size, const AllocationAttr *const attr) const {
  MemStorageType mem_type = MemStorageType::HBM;
  if (device_id_ == kDeviceIdHost) {
    mem_type = MemStorageType::HOST_DDR;
  } else if (attr != nullptr) {
    mem_type = attr->mem_type_;
  }

  if (size == 0U) {
    GELOGE(MEMALLOC_FAILED, "[Check][Param]Memory size is 0, device_id = %u, size = %" PRIu64 ".",
           device_id_, size);
    REPORT_INNER_ERR_MSG("E19999", "Memory size is 0, device_id = %u, size = %" PRIu64 ".", device_id_, size);
    return nullptr;
  }

  void *buffer = nullptr;
  if (mem_type == MemStorageType::RDMA_HBM) {
    buffer = MemManager::Instance().RdmaPoolInstance(RT_MEMORY_HBM).Malloc(size, device_id_);
  } else if (mem_type == MemStorageType::HOST_DDR) {
    buffer = MemManager::Instance().HostMemInstance(RT_MEMORY_HBM).Malloc(size);
  } else if (mem_type == MemStorageType::HOST_SVM) {
    buffer = PtrToPtr<void, uint8_t>(MemoryAllocator(RT_MEMORY_HOST_SVM).MallocMemory("svm", size));
  } else {
    if (size > kMaxHbmMemorySize) {
      GELOGE(PARAM_INVALID, "[Check][Param]Invalid HBM memory size: %" PRIu64 " bigger than limit:%" PRIu64 ".",
             size, kMaxHbmMemorySize);
      REPORT_INNER_ERR_MSG("E19999", "Invalid HBM memory size: %" PRIu64 " bigger than limit:%" PRIu64 ".",
                           size, kMaxHbmMemorySize);
      return nullptr;
    }
    size_t allocate_size = static_cast<size_t>(size);
    buffer = AllocateHbmBuffer(*this, allocate_size, attr, allocate_size);
    if (buffer == nullptr) {
      GELOGE(MEMALLOC_FAILED, "[Malloc][Memory] Failed, device_id = %u, size = %zu",
             device_id_, allocate_size);
      REPORT_INNER_ERR_MSG("E19999", "malloc memory failed, device_id = %u, size = %zu",
                           device_id_, allocate_size);
      return nullptr;
    }
    GELOGI("Allocating buffer of size %zu successfully. device_id = %u, address = %p",
           allocate_size, device_id_, buffer);
    return buffer;
  }

  if (buffer == nullptr) {
    GELOGE(MEMALLOC_FAILED, "[Malloc][Memory] Failed, device_id = %u, size = %" PRIu64,
           device_id_, size);
    REPORT_INNER_ERR_MSG("E19999", "malloc memory failed, device_id = %u, size = %" PRIu64 "",
                         device_id_, size);
    return nullptr;
  }

  GELOGI("Allocating buffer of size %" PRIu64 " successfully. device_id = %u, address = %p",
         size, device_id_, buffer);
  return buffer;
}
```

- [ ] **步骤 5：Commit**

```bash
git add runtime/v1/hybrid/common/npu_memory_allocator.cc
git commit -m "fix(npu_memory_allocator): 优化 padding_size 查询代码

- 将 QueryPaddingSizeFromSocSpec 错误日志改为警告日志
- 调整 padding_size 类型为 size_t 与上下文一致
- 提取 AllocateHbmBuffer 函数拆分超大 Allocate 函数"
```

---

### 任务 2：修改 stream_executor.cpp

**文件：**
- 修改：`api/acl/acl_op_executor/single_op/executor/stream_executor.cpp`

#### 2.1 修改 QueryPaddingSizeFromSocSpec 日志级别和类型

- [ ] **步骤 1：修改日志级别和类型定义**

修改第 28-66 行：

```cpp
static bool QueryPaddingSizeFromSocSpec(size_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    ACL_LOG_WARNING("[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<size_t>(strtoull(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    ACL_LOG_WARNING("[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  return true;
}

static size_t GetPaddingSizeFromSocSpec() {
  static std::once_flag g_padding_size_flag;
  static size_t g_cached_padding_size = 0U;

  std::call_once(g_padding_size_flag, []() {
    size_t padding_size = DATA_MEMORY_ALIGN_SIZE;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = DATA_MEMORY_ALIGN_SIZE;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
```

#### 2.2 修改 GetAlignedAndPaddingSize 函数

- [ ] **步骤 2：移除 static_cast**

```cpp
aclError GetAlignedAndPaddingSize(const size_t size, const bool isPadding, size_t &alignedSize)
{
  if ((size + (DATA_MEMORY_ALIGN_SIZE * 2UL)) < size) {
    ACL_LOG_INNER_ERROR("[Check][Size]size too large: %zu", size);
    return ACL_ERROR_INVALID_PARAM;
  }

  const size_t padding_size = GetPaddingSizeFromSocSpec();
  const size_t appendSize = isPadding ? (DATA_MEMORY_ALIGN_SIZE + padding_size)
                                      : DATA_MEMORY_ALIGN_SIZE;
  alignedSize = (size + appendSize - 1UL) / DATA_MEMORY_ALIGN_SIZE * DATA_MEMORY_ALIGN_SIZE;
  return ACL_SUCCESS;
}
```

- [ ] **步骤 3：Commit**

```bash
git add api/acl/acl_op_executor/single_op/executor/stream_executor.cpp
git commit -m "fix(stream_executor): 优化 padding_size 查询代码

- 将 ACL_LOG_INNER_ERROR 改为 ACL_LOG_WARNING
- 调整 padding_size 类型为 size_t 与上下文一致
- 移除不必要的 static_cast"
```

---

### 任务 3：修改 tensor_utils.cc

**文件：**
- 修改：`graph_metadef/graph/utils/tensor_utils.cc`

#### 3.1 修改 QueryPaddingSizeFromSocSpec 日志级别

- [ ] **步骤 1：修改日志级别为 GELOGW**

修改第 44-68 行：

```cpp
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    GELOGW("[Check][PaddingSize] padding_size is negative: %" PRId64, padding_size);
    return false;
  }

  return true;
}
```

- [ ] **步骤 2：Commit**

```bash
git add graph_metadef/graph/utils/tensor_utils.cc
git commit -m "fix(tensor_utils): 将 QueryPaddingSizeFromSocSpec 错误日志改为警告日志"
```

---

### 任务 4：修改 node_shape_infer.cc

**文件：**
- 修改：`runtime/v1/hybrid/model/infer/node_shape_infer.cc`

#### 4.1 修改 QueryPaddingSizeFromSocSpec 日志级别

- [ ] **步骤 1：修改日志级别为 GELOGW**

修改第 27-51 行：

```cpp
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    GELOGW("[Check][PaddingSize] padding_size is negative: %" PRId64, padding_size);
    return false;
  }

  return true;
}
```

- [ ] **步骤 2：Commit**

```bash
git add runtime/v1/hybrid/model/infer/node_shape_infer.cc
git commit -m "fix(node_shape_infer): 将 QueryPaddingSizeFromSocSpec 错误日志改为警告日志"
```

---

### 任务 5：修改 shape_utils.cc

**文件：**
- 修改：`graph_metadef/exe_graph/lowering/shape_utils.cc`

#### 5.1 修改 QueryPaddingSizeFromSocSpec 日志级别和类型

- [ ] **步骤 1：修改日志级别和类型定义**

修改第 22-61 行：

```cpp
static bool QueryPaddingSizeFromSocSpec(uint64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<uint64_t>(strtoull(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  return true;
}

static uint64_t GetPaddingSizeFromSocSpec() {
  static std::once_flag g_padding_size_flag;
  static uint64_t g_cached_padding_size = 0U;

  std::call_once(g_padding_size_flag, []() {
    constexpr uint64_t kAlignBytes = 32U;
    uint64_t padding_size = kAlignBytes;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = kAlignBytes;
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
```

#### 5.2 修改 CalcAlignedSizeByShape 函数

- [ ] **步骤 2：移除 static_cast**

```cpp
ge::graphStatus CalcAlignedSizeByShape(const Shape &shape, ge::DataType data_type, uint64_t &ret_tensor_size) {
  constexpr uint64_t kAlignBytes = 32U;
  auto shape_size = shape.GetShapeSize();
  int64_t cal_size = 0;
  if (data_type == ge::DT_STRING) {
    uint32_t type_size = 0U;
    GE_ASSERT_TRUE(ge::TypeUtils::GetDataTypeLength(data_type, type_size));
    if (ge::MulOverflow(shape_size, static_cast<int64_t>(type_size), cal_size)) {
      GELOGE(ge::GRAPH_FAILED, "[Calc][TensorSizeByShape] shape_size[%ld] multiplied by type_size[%u] overflowed!",
             shape_size, type_size);
      return ge::GRAPH_FAILED;
    }
  } else {
    cal_size = ge::GetSizeInBytes(shape_size, data_type);
  }
  if (cal_size < 0) {
    GELOGE(ge::GRAPH_FAILED, "[Calc][TensorSizeByShape] shape_size[%" PRId64 "] data_type[%s] failed", shape_size,
           ge::TypeUtils::DataTypeToSerialString(data_type).c_str());
    return ge::GRAPH_FAILED;
  }

  const uint64_t padding_size = GetPaddingSizeFromSocSpec();
  ret_tensor_size = ge::RoundUp(static_cast<uint64_t>(cal_size), kAlignBytes) + padding_size;
  return ge::GRAPH_SUCCESS;
}
```

- [ ] **步骤 3：Commit**

```bash
git add graph_metadef/exe_graph/lowering/shape_utils.cc
git commit -m "fix(shape_utils): 优化 padding_size 查询代码

- 将 GELOGE 改为 GELOGW
- 调整 padding_size 类型为 uint64_t 与上下文一致
- 移除不必要的 static_cast"
```

---

### 任务 6：修改 ge_local_ops_kernel_builder.cc

**文件：**
- 修改：`compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc`

#### 6.1 修改 QueryPaddingSizeFromSocSpec 日志级别

- [ ] **步骤 1：修改日志级别为 GELOGW**

修改第 43-67 行：

```cpp
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    GELOGW("[Query][PaddingSize] rtGetSocSpec failed, ret=0x%X", ret);
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    GELOGW("[Parse][PaddingSize] Invalid padding_size string: %s", padding_size_str);
    return false;
  }

  if (padding_size < 0) {
    GELOGW("[Check][PaddingSize] padding_size is negative: %" PRId64, padding_size);
    return false;
  }

  return true;
}
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc
git commit -m "fix(ge_local_ops_kernel_builder): 将 QueryPaddingSizeFromSocSpec 错误日志改为警告日志"
```

---

### 任务 7：编译验证

- [ ] **步骤 1：运行编译**

```bash
source /home/hua/Ascend/cann/set_env.sh && bash build.sh
```

预期：编译成功，无错误

---

### 任务 8：更新 todolist.md

**文件：**
- 修改：`docs/todolist.md`

- [ ] **步骤 1：标记任务完成**

将文档内容更新为已解决状态或删除已完成的问题条目。

- [ ] **步骤 2：Commit**

```bash
git add docs/todolist.md
git commit -m "docs: 更新 todolist 标记 padding_size 优化已完成"
```

---

## 验证清单

- [ ] 所有 6 个文件编译通过
- [ ] 日志级别正确修改为警告
- [ ] 类型定义与上下文一致
- [ ] `NpuMemoryAllocator::Allocate()` 函数行数 < 50 行

验证命令：
```bash
# 验证 Allocate 函数行数
awk '/^void \*NpuMemoryAllocator::Allocate/,/^}$/' runtime/v1/hybrid/common/npu_memory_allocator.cc | wc -l
```

- [ ] `AllocateHbmBuffer` 函数行数 < 50 行

验证命令：
```bash
# 验证 AllocateHbmBuffer 函数行数
awk '/^static void \*AllocateHbmBuffer/,/^}$/' runtime/v1/hybrid/common/npu_memory_allocator.cc | wc -l
```
# padding_size 动态查询适配设计文档

## 背景

### 平台差异

1. **A5 之前的版本**：算子输出内存分配规则为 **32对齐后再加32** 作为分配大小
2. **A5 版本**：算子输出内存分配规则变更，只需要做 **32对齐**

### 解决方案

通过 `rtGetSocSpec` 运行时接口查询平台的 `padding_size` 能力：
- 旧平台：`padding_size = 32`
- A5 平台：`padding_size = 0`

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    rtGetSocSpec API                         │
│              (查询平台 padding_size)                         │
└─────────────────────┬───────────────────────────────────────┘
                      │
    ┌─────────────────┼─────────────────┐
    │                 │                 │
    ▼                 ▼                 ▼
┌─────────┐    ┌─────────────┐    ┌─────────────┐
│ ACL模块 │    │  HCCL模块   │    │ Graph模块   │
│ stream_ │    │ hcom_op_    │    │ tensor_     │
│ executor│    │ utils       │    │ utils       │
└─────────┘    └─────────────┘    └─────────────┘
     │                │                 │
     ▼                ▼                 ▼
  各模块独立的 QueryPaddingSizeFromSocSpec 实现
  (核心逻辑统一，日志使用各自模块的宏)
```

---

## 修改点汇总

| 状态 | 模块 | 文件:行号 | 接口/函数 | 说明 |
|------|------|-----------|-----------|------|
| ✅ 已适配 | ACL | `api/acl/acl_op_executor/single_op/executor/stream_executor.cpp:26-78` | `GetAlignedAndPaddingSize` | 单算子执行器内存分配 |
| ✅ 已适配 | HCCL | `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.h:92` | `GetPaddingSizeFromSocSpec` | 定义公共接口 |
| ✅ 已适配 | HCCL | `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_op_utils.cc:43-82, 217-241` | `QueryPaddingSizeFromSocSpec`, `GetTensorMemSize` | 集合通信算子内存分配 |
| ✅ 已适配 | HCCL | `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/auto_tuning/auto_tuning_hcom_graph_optimizer.cc:150-167` | `CalcHCCLOutputMemSize` | 自动调优内存计算 |
| ✅ 已适配 | HCCL | `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_graph_optimizer.cc:1106-1122` | `CalcHCCLOutputMemSize` | HCOM图优化内存计算 |
| ✅ 已适配 | HCCL | `compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/ops_kernel_builder_base.cc:92-107` | `CalcHCCLOutputMemSize` | 算子内核构建内存计算 |
| ✅ 已适配 | NN Engine | `compiler/engines/nn_engine/utils/param_calculate/tensor_compute_util.cc:26-65, 129-132` | `GetPaddingSizeFromSocSpec`, `GetTensorSizeByDataType` | 张量计算内存计算 |
| ✅ 已适配 | Local Engine | `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc:40-81` | `AlignOutputMemSize` | 本地算子内存计算 |
| ✅ 已适配 | Graph MetaDef | `graph_metadef/graph/utils/tensor_utils.cc:44-83, 340-352` | `GetPaddingSizeFromSocSpec`, `GetTensorMemorySizeInBytes` | 张量工具内存计算 |
| ✅ 已适配 | Graph MetaDef | `graph_metadef/exe_graph/lowering/shape_utils.cc:21-56, 80-81` | `GetPaddingSizeFromSocSpec`, `CalcAlignedSizeByShape` | 形状计算内存计算 |
| ✅ 已适配 | Runtime V2 | `runtime/v2/kernel/common_kernel_impl/calc_tenorsize_from_shape.cc:64-86` | `CalcTensorSizeFromShape` | 通过调用 `CalcAlignedSizeByShape` 间接适配 |
| ❌ 待适配 | Runtime V1 | `runtime/v1/hybrid/model/infer/node_shape_infer.cc:21-22, 46-51` | `CalcTensorSize` | 硬编码 `kAlignmentUnit=2`，需改为动态查询 |
| ❌ 待适配 | Runtime V1 | `runtime/v1/hybrid/common/npu_memory_allocator.cc:25, 237-246` | `NpuMemoryAllocator::Allocate` | 硬编码 `kPaddingUnit=2`, `kDefaultPadding=32`，需改为动态查询 |

### 各模块函数签名差异

| 模块 | GetPaddingSizeFromSocSpec 签名 | 说明 |
|------|-------------------------------|------|
| ACL / NN Engine / Local Engine / Graph MetaDef | `int64_t GetPaddingSizeFromSocSpec()` | 直接返回 padding_size 值 |
| HCCL | `HcclResult GetPaddingSizeFromSocSpec(int64_t &padding_size)` | 通过输出参数返回值，函数返回状态码 |

---

## 统一后的核心逻辑

### QueryPaddingSizeFromSocSpec 函数

```cpp
static bool QueryPaddingSizeFromSocSpec(int64_t &padding_size) {
  constexpr uint32_t kMaxValueLen = 32U;
  char padding_size_str[kMaxValueLen] = {0};

  const rtError_t ret = rtGetSocSpec("AICoreSpec", "padding_size", padding_size_str, kMaxValueLen);
  if (ret != RT_ERROR_NONE) {
    // 日志输出（各模块使用各自的日志宏）
    return false;
  }

  char *end_ptr = nullptr;
  errno = 0;
  padding_size = static_cast<int64_t>(strtoll(padding_size_str, &end_ptr, 10));
  if (errno == ERANGE || end_ptr == padding_size_str || *end_ptr != '\0') {
    // 日志输出：Invalid padding_size value
    return false;
  }

  if (padding_size < 0) {
    // 日志输出：padding_size is negative
    return false;
  }

  return true;
}
```

### GetPaddingSizeFromSocSpec 函数（带缓存）

```cpp
static std::once_flag g_padding_size_flag;
static int64_t g_cached_padding_size = 32;  // 默认值

static int64_t GetPaddingSizeFromSocSpec() {
  std::call_once(g_padding_size_flag, []() {
    int64_t padding_size = 32;
    if (!QueryPaddingSizeFromSocSpec(padding_size)) {
      padding_size = 32;  // 查询失败使用默认值
    }
    g_cached_padding_size = padding_size;
  });
  return g_cached_padding_size;
}
```

### 错误处理策略

当 `QueryPaddingSizeFromSocSpec` 查询失败时，采用**降级策略**：

| 失败场景 | 处理方式 | 默认值 |
|----------|----------|--------|
| `rtGetSocSpec` 调用失败 | 使用默认值 | `32` |
| 解析值无效（溢出、非法字符） | 使用默认值 | `32` |
| 解析值为负数 | 使用默认值 | `32` |

**设计理由**：
- 默认值 `32` 是旧平台（A5 之前）的 padding_size 值
- 降级到旧平台行为可确保兼容性，不会因查询失败导致系统异常
- 使用 `std::call_once` 保证线程安全且只查询一次

### 关键设计决策

1. **参数类型统一为 `int64_t`**：便于统一处理负值检查
2. **使用 `strtoll` 解析**：有符号转换，可正确检测负值
3. **转换后检查负值**：`if (padding_size < 0)` 比字符串检查更可靠
4. **使用 `std::call_once` 缓存**：线程安全的单次初始化

---

## 内存计算公式变更

### 变更前（硬编码）

```cpp
// 旧实现：32对齐 + 32
const u32 MEMORY_ALIGN_RATIO = 2;  // 2 * 32 = 64
const u32 MEMORY_ALIGN_SIZE = 32;
memSize = ((memSize + MEMORY_ALIGN_RATIO * MEMORY_ALIGN_SIZE - 1) / MEMORY_ALIGN_SIZE) * MEMORY_ALIGN_SIZE;
```

### 变更后（动态查询）

```cpp
// 新实现：32对齐 + padding_size（平台相关）
int64_t padding_size = GetPaddingSizeFromSocSpec();  // 旧平台=32, A5平台=0
constexpr u32 MEMORY_ALIGN_SIZE = 32;
const int64_t append_size = MEMORY_ALIGN_SIZE + padding_size;
memSize = ((memSize + append_size - 1) / MEMORY_ALIGN_SIZE) * MEMORY_ALIGN_SIZE;
```

### 内存计算公式差异说明

各模块实现存在细微差异：

| 文件 | 实现方式 |
|------|----------|
| `stream_executor.cpp` | `(size + appendSize - 1) / 32 * 32`，appendSize = 32 + padding_size |
| `hcom_op_utils.cc` | `((size + append_size - 1) / 32) * 32`，append_size = 32 + padding_size |
| `tensor_utils.cc` | `((size + append_size - 1) / 32) * 32`，append_size = 32 + padding_size |
| `tensor_compute_util.cc` | 分两步：先对齐 `(size + 31) / 32 * 32`，再 `+ padding_size` |
| `shape_utils.cc` | 使用 `ge::RoundUp(size, 32) + padding_size` |

**计算结果一致性验证**（以 size=100, padding_size=32 为例）：
- 单步公式：`(100 + 64 - 1) / 32 * 32 = 160`
- 两步公式：`((100 + 31) / 32) * 32 + 32 = 128 + 32 = 160`

两种方式结果相同。

---

## 测试适配

### runtime_stub.cc 测试桩修改

```cpp
rtError_t RuntimeStub::rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen) {
  (void)label;
  // 返回 padding_size = 32 (兼容旧平台)
  if (strcmp(key, "padding_size") == 0) {
    (void)strcpy_s(val, maxLen, "32");
    return RT_ERROR_NONE;
  }
  (void)strcpy_s(val, maxLen, "2201");
  return RT_ERROR_NONE;
}
```

### 构建脚本适配

修改 `scripts/test/run_autofuse_test.sh` 和 `tests/autofuse/ut/e2e/e2e.cmake`：
- 设置 `LD_LIBRARY_PATH` 以正确加载运行时库
- 设置 `BUILD_RPATH` 确保测试可执行文件能找到动态库

---

## CMake 依赖变更

`graph_metadef/graph/CMakeLists.txt` 新增依赖：
```cmake
target_include_directories(graph_base PRIVATE
    ${ASCEND_INSTALL_PATH}/pkg_inc/runtime
    ${ASCEND_INSTALL_PATH}/pkg_inc/runtime/runtime
)

target_link_libraries(graph_base
    runtime
    ascend_hal_stub
)
```

---

## Commit 历史

| Commit | 描述 |
|--------|------|
| `76cf9fba` | Use rtGetSocSpec to calculate padding_size（初始实现） |
| `a51a144a` | docs: add padding_size query function unification design |
| `b26c62e3` | docs: add padding_size query function unification implementation plan |
| `8bc81d37` | refactor: unify QueryPaddingSizeFromSocSpec in stream_executor |
| `cc2a0a8d` | refactor: unify QueryPaddingSizeFromSocSpec in shape_utils |

---

## 验证方法

```bash
source /home/hua/Ascend/cann/set_env.sh && bash build.sh
```

---

## 待适配接口详细分析

### node_shape_infer.cc CalcTensorSize

**当前实现**：
```cpp
// runtime/v1/hybrid/model/infer/node_shape_infer.cc:21-22, 51
const int32_t kAlignment = 32;
const int32_t kAlignmentUnit = 2;

tensor_size = (tensor_size + kAlignmentUnit * kAlignment - 1) / kAlignment * kAlignment;
// 即：(tensor_size + 64 - 1) / 32 * 32
```

**问题分析**：
- 当前公式固定加 64 字节（2 × 32）再对齐
- A5 平台（padding_size=0）应该只做 32 对齐
- 需要改为动态查询 padding_size

**建议适配方案**：
```cpp
// 获取动态 padding_size
int64_t padding_size = GetPaddingSizeFromSocSpec();  // 旧平台=32, A5平台=0
constexpr int32_t kAlignment = 32;
const int64_t append_size = kAlignment + padding_size;
tensor_size = (tensor_size + append_size - 1) / kAlignment * kAlignment;
```

### NpuMemoryAllocator::Allocate

**当前实现**：
```cpp
// runtime/v1/hybrid/common/npu_memory_allocator.cc:25, 237-246
constexpr size_t kPaddingUnit = 2U;
static constexpr int32_t kDefaultPadding = 32;

int32_t padding = kDefaultPadding;
allocate_size = ((size + (kPaddingUnit * static_cast<size_t>(padding)) - 1U) /
                 static_cast<size_t>(padding)) * static_cast<size_t>(padding);
// 即：((size + 64 - 1) / 32) * 32
```

**问题分析**：
- 当前公式固定加 64 字节（2 × 32）再对齐
- A5 平台（padding_size=0）应该只做 32 对齐，不应额外加 padding
- 需要改为动态查询 padding_size

**建议适配方案**：
```cpp
// 获取动态 padding_size
int64_t padding_size = GetPaddingSizeFromSocSpec();  // 旧平台=32, A5平台=0
constexpr size_t kAlignSize = 32;
const size_t append_size = kAlignSize + static_cast<size_t>(padding_size);
allocate_size = ((size + append_size - 1U) / kAlignSize) * kAlignSize;
```

---

## 风险评估

- **影响范围**：仅修改内存分配计算逻辑，不影响外部接口
- **兼容性**：旧平台行为不变（padding_size=32），A5平台获得优化
- **风险等级**：低
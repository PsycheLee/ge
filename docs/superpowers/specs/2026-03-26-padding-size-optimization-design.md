# padding_size 动态查询代码优化设计

## 背景

A5 平台的算子输出内存分配规则变更：从"32对齐后再加32"变为"仅32对齐"。通过 `rtGetSocSpec` 查询平台 `padding_size`：
- 旧平台：`padding_size = 32`
- A5 平台：`padding_size = 0`

commit 47b1ce38 和 e9e7cb9e 实现了动态查询适配，但存在以下问题需要修复。

## 问题清单

### 问题 1：日志级别不当

`QueryPaddingSizeFromSocSpec` 内部使用 `GELOGE` 错误日志，但查询失败时会使用默认值，不影响功能运行，应改为警告日志。

### 问题 2 & 3：类型定义不一致

`padding_size` 统一使用 `int64_t`，与各文件上下文类型不匹配，导致大量 `static_cast` 转换。

### 问题 4：超大函数

`NpuMemoryAllocator::Allocate()` 函数 73 行（第 246-318 行），超过 50 行规则。

## 修改方案

### 1. 日志级别修改

将所有 6 个文件中 `QueryPaddingSizeFromSocSpec` 的错误日志改为警告日志：

| 文件 | 当前日志 | 修改为 |
|------|---------|--------|
| `npu_memory_allocator.cc` | `GELOGE(RT_FAILED, ...)` | `GELOGW(...)` |
| `stream_executor.cpp` | `ACL_LOG_INNER_ERROR(...)` | `ACL_LOG_WARNING(...)` |
| `tensor_utils.cc` | `GELOGE(GRAPH_FAILED, ...)` | `GELOGW(...)` |
| `node_shape_infer.cc` | `GELOGE(INTERNAL_ERROR, ...)` | `GELOGW(...)` |
| `shape_utils.cc` | `GELOGE(ge::GRAPH_FAILED, ...)` | `GELOGW(...)` |
| `ge_local_ops_kernel_builder.cc` | `GELOGE(GRAPH_FAILED, ...)` | `GELOGW(...)` |

### 2. 类型定义调整

根据各文件上下文类型调整 `padding_size` 相关变量类型：

| 文件 | 上下文类型 | 修改内容 |
|------|-----------|---------|
| `npu_memory_allocator.cc` | `size_t` | `padding_size` 参数改为 `size_t&`，`g_cached_padding_size` 改为 `size_t`，移除 `static_cast<size_t>` |
| `stream_executor.cpp` | `size_t` | 同上 |
| `shape_utils.cc` | `uint64_t` | `padding_size` 参数改为 `uint64_t&`，`g_cached_padding_size` 改为 `uint64_t`，移除 `static_cast<uint64_t>` |
| `tensor_utils.cc` | `int64_t` | 保持不变 |
| `node_shape_infer.cc` | `int64_t` | 保持不变 |
| `ge_local_ops_kernel_builder.cc` | `int64_t` | 保持不变 |

### 3. NpuMemoryAllocator::Allocate() 函数拆分

提取 buffer 分配逻辑为匿名 namespace 辅助函数：

```cpp
// 匿名 namespace 新增函数
static void *AllocateHbmBuffer(const NpuMemoryAllocator &allocator,
                               const size_t size,
                               const AllocationAttr *const attr,
                               size_t &allocate_size);
```

新函数职责：
- 计算 padding 后的分配大小
- 调用 `AllocateCachingMem`
- 处理分配失败时的 `TryFreeAndMalloc`

原 `Allocate()` 函数：
- 处理 size 为 0 的边界情况
- 根据 `mem_type` 分发到不同分配路径
- 调用 `AllocateHbmBuffer` 处理 HBM 分配
- 统一错误处理

**预计行数**：
- `AllocateHbmBuffer()`: 约 25-30 行
- `Allocate()`: 约 35-40 行

## 影响范围

- 修改 6 个 `.cc` 文件
- 不修改头文件，`AllocateHbmBuffer` 为匿名 namespace 函数
- 不影响对外接口，仅内部实现优化

## 验证方法

- source /home/hua/Ascend/cann/set_env.sh && bash build.sh
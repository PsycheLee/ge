# NpuMemoryAllocator::Allocate 函数优化设计

## 背景

`NpuMemoryAllocator::Allocate()` 函数行数超过 50 行规则限制，需要优化。

## 问题

当前 `Allocate` 函数包含多种内存类型的分配逻辑（RDMA_HBM、HOST_DDR、HOST_SVM、HBM），其中 HBM 分支最为复杂，包含 padding 计算、`AllocateCachingMem` 调用、`TryFreeAndMalloc` 调用等逻辑。

## 方案

将 HBM 分支中的 buffer 分配逻辑提取为私有成员函数。

### 新增私有成员函数

**声明**（在 `npu_memory_allocator.h` 中）：
```cpp
void *AllocateHbmBuffer(const uint64_t size,
                        const AllocationAttr *const attr,
                        uint64_t &allocate_size) const;
```

**实现**（在 `npu_memory_allocator.cc` 中）：
- 计算 padding 后的分配大小（用户指定 padding 或平台动态 padding）
- 调用 `AllocateCachingMem`
- 调用 `TryFreeAndMalloc`（如果分配失败）
- 输出 `allocate_size`，返回 `buffer`
- 预计行数：约 25-30 行

### 修改 Allocate 函数

HBM 分支简化为：
```cpp
} else {
  if (size > kMaxHbmMemorySize) {
    // 错误处理
    return nullptr;
  }
  buffer = AllocateHbmBuffer(size, attr, allocate_size);
}
```

**预计行数**：约 40 行

## 影响范围

- 修改 `runtime/v1/hybrid/common/npu_memory_allocator.h`：添加私有成员函数声明
- 修改 `runtime/v1/hybrid/common/npu_memory_allocator.cc`：实现新函数，修改 Allocate 函数
- 不影响对外接口，仅内部实现优化
# Custom Op Args Refresh Mode A - 零开销动态参数更新

实现静态shape模型中自定义算子的零开销动态参数更新，通过虚拟地址池（VA Pool）和args自动刷新机制避免每次执行的Host-Device数据拷贝。

---

## 模块概述

### 模块边界

Custom Op Args Refresh负责：
- **功能范围**: 为静态shape模型中的自定义算子提供动态参数更新机制（Mode A）
- **适用场景**: CustomOp需要动态更新args，且追求零额外拷贝开销
- **核心机制**: VA池管理 + AnnotatedKernelArgs标注 + ModelArgsManager自动刷新
- **不负责范围**: Mode B（传统args拷贝方式）、动态shape场景

### 设计哲学

**零开销原则**: args在加载阶段预分配VA空间，执行时只需刷新地址指针，避免每次执行的额外拷贝。

**自动化原则**: ModelArgsManager统一管理刷新流程，对Execute流程完全透明。

**兼容性原则**: 不影响现有模型加载/执行流程，通过后置集成方式添加custom op支持。

---

## 核心架构

### 四层架构

```text
┌──────────────────────────────────────────────────────────┐
│                Custom Op层                                 │
│  CustomOp::Execute → LaunchKernel → AnnotatedKernelArgs   │
└──────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────┐
│                VA池管理层                                   │
│  VaPoolManager - VA分配、物理内存绑定、生命周期管理         │
└──────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────┐
│                TaskInfo扩展层                              │
│  CustomTaskInfo - LaunchKernel回调、刷新信息生成           │
└──────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────┐
│                Args刷新集成层                              │
│  ModelArgsManager - 注册刷新信息、执行时自动更新args        │
└──────────────────────────────────────────────────────────┘
```

### 关键数据结构

#### 1. ArgSlotDesc - 地址slot元信息

```cpp
// inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h
enum class ArgSlotType { INPUT, OUTPUT, WORKSPACE };

struct ArgSlotDesc {
  ArgSlotType type;        // slot类型（输入/输出/工作空间）
  size_t io_index;         // IO索引
  size_t byte_offset;      // 在args buffer中的字节偏移
};
```

独立公共结构，可被头文件直接使用，无需前置声明。

#### 2. AnnotatedKernelArgs - 带标注的args容器

```cpp
class AnnotatedKernelArgs {
  // 追踪每个地址slot的元信息
  std::vector<ArgSlotDesc> slot_descs_;
  std::vector<uint8_t> buffer_;  // args数据buffer
  
  // 公共接口
  const std::vector<ArgSlotDesc> &GetSlotDescs() const;
  
  // 内部append方法（INPUT/OUTPUT/WORKSPACE地址）
  void Append(const InputAddr &a);
  void Append(const OutputAddr &a);
  void Append(const WorkspaceAddr &a);
};
```

#### 3. VaPoolManager - VA池管理器

```cpp
// runtime/v1/graph/load/model_manager/va_pool_manager.h
class VaPoolManager {
  struct Segment {
    uintptr_t va_ptr;          // 虚拟地址
    void *host_addr;           // Host映射地址
    aclrtDrvMemHandle physical_mem;  // 物理内存句柄
    size_t size;               // 段大小
    uint32_t segment_index;    // 段索引
    bool bound;                // 是否已绑定PA
  };
  
  std::vector<Segment> segments_;
  size_t built_in_total_len_;  // built-in args长度
  size_t seg_default_used_offset_;  // 当前已用偏移
  
  Status Init(uint32_t device_id, size_t built_in_total_len, size_t capacity);
  Status Allocate(size_t size, uint32_t &segment_index, AllocationResult &result);
  Status BindAllPhysicalMemory();
};
```

#### 4. TaskArgsRefreshInfo扩展

```cpp
// runtime/v1/graph/load/model_manager/task_info/task_info.h
struct TaskArgsRefreshInfo {
  uint32_t id;               // allocation id
  uint64_t offset;           // 基地址偏移
  
  // Mode A新增字段
  uint64_t args_host_addr;   // args Host地址（VA池）
  uint64_t args_device_addr; // args Device地址（VA池）
  uint32_t args_size;        // args大小
  
  size_t io_index;           // IO索引
  uint64_t args_offset;      // args内部偏移
  
  ArgsPlacement placement;
  ArgsFormatPolicy args_format_policy;
};
```

---

## 流程详解

### 加载阶段流程

```mermaid
sequenceDiagram
    participant DM as DavinciModel::DistributeTask
    participant CTI as CustomTaskInfo::Distribute
    participant EOC as EagerOpExecutionContext::LaunchKernel
    participant VPM as VaPoolManager
    participant MAM as ModelArgsManager
    
    DM->>CTI: Distribute custom task
    CTI->>EOC: 构建EagerOpExecutionContext
    EOC->>EOC: CustomOp::Execute
    EOC->>EOC: args.Build(InputAddr/OutputAddr/WorkspaceAddr...)
    EOC->>EOC: LaunchKernel(callback)
    
    Note over EOC: LaunchKernel为静态回调<br/>参数: func, block_dim, host_buf, args_size
    
    EOC->>VPM: Allocate(args_size)
    VPM->>VPM: 选择segment或创建新segment
    VPM-->>EOC: 返回host_addr, va_ptr, segment_index
    
    EOC->>EOC: Memcpy args到VA池
    EOC->>EOC: SaveSlotDescs(args.GetSlotDescs())
    EOC-->>CTI: 返回GRAPH_SUCCESS
    
    Note over DM: Distribute完成后，后置集成
    
    DM->>MAM: AppendCustomOpPartition(built_in_len, custom_op_len)
    DM->>MAM: RegisterCustomOpRefreshInfos()
    MAM->>CTI: GetTaskArgsRefreshInfos
    CTI->>CTI: 将slot_descs转换为TaskArgsRefreshInfo
    CTI-->>MAM: 返回infos
    MAM->>MAM: 添加到allocation_ids_to_model_args_refresh_infos
    
    DM->>VPM: BindAllPhysicalMemory
    VPM->>VPM: 为每个segment调用aclrtMapMem
    VPM-->>DM: SUCCESS
```

### 执行阶段流程

```mermaid
sequenceDiagram
    participant EXE as ModelExecutor::Execute
    participant MAM as ModelArgsManager::UpdateForExecute
    participant ARGS as args表
    participant DEV as Device
    
    EXE->>MAM: UpdateForExecute(active_mem_base)
    MAM->>MAM: 计算UpdatePolicy
    
    Note over MAM: 遍历allocation_ids_to_model_args_refresh_infos
    
    MAM->>ARGS: 遍历每个allocation的refresh_infos
    loop 每个refresh_info
        MAM->>MAM: 计算目标地址
        Note over MAM: host_addr = info.args_host_addr<br/>device_addr = active_base[info.id] + info.offset
        MAM->>ARGS: 写入args表
        ARGS->>ARGS: host_args[info.offset] = device_addr
    end
    
    MAM-->>EXE: SUCCESS
    EXE->>DEV: rtModelExecute
    DEV->>DEV: 执行所有Task（包含custom op）
    DEV-->>EXE: 完成
```

---

## 关键实现细节

### 1. VaPoolManager内存管理

**初始化**:
```cpp
VaPoolManager::Init(device_id, built_in_total_len, capacity)
  - 基于built-in args长度计算VA池容量
  - 预分配第一个segment（capacity大小）
  - 获取Host映射地址
```

**分配**:
```cpp
VaPoolManager::Allocate(size, segment_index, result)
  - 如果当前segment剩余空间足够：返回偏移
  - 否则：创建新segment
  - 返回host_addr（Host端地址）、va_ptr（虚拟地址）
```

**物理内存绑定**:
```cpp
VaPoolManager::BindAllPhysicalMemory()
  - 为每个segment分配物理内存（PA）
  - 调用aclrtMapMem建立VA→PA映射
  - 标记segment.bound = true
```

**关键约束**:
- VA→PA映射必须在DistributeTask后执行（因为需要知道custom op args大小）
- 物理内存采用PINNED类型（ACL_MEM_ALLOCATION_TYPE_PINNED）
- 每个segment独立映射，支持多个custom op

### 2. AnnotatedKernelArgs地址追踪

**构造**:
```cpp
AnnotatedKernelArgs(InputAddr{0, input_ptr}, OutputAddr{1, output_ptr}, ...)
  - 每个InputAddr/OutputAddr/WorkspaceAddr调用Append
  - Append记录slot_descs：{type, io_index, byte_offset}
  - AppendData将地址数据拷贝到buffer
```

**GetSlotDescs**:
```cpp
GetSlotDescs()
  - 返回impl_->slot_descs
  - 用于CustomTaskInfo生成刷新信息
```

### 3. CustomTaskInfo刷新信息生成

**GetTaskArgsRefreshInfos**:
```cpp
GetTaskArgsRefreshInfos(infos)
  - 从args_io_addrs_updater_获取MemAllocationAndOffset
  - 遍历slot_descs_：
      - 转换为TaskArgsRefreshInfo
      - 填充args_host_addr, args_device_addr, args_size
      - 记录io_index, args_offset
  - 返回infos
```

**关键映射**:
```
ArgSlotDesc → TaskArgsRefreshInfo
  type, io_index → io_index
  byte_offset → args_offset
  host_args_addr_ + byte_offset → args_host_addr
  device_args_addr_ + byte_offset → args_device_addr
```

### 4. ModelArgsManager集成

**RegisterCustomOpRefreshInfos**:
```cpp
RegisterCustomOpRefreshInfos()
  - 遍历task_list_，dynamic_cast检查CustomTaskInfo
  - 如果IsModeA()（有slot_descs）：
      - 调用GetTaskArgsRefreshInfos获取infos
      - 添加到allocation_ids_to_model_args_refresh_infos_addr_all[id]
```

**AppendCustomOpPartition**:
```cpp
AppendCustomOpPartition(built_in_len, custom_op_len)
  - 找到Hbm placement的args段
  - 添加kTriggerByCustomOp partition
  - 更新model_args_len_
```

**ReConstructH2DCopyParams**:
```cpp
ReConstructH2DCopyParams()
  - 遍历所有UpdatePolicy
  - 重新计算H2DCopyArg（包含custom op段）
  - 更新update_policies_to_model_data_
```

---

## 性能分析

### 对比Mode B（传统方式）

| 维度 | Mode A | Mode B |
|------|--------|--------|
| Args分配 | VA池预分配（加载时一次） | 每次执行临时分配 |
| Args拷贝 | Memcpy到VA池（加载时一次） | 每次执行Host→Device拷贝 |
| Execute开销 | 地址指针刷新（纳秒级） | 数据拷贝（毫秒级） |
| 内存占用 | VA池固定容量 | 每次执行动态分配释放 |
| 适用场景 | 高频执行、零开销需求 | 低频执行、简单场景 |

**典型性能提升**:
- 1000次执行场景：Mode A节省约1000次Host-Device拷贝
- 每次拷贝开销约1-5ms（取决于args大小）
- 总节省：1-5秒

### 资源开销

**VA池内存**:
- Built-in args长度 + Custom op args容量
- 通常为几十KB到几百KB
- 加载时一次性分配，执行期间常驻

**管理开销**:
- slot_descs_: 每个地址slot约16字节
- TaskArgsRefreshInfo: 每个刷新信息约80字节
- 典型场景（10个地址slot）：额外开销约1KB

---

## 使用示例

### Custom Op实现

```cpp
class MyCustomOp : public ge::EagerExecuteOp {
public:
  ge::graphStatus Execute(gert::EagerOpExecutionContext *context) {
    auto input0 = context->GetInputTensor(0);
    auto output0 = context->GetOutputTensor(0);
    
    // 构建AnnotatedKernelArgs
    gert::AnnotatedKernelArgs args(
      gert::InputAddr{0, input0->GetData()},
      gert::OutputAddr{0, output0->GetData()},
      config_value  // 非地址数据
    );
    
    // LaunchKernel（自动调用VaPoolManager分配）
    auto ret = context->LaunchKernel(
      kernel_func_handle,
      block_dim,
      args,
      context->GetStream()
    );
    
    return ret;
  }
};
```

### 执行流程

```cpp
// 加载阶段
DavinciModel::DistributeTask
  → CustomTaskInfo::Distribute → LaunchKernel → VaPoolManager::Allocate
  → RegisterCustomOpRefreshInfos → BindAllPhysicalMemory

// 执行阶段（自动刷新）
ModelExecutor::Execute
  → ModelArgsManager::UpdateForExecute
    → 刷新custom op args地址
  → rtModelExecute
```

---

## 软件约束

### 必须满足

1. **静态shape模型**: Mode A仅支持已知shape执行器（v1架构）
2. **CustomOp接口**: 必须继承 `ge::EagerExecuteOp`
3. **AnnotatedKernelArgs**: 必须使用带标注的args构建方式
4. **VA池容量**: 加载时必须正确计算custom op args容量

### 不可突破

1. **VA→PA映射时机**: 必须在DistributeTask后执行（后置集成）
2. **Args刷新时机**: 必须在每次Execute前（UpdateForExecute）
3. **物理内存类型**: 必须使用PINNED类型（避免DMA开销）
4. **Segment管理**: 每个segment独立映射，不可跨segment

---

## 扩展性

### 支持多个Custom Op

- 通过分段管理（AppendCustomOpPartition）
- 每个CustomOp有独立的VA段和刷新信息
- ModelArgsManager统一管理所有刷新

### 未来优化方向

1. **VA池容量自适应**: 根据历史执行情况动态调整
2. **地址预测**: 基于slot_descs预测刷新模式，优化刷新性能
3. **多级缓存**: Host端args缓存，减少Memcpy次数

---

## 代码位置

| 模块 | 文件路径 |
|------|---------|
| VaPoolManager | runtime/v1/graph/load/model_manager/va_pool_manager.h<br/>runtime/v1/graph/load/model_manager/va_pool_manager.cc |
| AnnotatedKernelArgs | inc/graph_metadef/external/exe_graph/runtime/annotated_kernel_args.h<br/>graph_metadef/exe_graph/runtime/annotated_kernel_args_impl.h<br/>graph_metadef/exe_graph/runtime/annotated_kernel_args.cc |
| EagerOpExecutionContext | inc/graph_metadef/external/exe_graph/runtime/eager_op_execution_context.h<br/>graph_metadef/exe_graph/runtime/eager_op_execution_context.cc |
| CustomTaskInfo扩展 | runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h<br/>runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc<br/>runtime/v1/graph/load/model_manager/task_info/task_info.h |
| ArgsUpdateSinkableOp（Mode B） | inc/graph_metadef/external/exe_graph/runtime/args_update_sinkable_op.h |
| UpdateHostArgsContext（Mode B） | inc/graph_metadef/external/exe_graph/runtime/update_host_args_context.h |
| ModelArgsManager集成 | runtime/v1/graph/load/model_manager/model_args_manager.h<br/>runtime/v1/graph/load/model_manager/model_args_manager.cc<br/>runtime/v1/graph/load/model_manager/model_args_layout_planner.h |
| DavinciModel集成 | runtime/v1/graph/load/model_manager/davinci_model.h<br/>runtime/v1/graph/load/model_manager/davinci_model.cc |

---

## 相关文档

- [Runtime Architecture](../modules/runtime/runtime.md) - 运行时架构总览
- [Known Shape Executor](../features/known_shape_executor.md) - 静态shape执行器设计
- [Memory Constraints](../constraints/memory-constraints.md) - 内存管理约束

---

## 变更历史

| 版本 | 时间 | 变更内容 |
|------|------|----------|
| v1.1 | 2026-05-08 | 新增Mode B Operator-Controlled Refresh实现：ArgsUpdateSinkableOp接口、UpdateHostArgsContext（6个inline接口）、CustomTaskInfo::UpdateHostArgs override、ModelArgsManager触发流程 |
| v1.0 | 2026-05-07 | 初版：Mode A AnnotatedKernelArgs自动刷新实现 |
|------|------|---------|
| v1.0 | 2026-05-07 | Initial design - Mode A implementation |
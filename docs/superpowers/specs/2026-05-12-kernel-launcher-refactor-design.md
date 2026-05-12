# 简介

## 目的

本文档描述 GE（Graph Engine）自定义算子 LaunchKernel 机制的重构设计。重构目标是消除 EagerOpExecutionContext 中的静态回调模式，通过 `KernelLauncher` 基类封装 Launch 行为，使 Context 只需调用基类接口。读者为 GE 框架开发人员和测试人员。

## 范围

**包括**：
- KernelLauncher 基类接口设计（两个 Launch 重载）
- CustomKernelLauncher 派生类实现
- EagerOpExecutionContext AdditionalInputIndex 变更
- EagerOpExecutionContext LaunchKernel 实现简化
- CustomTaskInfo 新增 kernel_launcher_ 成员和 DoLaunchKernel 非静态方法
- CustomTaskInfo Distribute 构造 KernelLauncher 流程
- Mode A/B 文档同步更新

**不包括**：
- VaPoolManager 实现细节（已有实现）
- AnnotatedKernelArgs 数据结构（已有实现）
- ArgsUpdateSinkableOp 接口（已有实现）
- UpdateHostArgsContext 接口（已有实现）

---

# 总体概述

## 软件概述

### 项目介绍

本项目是 GE 自定义算子地址刷新特性的设计缺陷修正迭代，重构 EagerOpExecutionContext 与 CustomTaskInfo 之间的 LaunchKernel 交互机制。当前设计通过 AdditionalInput 传递 `self_ptr + launch_func` 静态回调，不够清晰。新设计通过 KernelLauncher 基类封装，让 Context 只需调用基类方法。

### 产品环境介绍

本重构涉及以下模块：
- **graph_metadef**：新增 kernel_launcher.h 和 custom_kernel_launcher.h/.cc，修改 eager_op_execution_context.h/.cc
- **runtime/v1**：修改 custom_task_info.h/.cc

重构不影响其他外部模块接口，仅内部实现变更。

## 软件功能

1. **KernelLauncher 基类封装**：提供两个 Launch 重载（Mode A/B），统一 Launch 行为接口
2. **Context 调用简化**：EagerOpExecutionContext 只需获取 KernelLauncher 指针并调用 Launch
3. **派生类委托执行**：CustomKernelLauncher 持有 CustomTaskInfo 指针，委托执行实际 Launch 逻辑
4. **AdditionalInput 简化**：删除 kLaunchSelfPtr/kLaunchFuncPtr，新增 kKernelLauncher，减少 1 个 AdditionalInput

## 设计约束

1. **保持 POD 约束**：EagerOpExecutionContext 仍为 POD 类型，只传递指针
2. **接口兼容**：LaunchKernel 两个重载接口签名不变，算子调用方式不变
3. **行为不变**：Mode A/B 的 Launch 行为逻辑不变，只是封装方式改变
4. **生命周期管理**：kernel_launcher_ 由 CustomTaskInfo 持有，生命周期为 Graph 级

## 假设和依赖关系

1. **依赖现有实现**：VaPoolManager、AnnotatedKernelArgs、ArgsUpdateSinkableOp 等已有实现不变
2. **依赖 Mode A/B 测试**：现有 UT/ST 测试覆盖 Launch 流程，重构后测试需同步更新
3. **假设派生类可扩展**：未来可添加其他 KernelLauncher 派生类（如 V2 路径）

---

# 特性1：KernelLauncher 基类设计

## 整体介绍

KernelLauncher 基类封装 Launch 行为，提供两个 Launch 重载（Mode A/B）。派生类 CustomKernelLauncher 持有 CustomTaskInfo 指针，委托执行实际 Launch 逻辑。

## 功能需求

### 功能需求1：基类接口定义

#### 1. 介绍

KernelLauncher 基类定义两个 Launch 重载接口，分别支持 Mode A（AnnotatedKernelArgs）和 Mode B（raw buffer）。

#### 2. 输入

无（基类定义）

#### 3. 处理

```cpp
// inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h
namespace gert {

class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;
  
  /**
   * Mode A: Launch with AnnotatedKernelArgs (address slot annotation)
   * @param func Kernel function handle
   * @param block_dim Block dimension
   * @param args Annotated kernel args containing buffer and slot_descs
   * @param stream Execution stream
   * @return Launch status
   */
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                 const AnnotatedKernelArgs &args,
                                 rtStream stream) = 0;
  
  /**
   * Mode B: Launch with raw buffer (operator-controlled)
   * @param func Kernel function handle
   * @param block_dim Block dimension
   * @param host_buf Host args buffer (operator-managed)
   * @param args_size Buffer size in bytes
   * @param stream Execution stream
   * @return Launch status
   */
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                 void *host_buf, size_t args_size,
                                 rtStream stream) = 0;
};

}  // namespace gert
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| KernelLauncher 基类 | graph_metadef | 统一 Launch 行为接口 |

### 功能需求2：CustomKernelLauncher 派生类实现

#### 1. 介绍

CustomKernelLauncher 持有 CustomTaskInfo 指针，委托执行 CustomTaskInfo::DoLaunchKernel 非静态方法。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| task_info | CustomTaskInfo::Distribute | CustomTaskInfo 指针 |

#### 3. 处理

```cpp
// inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h
namespace ge {

class CustomTaskInfo;

class CustomKernelLauncher : public gert::KernelLauncher {
 public:
  explicit CustomKernelLauncher(CustomTaskInfo *task_info);
  ~CustomKernelLauncher() override = default;
  
  // Mode A
  ge::graphStatus Launch(gert::aclrtFuncHandle func, uint32_t block_dim,
                         const gert::AnnotatedKernelArgs &args,
                         gert::rtStream stream) override;
  
  // Mode B
  ge::graphStatus Launch(gert::aclrtFuncHandle func, uint32_t block_dim,
                         void *host_buf, size_t args_size,
                         gert::rtStream stream) override;
  
 private:
  CustomTaskInfo *task_info_;  // 持有 taskinfo 指针
};

}  // namespace ge
```

```cpp
// graph_metadef/exe_graph/runtime/custom_kernel_launcher.cc
namespace ge {

CustomKernelLauncher::CustomKernelLauncher(CustomTaskInfo *task_info)
    : task_info_(task_info) {}

// Mode A
ge::graphStatus CustomKernelLauncher::Launch(gert::aclrtFuncHandle func,
                                              uint32_t block_dim,
                                              const gert::AnnotatedKernelArgs &args,
                                              gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  return task_info_->DoLaunchKernel(func, block_dim, args, stream);
}

// Mode B
ge::graphStatus CustomKernelLauncher::Launch(gert::aclrtFuncHandle func,
                                              uint32_t block_dim,
                                              void *host_buf,
                                              size_t args_size,
                                              gert::rtStream stream) {
  GE_ASSERT_NOTNULL(task_info_);
  return task_info_->DoLaunchKernel(func, block_dim, host_buf, args_size, stream);
}

}  // namespace ge
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| CustomKernelLauncher | graph_metadef | 委托执行 CustomTaskInfo Launch |

## 非功能需求

### 可维护性

KernelLauncher 封装 Launch 行为，职责清晰。派生类委托执行，避免静态回调模式。

### 可测试性

可通过 Mock KernelLauncher 测试 Context 调用路径，无需 Mock 静态函数。

### 可靠性

task_info_ 指针由 CustomTaskInfo 管理，生命周期为 Graph 级，不存在悬垂指针风险。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，KernelLauncher 在 Distribute 时构造，执行时调用 |
| 动态 Shape | 不适用 | 动态 Shape 走 V2 路径，不使用 KernelLauncher |
| 动态 Shape 静态子图 | 适用 | 静态子图中自定义算子正常使用 KernelLauncher |
| 离线场景 | 适用 | KernelLauncher 在运行时构造，不影响 OM 序列化 |
| 在线场景 | 适用 | Distribute 调用路径一致 |

## 性能

### 模型编译时长

KernelLauncher 构造开销 ~μs 级（make_unique），对加载时长影响 < 1ms。

### OM大小和加载占用内存

新增 kernel_launcher_ 成员（unique_ptr），内存占用 ~指针大小（8字节），影响微乎其微。

### 执行性能

Launch 调用链：Context → launcher->Launch() → task_info_->DoLaunchKernel()

增加一次虚函数调用开销（~ns 级），相比静态回调无显著差异。

## 接口设计

### 新增接口描述

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/kernel_launcher.h`

```cpp
namespace gert {
class KernelLauncher {
 public:
  virtual ~KernelLauncher() = default;
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                 const AnnotatedKernelArgs &args,
                                 rtStream stream) = 0;
  virtual ge::graphStatus Launch(aclrtFuncHandle func, uint32_t block_dim,
                                 void *host_buf, size_t args_size,
                                 rtStream stream) = 0;
};
}
```

**头文件**：`inc/graph_metadef/external/exe_graph/runtime/custom_kernel_launcher.h`

```cpp
namespace ge {
class CustomKernelLauncher : public gert::KernelLauncher {
 public:
  explicit CustomKernelLauncher(CustomTaskInfo *task_info);
  ge::graphStatus Launch(...) override;  // 两个重载
};
}
```

### 接口检查项

| 查查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，KernelLauncher 为新增公共类 |
| 接口说明 | 是否需要补充资料说明 | 是，需说明基类封装动机 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值 | 是 |
| 接口兼容 | 接口行为兼容性 | 是，Launch 两个重载接口签名不变 |
| 接口兼容 | 接口有无兼容性 | 是，新类编译期可见 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，KernelLauncher 在 Distribute 时构造 |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，task_info_ nullptr 时 GE_ASSERT 失败 |
| 接口约束 | 是否需要设计单独的测试用例 | 是 |

## 软件设计

### 关键数据结构

无新增数据结构，仅新增类定义。

### 关键技术/算法

- **虚函数封装**：通过基类虚函数统一 Launch 行为
- **委托模式**：派生类持有 task_info_ 指针，委托执行

### 流程设计

```
Distribute阶段:
  CustomTaskInfo::Distribute():
    ├─ 构造 kernel_launcher_ = make_unique<CustomKernelLauncher>(this)
    ├─ 传递 kernel_launcher_.get() 到 Context AdditionalInput

Execute阶段（算子内部）:
  算子Execute():
    ├─ ctx->LaunchKernel(func, dim, args)  // Mode A
    │   → launcher->Launch(func, dim, args, stream)
    │     → task_info_->DoLaunchKernel(func, dim, args, stream)
    ├─ ctx->LaunchKernel(func, dim, buf, size)  // Mode B
    │   → launcher->Launch(func, dim, buf, size, stream)
    │     → task_info_->DoLaunchKernel(func, dim, buf, size, stream)
```

### 对子模块的修改

- **graph_metadef**：新增 kernel_launcher.h、custom_kernel_launcher.h/.cc
- **runtime/v1**：无修改（KernelLauncher 在 graph_metadef）

---

# 特性2：EagerOpExecutionContext 修改

## 整体介绍

EagerOpExecutionContext 的 AdditionalInputIndex 删除 kLaunchSelfPtr/kLaunchFuncPtr，新增 kKernelLauncher。LaunchKernel 实现简化为调用 launcher->Launch()。

## 功能需求

### 功能需求1：AdditionalInputIndex 变更

#### 1. 介绍

删除 kLaunchSelfPtr 和 kLaunchFuncPtr，新增 kKernelLauncher，减少 1 个 AdditionalInput。

#### 2. 输入

无（枚举定义）

#### 3. 处理

```cpp
// eager_op_execution_context.h

enum class AdditionalInputIndex : uint32_t {
  kDeviceAllocator = 0,
  kStream,
  kKernelLauncher,   // 新增：替代 kLaunchSelfPtr + kLaunchFuncPtr
  kHostArgsBuffer,   // Mode B: 索引调整为 3（原 4）
  kHostArgsSize,     // Mode B: 索引调整为 4（原 5）
  kDeviceArgs        // Mode B: 索引调整为 5（原 6）
};
```

删除：
- `kLaunchSelfPtr`（原索引 2）
- `kLaunchFuncPtr`（原索引 3）

新增：
- `kKernelLauncher`（索引 2）

Mode B placeholder 索引调整：
- `kHostArgsBuffer`：原索引 4 → 新索引 3
- `kHostArgsSize`：原索引 5 → 新索引 4
- `kDeviceArgs`：原索引 6 → 新索引 5

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| AdditionalInputIndex | EagerOpExecutionContext | 简化 AdditionalInput |

### 功能需求2：LaunchKernel 实现简化

#### 1. 介绍

删除静态回调逻辑，改为调用 launcher->Launch()。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| launcher | AdditionalInput | KernelLauncher 指针 |

#### 3. 处理

```cpp
// eager_op_execution_context.cc

// 删除
using LaunchKernelFunc = ge::graphStatus (*)(void *self_ptr, aclrtFuncHandle func,
                                              uint32_t block_dim, void *host_buf,
                                              size_t args_size, rtStream stream);

// Mode A（简化）
ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func,
                                                       uint32_t block_dim,
                                                       const AnnotatedKernelArgs &args) {
  auto additional_start_index = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_start_index >= 0);
  
  auto *launcher = GetInputValue<KernelLauncher*>(
      additional_start_index + static_cast<int64_t>(AdditionalInputIndex::kKernelLauncher));
  GE_ASSERT_NOTNULL(launcher);
  
  auto stream = GetStream();
  
  return launcher->Launch(func, block_dim, args, stream);
}

// Mode B（简化）
ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func,
                                                       uint32_t block_dim,
                                                       void *host_buf,
                                                       size_t args_size) {
  auto additional_start_index = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_start_index >= 0);
  
  auto *launcher = GetInputValue<KernelLauncher*>(
      additional_start_index + static_cast<int64_t>(AdditionalInputIndex::kKernelLauncher));
  GE_ASSERT_NOTNULL(launcher);
  
  auto stream = GetStream();
  
  GE_ASSERT_NOTNULL(host_buf);
  GE_ASSERT_TRUE(args_size > 0U);
  
  return launcher->Launch(func, block_dim, host_buf, args_size, stream);
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| LaunchKernel 调用 | Context | 简化为 launcher->Launch() |

## 非功能需求

### 可维护性

删除静态回调逻辑，代码更清晰，易于理解。

### 可测试性

可通过 Mock KernelLauncher 测试 Launch 调用路径，无需 Mock 静态函数。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，Launch 调用路径简化 |
| 动态 Shape | 不适用 | 不涉及 |
| 动态 Shape 静态子图 | 适用 | 静态子图中 Launch 调用路径一致 |
| 离线场景 | 适用 | 不影响 OM 序列化 |
| 在线场景 | 适用 | 调用路径一致 |

## 性能

### 执行性能

Launch 调用路径简化：获取 launcher → launcher->Launch()

删除获取 self_ptr + launch_func 的两次 GetInputValue 调用，改为一次 GetInputValue + 虚函数调用。

开销：~ns 级，无显著差异。

## 接口设计

### 修改接口描述

**删除**：
```cpp
using LaunchKernelFunc = ge::graphStatus (*)(void *self_ptr, aclrtFuncHandle func,
                                              uint32_t block_dim, void *host_buf,
                                              size_t args_size, rtStream stream);
```

**新增**：
```cpp
enum class AdditionalInputIndex : uint32_t {
  kKernelLauncher = 2,  // 新增
  ...
};
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，AdditionalInputIndex 变更 |
| 接口兼容 | 接口行为兼容性 | 是，LaunchKernel 签名不变 |
| 接口兼容 | 接口有无兼容性 | 是，AdditionalInputIndex 变更需同步更新调用方 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证 placeholder 索引调整 |

---

# 特性3：CustomTaskInfo 修改

## 整体介绍

CustomTaskInfo 新增 kernel_launcher_ 成员，新增 DoLaunchKernel 非静态方法。Distribute 时构造 KernelLauncher 并传递到 Context。

## 功能需求

### 功能需求1：新增 kernel_launcher_ 成员

#### 1. 介绍

CustomTaskInfo 持有 KernelLauncher 实例，生命周期为 Graph 级。

#### 2. 输入

无（成员定义）

#### 3. 处理

```cpp
// custom_task_info.h

class CustomTaskInfo : public TaskInfo {
 private:
  // 新增
  std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
  
  // 已有成员保持不变
  gert::KernelContextHolder eager_context_holder_;
  std::shared_ptr<gert::memory::SinkOnlyAllocator> sink_only_allocator_;
  ...
};
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| kernel_launcher_ | CustomTaskInfo | 持有 KernelLauncher 实例 |

### 功能需求2：新增 DoLaunchKernel 非静态方法

#### 1. 介绍

新增两个 DoLaunchKernel 重载（Mode A/B），替代原有静态 LaunchKernel 方法。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| func | 算子 | Kernel 函数句柄 |
| block_dim | 算子 | Block 维度 |
| args/host_buf | 算子 | Args 数据 |
| stream | Context | 执行流 |

#### 3. 处理

```cpp
// custom_task_info.h

class CustomTaskInfo : public TaskInfo {
 public:
  // 新增：Mode A
  ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                 const gert::AnnotatedKernelArgs &args,
                                 rtStream stream);
  
  // 新增：Mode B
  ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                 void *host_buf, size_t args_size,
                                 rtStream stream);
  
  // 删除：静态 LaunchKernel
  // static ge::graphStatus LaunchKernel(void *self_ptr, ...) - 删除
};
```

```cpp
// custom_task_info.cc

// Mode A
ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
                                                uint32_t block_dim,
                                                const gert::AnnotatedKernelArgs &args,
                                                rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);
  
  auto *impl = args.impl_;
  GE_ASSERT_NOTNULL(impl);
  
  void *buf = const_cast<void*>(impl->buffer.data());
  size_t size = impl->buffer.size();
  
  auto &va_pool = davinci_model_->GetVaPoolManager();
  auto result = va_pool.Allocate(size);
  if (result.status != SUCCESS) {
    return static_cast<ge::graphStatus>(result.status);
  }
  
  host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
  device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
  segment_index_ = result.segment_index;
  args_size_ = size;
  
  std::memcpy(result.host_addr, buf, size);
  
  // Mode A: SaveSlotDescs
  SaveSlotDescs(args.GetSlotDescs());
  
  return ge::GRAPH_SUCCESS;
}

// Mode B
ge::graphStatus CustomTaskInfo::DoLaunchKernel(aclrtFuncHandle func,
                                                uint32_t block_dim,
                                                void *host_buf,
                                                size_t args_size,
                                                rtStream stream) {
  GE_ASSERT_NOTNULL(davinci_model_);
  GE_ASSERT_NOTNULL(host_buf);
  
  auto &va_pool = davinci_model_->GetVaPoolManager();
  auto result = va_pool.Allocate(args_size);
  if (result.status != SUCCESS) {
    return static_cast<ge::graphStatus>(result.status);
  }
  
  host_args_addr_ = reinterpret_cast<uint64_t>(result.host_addr);
  device_args_addr_ = reinterpret_cast<uint64_t>(result.va_ptr);
  segment_index_ = result.segment_index;
  args_size_ = args_size;
  
  std::memcpy(result.host_addr, host_buf, args_size);
  
  // Mode B: 填充 placeholder（索引调整为 3/4/5）
  auto* eager_context = reinterpret_cast<gert::EagerOpExecutionContext*>(eager_context_holder_.context_);
  if (eager_context != nullptr) {
    const auto compute_node_info = eager_context->GetComputeNodeInfo();
    if (compute_node_info != nullptr) {
      size_t additional_input_start = static_cast<size_t>(compute_node_info->GetInputsNum());
      
      // Update kHostArgsBuffer (index 3)
      auto* chain_host_buf = eager_context_holder_.context_->MutableInput(additional_input_start + 3U);
      if (chain_host_buf != nullptr) {
        chain_host_buf->Set(result.host_addr, nullptr);
      }
      
      // Update kHostArgsSize (index 4)
      auto* chain_size = eager_context_holder_.context_->MutableInput(additional_input_start + 4U);
      if (chain_size != nullptr) {
        size_t& size_ref = chain_size->GetValue<size_t>();
        size_ref = args_size;
      }
      
      // Update kDeviceArgs (index 5)
      auto* chain_device = eager_context_holder_.context_->MutableInput(additional_input_start + 5U);
      if (chain_device != nullptr) {
        chain_device->Set(result.va_ptr, nullptr);
      }
    }
  }
  
  return ge::GRAPH_SUCCESS;
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| DoLaunchKernel | CustomTaskInfo | 非静态 Launch 方法 |

### 功能需求3：Distribute 构造 KernelLauncher

#### 1. 介绍

Distribute 时构造 KernelLauncher 并传递到 Context AdditionalInput。

#### 2. 输入

| 输入项 | 来源 | 说明 |
|--------|------|------|
| this | CustomTaskInfo | 自身指针 |

#### 3. 处理

```cpp
// custom_task_info.cc

Status CustomTaskInfo::Distribute() {
  GE_ASSERT_NOTNULL(op_desc_);
  GELOGI("CustomTaskInfo Distribute Start, op: %s", op_desc_->GetName().c_str());
  
  AscendString op_type(op_desc_->GetType().c_str());
  auto custom_op_ptr = CustomOpFactory::CreateOrGetCustomOp(op_type);
  GE_ASSERT_NOTNULL(custom_op_ptr);
  
  auto* args_update_op = dynamic_cast<ArgsUpdateSinkableOp*>(custom_op_ptr);
  
  // ... ConstructCustomKernelContextInputsOutputs ...
  
  std::vector<void *> ws_vec;
  
  // 新增：构造 KernelLauncher
  kernel_launcher_ = std::make_unique<CustomKernelLauncher>(this);
  
  // 修改：AdditionalInput 构造
  std::vector<void*> additional_inputs;
  if (args_update_op != nullptr) {
    // Mode B: kKernelLauncher + placeholders（索引调整为 3/4/5）
    additional_inputs = {sink_only_allocator_.get(), stream_,
                         kernel_launcher_.get(),  // 新增
                         nullptr, nullptr, nullptr};
  } else {
    // Mode A: kKernelLauncher only
    additional_inputs = {sink_only_allocator_.get(), stream_,
                         kernel_launcher_.get()};  // 新增
  }
  
  eager_context_holder_ = gert::KernelRunContextBuilder()
      .Inputs(GetHoldersRawPtr(inputs_holder))
      .Inputs(additional_inputs)
      .Outputs(GetHoldersRawPtr(outputs_holder))
      .Outputs({&ws_vec})
      .Build(op_desc_);
  
  // ... 后续逻辑保持不变 ...
}
```

#### 4. 输出

| 输出项 | 目标 | 说明 |
|--------|------|------|
| KernelLauncher | Context AdditionalInput | 传递到 Context |

## 非功能需求

### 可维护性

删除静态 LaunchKernel 方法，改为非静态 DoLaunchKernel，逻辑更清晰。

### 可测试性

DoLaunchKernel 为非静态方法，可直接测试，无需传递 self_ptr。

### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，Distribute 构造 KernelLauncher |
| 动态 Shape | 不适用 | 不涉及 |
| 动态 Shape 静态子图 | 适用 | 静态子图中 Distribute 流程一致 |
| 离线场景 | 适用 | 不影响 OM 序列化 |
| 在线场景 | 适用 | Distribute 流程一致 |

## 性能

### 模型编译时长

kernel_launcher_ 构造开销 ~μs 级（make_unique），对加载时长影响 < 1ms。

### 执行性能

DoLaunchKernel 为非静态方法，直接访问成员，无需 static_cast<CustomTaskInfo*>(self_ptr)。

删除一次指针强转开销，~ns 级，无显著差异。

## 接口设计

### 新增接口描述

**新增**：
```cpp
ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                               const gert::AnnotatedKernelArgs &args,
                               rtStream stream);

ge::graphStatus DoLaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                               void *host_buf, size_t args_size,
                               rtStream stream);
```

**删除**：
```cpp
static ge::graphStatus LaunchKernel(void *self_ptr, aclrtFuncHandle func,
                                     uint32_t block_dim, void *host_buf,
                                     size_t args_size, rtStream stream);
```

### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 是，新增 DoLaunchKernel |
| 接口兼容 | 接口行为兼容性 | 是，删除静态方法，新增非静态方法 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，验证 DoLaunchKernel |

## 软件设计

### 关键数据结构

```cpp
std::unique_ptr<gert::KernelLauncher> kernel_launcher_;
```

### 流程设计

```
Distribute阶段:
  ├─ 构造 kernel_launcher_ = make_unique<CustomKernelLauncher>(this)
  ├─ additional_inputs = {allocator, stream, kernel_launcher_.get(), ...}
  ├─ 传递到 Context

Execute阶段:
  ├─ 算子 ctx->LaunchKernel(...)
  ├─ Context: launcher->Launch(...)
  ├─ CustomKernelLauncher: task_info_->DoLaunchKernel(...)
  ├─ CustomTaskInfo: DoLaunchKernel 直接访问成员
```

---

# 特性4：原文档同步更新

## 整体介绍

重构影响 Mode A/B 文档中的 LaunchKernel 交互描述，需同步更新。

## Mode A 文档更新清单

### 更新位置：特性2：AnnotatedKernelArgs + LaunchKernel

#### 删除静态回调描述

删除原有 LaunchKernel 调用链（静态回调模式）描述。

#### 新增 KernelLauncher 描述

新增 LaunchKernel 调用链（KernelLauncher 封装）描述：
- Context 获取 KernelLauncher 指针
- Context 调用 launcher->Launch()
- CustomKernelLauncher 委托执行 DoLaunchKernel

#### Context 携带 Launch 信息 表格更新

| AdditionalInputIndex | 原值 | 新值 |
|---------------------|------|------|
| kDeviceAllocator (0) | sink_only_allocator_ | sink_only_allocator_ |
| kStream (1) | stream_ | stream_ |
| kKernelLauncher (2) | **新增** | kernel_launcher_.get() |
| ~~kLaunchSelfPtr~~ (2) | **删除** | ~~this~~ |
| ~~kLaunchFuncPtr~~ (3) | **删除** | ~~LaunchKernel~~ |

### 更新位置：接口设计

删除 LaunchKernelFunc typedef 定义。

## Mode B 文档更新清单

### 更新位置：功能需求2.5：LaunchKernel与Context交互流程

#### Distribute placeholder 构造更新

```cpp
if (args_update_op != nullptr) {
  // Mode B: kKernelLauncher + placeholders（索引调整为 3/4/5）
  additional_inputs = {sink_only_allocator_.get(), stream_,
                       kernel_launcher_.get(),  // 新增
                       nullptr, nullptr, nullptr};
}
```

#### Context 携带 Launch 信息 表格更新

| AdditionalInputIndex | Distribute值 | LaunchKernel填充值 |
|---------------------|--------------|-------------------|
| kKernelLauncher (2) | **新增** kernel_launcher_.get() | - |
| ~~kLaunchSelfPtr~~ (2) | **删除** | ~~this~~ |
| ~~kLaunchFuncPtr~~ (3) | **删除** | ~~LaunchKernel~~ |
| kHostArgsBuffer (3) | nullptr | host_addr（原索引 4） |
| kHostArgsSize (4) | nullptr | args_size（原索引 5） |
| kDeviceArgs (5) | nullptr | va_ptr（原索引 6） |

#### LaunchKernel 填充 placeholder 索引调整

```cpp
// 索引调整为 3/4/5
auto* chain_host_buf = MutableInput(additional_input_start + 3U);  // kHostArgsBuffer
auto* chain_size = MutableInput(additional_input_start + 4U);      // kHostArgsSize
auto* chain_device = MutableInput(additional_input_start + 5U);    // kDeviceArgs
```

---

# DT设计

## 测试边界

**测试入口**：
- KernelLauncher：单元测试框架，验证 Launch 调用
- EagerOpExecutionContext：单元测试框架，验证 Launch 简化
- CustomTaskInfo：集成测试，完整 Distribute 流程

**测试出口**：
- KernelLauncher Launch 调用正确性
- placeholder 索引调整正确性
- DoLaunchKernel 非静态方法正确性

**打桩模块**：
- VaPoolManager（已有 UT）

## 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | KernelLauncher Launch 调用 | Mock CustomTaskInfo | UT |
| 功能 | CustomKernelLauncher 委托执行 | 验证 DoLaunchKernel 调用 | UT |
| 功能 | placeholder 索引调整 | Mode B Distribute 验证 | ST |
| 功能 | DoLaunchKernel 非静态方法 | 完整 Launch 流程 | UT |
| 兼容性 | Mode A/B 行为不变 | 对比重构前后 | ST |

### 新增 UT 测试文件

```cpp
// custom_kernel_launcher_unittest.cc
TEST(CustomKernelLauncherTest, LaunchModeA_Success) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _))
      .WillOnce(Return(GRAPH_SUCCESS));
  
  CustomKernelLauncher launcher(&task_info);
  AnnotatedKernelArgs args(...);
  EXPECT_EQ(launcher.Launch(nullptr, 0, args, nullptr), GRAPH_SUCCESS);
}

TEST(CustomKernelLauncherTest, LaunchModeB_Success) {
  MockCustomTaskInfo task_info;
  EXPECT_CALL(task_info, DoLaunchKernel(_, _, _, _, _))
      .WillOnce(Return(GRAPH_SUCCESS));
  
  CustomKernelLauncher launcher(&task_info);
  void *buf = malloc(1024);
  EXPECT_EQ(launcher.Launch(nullptr, 0, buf, 1024, nullptr), GRAPH_SUCCESS);
  free(buf);
}
```

## 测试框架设计

当前测试框架满足要求，新增 custom_kernel_launcher_unittest.cc。

---

# 验收标准

1. **功能验收**：
   - KernelLauncher 基类两个 Launch 重载正确
   - CustomKernelLauncher 委托执行正确
   - EagerOpExecutionContext Launch 简化正确
   - CustomTaskInfo DoLaunchKernel 非静态方法正确
   - placeholder 索引调整正确（3/4/5）

2. **性能验收**：
   - 加载时长增加 < 1ms
   - 执行 Launch 调用开销无显著差异（~ns 级）

3. **兼容性验收**：
   - Mode A/B 行为不变
   - 算子调用 LaunchKernel 签名不变

4. **代码质量验收**：
   - 遵循编码军规
   - 单元测试覆盖率 > 80%
   - 集成测试通过率 100%

---

# 设计文档检查结果

- [x] 跨特性交叉影响：已按 cross_feature_check.md 逐场景分析，方案涉及 graph_metadef/ 和 runtime/v1/，已检查静态Shape、动态Shape静态子图、离线场景、在线场景，方案与现有刷新机制兼容，不影响RT2动态shape执行流程。
- [x] 关键特性设计原则：已加载 memory-constraints.md，方案遵循执行热路径零分配原则（新增虚函数调用开销 ~ns 级），遵循生命周期管理原则（kernel_launcher_ 为 Graph 级），无突破已有设计原则。

---

**文档版本**：v1.0  
**创建日期**：2026-05-12  
**作者**：Agent
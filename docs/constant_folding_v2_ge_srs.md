# 常量折叠 V2 接口适配 — ge 仓 SRS

## 1. 背景

### 1.1 需求来源

legacy 包下线后，常量折叠链路中原位于 CANN 仓和黄区 ops 仓的代码需要迁移到 ge 仓，同时适配 opbase 仓新增的 V2 接口。本文只覆盖 **ge 仓侧的改动**，opbase 仓侧改动详见 [`constant_folding_v2_opbase_srs.md`](constant_folding_v2_opbase_srs.md)。

### 1.2 调用流程对比

**迁移前**：

```
ge 仓 host_cpu_engine → 黄区ops仓 host_cpu_kernel_wrapper → ge 仓 folding.cc → opbase 仓 RunCpuKernel
```

**迁移后**：

```
ge 仓 host_cpu_engine → ge 仓 host_cpu_kernel_wrapper → ge 仓 folding.cc → opbase 仓 RunCpuKernelV2
```

### 1.3 涉及 PR（ge 仓）

| 仓库 | PR |
| --- | --- |
| ge | https://gitcode.com/cann/ge/pull/1824 |

**依赖**：opbase PR #299、runtime PR #1522 合入在前。

---

## 2. 硬件约束

不涉及。本次修改不区分具体设备形态，适用于所有支持 AICPU 常量折叠的硬件平台。

---

## 3. 特性描述

本次 ge 仓侧改动包括：

1. **host_cpu_kernel_wrapper 迁移**：新增 ge/cpu_engine/aicpu_const_folding/host_cpu_kernel_wrapper.cpp/.h（原位于黄区 ops 仓），与 folding.cc 一起编译为 `libaicpu_const_folding.so`。
2. **host_cpu_engine 加载策略调整**：`LoadLib` 新增 `require_init` 参数；优先加载新 SO 名 `libaicpu_const_folding.so`，失败时回退加载旧名 `libops_host_cpu.so`。
3. **folding.cc V2 接口适配**：通过 dlsym 动态绑定 opbase V2 成员函数。为规避 opbase 静态库 hidden visibility 带来的**多单例**问题，V2 函数指针与 Instance 按 **dlopen handle 严格配对**。
4. **`weak_cpu_kernel_register.h`**：header 代理，屏蔽 ge 侧对 opbase 实现头文件的直接依赖。
5. **目录内 `libconstant_folding_ops.so` 排除**：该 so 由 `host_cpu_engine` 独立加载，`IsConstantFoldingSo` 排除之，避免重复 dlopen。

---

## 4. 功能需求

### 4.1 介绍

常量折叠（Constant Folding）是图编译期间的优化手段，将输入已知的算子提前计算并把结果嵌入图中。本文档聚焦 ge 仓对 V2 接口的适配与 SO 加载流程的调整。

### 4.2 流程图 & 修改点

#### 4.2.1 整体初始化流程

```
┌─────────────────────────────────┐
│     HostCpuEngine::Initialize   │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  加载 libconstant_folding_ops.so│  ← 原V1常量折叠SO
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  LoadAicpuConstFoldingSo()      │  ← 【修改1】原LoadOpsHostCpuNew
│  加载 libaicpu_const_folding.so │  ← 【修改2】原libops_host_cpu.so
│  require_init=true: 要求Init成功│  ← 【修改8】
│  失败则回退 libops_host_cpu.so  │
└──────────────┬──────────────────┘
               │ SO内 REGISTER_HOST_CPU_OP_BUILDER
               ▼
┌─────────────────────────────────┐
│  extern "C" Initialize()        │  ← host_cpu_kernel_wrapper.cpp
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  InitCpuConstantFoldingNew()    │  ← folding.cc
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  LoadConstantFoldingSo()        │
│  遍历 lib*constant_folding_     │
│  ops.so, 排除                   │
│  libconstant_folding_ops.so     │  ← 【修改9】
└──────────────┬──────────────────┘
               │ 每个 SO 加载成功后
               ▼
┌──────────────────────────────────────┐
│  TryBindV2Symbols(handle)            │ ← 【修改3】per-handle 绑定
│  从同一 handle 取:                   │
│  - Instance (静态函数)               │
│  - GetCpuKernelV2                    │
│  - GetAllRegisteredOpTypesV2         │
│  - RunCpuKernelV2                    │
│  组成 V2ModuleBinding 存入 vector    │
└──────────────┬───────────────────────┘
               ▼
┌─────────────────────────────────────┐
│  注册 V1 算子                        │
│  (Instance().GetAllRegisteredOpTypes)│
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│  遍历每个 V2ModuleBinding, 用本     │
│  binding.instance 作 this 调 本     │
│  binding.get_all_registered_op_     │
│  types_v2, 注册算子                 │
└─────────────────────────────────────┘
```

#### 4.2.2 常量折叠计算流程

```
┌─────────────────────────────────┐
│  CpuConstantFoldingComputeNew   │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  LookupKernel(op_type, hit)     │  ← 【修改5】
│  遍历每个 V2ModuleBinding:      │
│   kernel = binding.get_cpu_     │
│            kernel_v2(binding.   │
│            instance, op_type)   │
│   命中则返回 (kernel, binding)  │
│  全部未命中 → V1 fallback       │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  BuildNodeDef / InputTensors /  │  ← 【修改6】子函数拆分
│  OutputTensors / NodeDefAttrs   │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  命中 V2? ─→ hit_binding->run_  │  ← 【修改7】
│              cpu_kernel_v2(     │
│              hit_binding->      │
│              instance, ctx)     │
│  未命中 ─→ V1 RunCpuKernel      │
└─────────────────────────────────┘
```

#### 4.2.3 修改点汇总

| 编号 | 修改位置 | 修改内容 |
| --- | --- | --- |
| 1 | ge/base/host_cpu_engine | `LoadOpsHostCpuNew` 重命名为 `LoadAicpuConstFoldingSo` |
| 2 | ge/base/host_cpu_engine | SO 名从 `libops_host_cpu.so` 改为 `libaicpu_const_folding.so` |
| 3 | ge/cpu_engine/folding.cc | 新增 `TryBindV2Symbols`，**per-handle 绑定** Instance+3个V2成员函数到 `V2ModuleBinding` |
| 4 | ge/cpu_engine/folding.cc | Init 阶段遍历所有 `V2ModuleBinding`，分别用各自 Instance 注册 V2 算子 |
| 5 | ge/cpu_engine/folding.cc | 新增 `LookupKernel(op_type, hit_binding)`，返回命中的 binding 指针 |
| 6 | ge/cpu_engine/folding.cc | Compute 拆分为 `BuildInputTensors`/`BuildOutputTensors`/`BuildNodeDefAttrs`/`BuildNodeDef` |
| 7 | ge/cpu_engine/folding.cc | Compute 阶段严格使用 `hit_binding` 的 run_cpu_kernel_v2 + instance，V2/V1 不可混用跨 binding |
| 8 | ge/base/host_cpu_engine | `LoadLib` 增加 `require_init` 参数，为 true 时要求 Initialize 符号存在且执行成功才返回 SUCCESS |
| 9 | ge/cpu_engine/folding.cc | `IsConstantFoldingSo` 排除 `libconstant_folding_ops.so`（该 SO 由 host_cpu_engine 单独加载） |
| 10 | ge/cpu_engine/ | 新增 `host_cpu_kernel_wrapper.cpp/.h`（从黄区 ops 仓迁移） |
| 11 | ge/cpu_engine/ | 新增 `weak_cpu_kernel_register.h`，头文件代理 |
| 12 | ge/cpu_engine/CMakeLists.txt | 新增编译源文件、include 路径、链接库；新增 `HOST_VISIBILITY` 编译定义使 `Initialize` 符号可见 |

### 4.3 per-handle 绑定设计说明（关键）

**问题**：opbase 将 `cpu_kernel_register.cc` 编入 `aicpu_context` 静态库，并以 `-fvisibility=hidden` 编译。每个静态链接了 `aicpu_context` 的 `libXXX_constant_folding_ops.so` 拥有**独立**的 `CpuKernelRegister::Instance()` 单例与 `creatorMapV2_`；dynamic linker 不会合并这些符号。

**后果**：若 ge 侧从 handleA dlsym 到 `GetAllRegisteredOpTypesV2`，却传入本 so 的 Instance（或另一个 handleB 的 Instance）作为 `this`，则 this 与成员函数归属不一致，读到的 map 为空甚至 coredump。

**解决**：`V2ModuleBinding` 结构体把来自**同一 handle** 的 Instance 指针与三个 V2 成员函数打包在一起；所有调用严格按 binding 取 instance 作 this。支持同时存在多个 V2 ops so。

**数据结构**：

```cpp
struct V2ModuleBinding {
  void *handle;
  aicpu::CpuKernelRegister *instance;              // dlsym kInstanceSym 后调用取址
  GetCpuKernelV2Fn get_cpu_kernel_v2;
  GetAllRegisteredOpTypesV2Fn get_all_registered_op_types_v2;
  RunCpuKernelV2Fn run_cpu_kernel_v2;
};
std::vector<V2ModuleBinding> g_v2_bindings;
```

---

## 5. 性能需求

不涉及。本次修改为代码迁移和接口适配，不改变常量折叠计算逻辑。dlsym 绑定仅在初始化阶段完成一次，运行时仅做函数指针调用开销，与 V1 同阶。

---

## 6. 质量需求

### 6.1 可测试性

| 测试项 | UT | 说明 |
| --- | --- | --- |
| 初始化成功 | `InitCpuConstantFoldingNew_Success` | 设置 ASCEND_HOME_PATH，验证返回 0 |
| 环境变量缺失 | `InitCpuConstantFoldingNew_NoEnvFail` | 验证返回 -1 |
| SO 遍历加载 | `InitCpuConstantFoldingNew_LoadSoTraversal` | 创建匹配 `lib*constant_folding_ops.so` 的空文件，验证遍历与排除逻辑 |
| 路径尾部斜杠处理 | `InitCpuConstantFoldingNew_PathWithTrailingSlash` | 验证路径拼接正确 |
| Compute 成功 | `CpuConstantFoldingComputeNew_Success` | 构造含多种属性的算子，验证返回 0 |
| 输入缺失 | `CpuConstantFoldingComputeNew_MissingInput` | 返回 -1 |
| 输出缺失 | `CpuConstantFoldingComputeNew_MissingOutput` | 返回 -1 |
| 多 ops.so 不 crash | `InitCpuConstantFoldingNew_MultiOpsSoNoCrash` | 多个 `lib*_constant_folding_ops.so` 共存，Init + Compute 全路径不崩（覆盖 per-handle 绑定的修复） |

### 6.2 DFX

- 初始化和计算关键路径均有 INFO 日志；异常路径有 WARN/ERROR。
- 初始化失败返回 -1（转 `GRAPH_FAILED`），计算失败返回 -1。
- 日志级别：
  - `AICPUE_LOGI`：关键流程节点
  - `AICPUE_LOGW`：非致命异常（目录不存在、dlopen 失败、V2 回退 V1、I/O 缺失）
  - `AICPUE_LOGE`：致命错误（环境变量缺失）
  - `AICPUE_LOGD`：属性添加详情

---

## 7. 异常场景

| 场景 | 现象 | 处理策略 |
| --- | --- | --- |
| ASCEND_HOME_PATH 未设置 | 无法取 SO 路径 | 打 ERROR，返回 -1 |
| SO 目录不存在 | opendir 返 null | 打 WARN，仅用 V1 |
| SO dlopen 失败 | handle 为空 | 打 WARN（含 dlerror），跳过 |
| V2 符号未找到 | dlsym 返 null | 该 binding 未添加到 `g_v2_bindings`，自动走 V1 |
| V2 算子未命中 | 所有 binding 的 get_cpu_kernel_v2 均返 nullptr（opbase 内 `GetCpuKernelV2` 不再回退 V1） | 打 INFO 日志，回退本地 V1 `GetCpuKernel` |
| 算子未注册 | V1 V2 均未命中 | 打 WARN，Compute 返回 -1 |
| Input/Output Tensor 缺失 | map 查不到 key | 打 WARN，返回 -1 |
| OpDesc 取不到 | GetOpDescFromOperator 返 null | 打 WARN，返回 -1 |
| Protobuf 分配失败 | mutable_*/add_* 返 null | 直接返回 -1 |
| libaicpu_const_folding.so 加载失败 | LoadLib 非 SUCCESS | 回退加载 libops_host_cpu.so |
| Initialize 符号不存在（require_init=true） | dlsym 返 null | LoadLib 返 INTERNAL_ERROR，触发回退（根因: `-fvisibility=hidden` 下需在 CMakeLists 定义 `HOST_VISIBILITY`） |
| Initialize 执行失败（require_init=true） | initialize 返 非 SUCCESS | LoadLib 返 INTERNAL_ERROR，触发回退 |
| libconstant_folding_ops.so 重复加载 | 被 LoadConstantFoldingSo 和 host_cpu_engine 双重加载 | `IsConstantFoldingSo` 排除，仅由 host_cpu_engine 加载 |

---

## 8. 对外接口

### 8.1 extern "C" 接口（folding.cc 提供）

```
InitCpuConstantFoldingNew(create_fn)
  入参: create_fn — 工厂函数指针，返回 HostCpuOp 实例
  返回: 0 成功 / -1 失败

CpuConstantFoldingComputeNew(op, inputs, outputs)
  入参: op — 算子描述；inputs/outputs — Tensor 映射
  返回: 0 成功 / -1 失败
```

### 8.2 extern "C" Initialize (host_cpu_kernel_wrapper.cpp)

```
int32_t Initialize(const HostCpuContext &ctx)
  由 host_cpu_engine 在 dlopen 后通过 dlsym 查找并调用。
  可见性要求: 编译时需定义 HOST_VISIBILITY，使
    FMK_FUNC_HOST_VISIBILITY 展开为 __attribute__((visibility("default")))
```

---

## 9. 其他模块告知 / 适配

| 模块 | 适配内容 |
| --- | --- |
| **opbase 仓** | 先合入 PR #299（详见对应 SRS） |
| **runtime 仓** | 先合入 PR #1522 |
| **黄区 ops 仓** | ge PR 合入后，可废弃其 host_cpu_kernel_wrapper |
| **部署/打包** | SO 产物名变更：`libops_host_cpu.so` → `libaicpu_const_folding.so`，部署路径 `{ASCEND_AICPU_PATH}/compiler/lib64/` 不变 |

**合入顺序**：runtime PR #1522 → opbase PR #299 → ge PR #1824

---

## 10. 软件详细设计

### 10.1 关键伪代码

```
FUNCTION TryBindV2Symbols(handle):
    binding = V2ModuleBinding{handle}
    inst_fn = dlsym(handle, "_ZN5aicpu17CpuKernelRegister8InstanceEv")
    IF inst_fn == NULL: RETURN                 // 无 Instance 不建 binding
    binding.instance = &inst_fn()              // 调用该 so 的 Instance
    binding.get_cpu_kernel_v2  = dlsym(handle, kGetCpuKernelV2Sym)
    binding.get_all_types_v2   = dlsym(handle, kGetAllRegisteredOpTypesV2Sym)
    binding.run_cpu_kernel_v2  = dlsym(handle, kRunCpuKernelV2Sym)
    IF 三者全为空: RETURN
    g_v2_bindings.push_back(binding)

FUNCTION InitCpuConstantFoldingNew(create_fn):
    path = ENV(ASCEND_HOME_PATH)
    IF empty: LOG_ERROR; RETURN -1
    LoadConstantFoldingSo(base_path)           // 遍历目录 + TryBindV2Symbols
    RegisterHostCpuOp(Instance().GetAllRegisteredOpTypes(), create_fn)   // V1
    FOR binding IN g_v2_bindings:
        v2_ops = binding.get_all_types_v2(binding.instance)             // 配对调用!
        RegisterHostCpuOp(v2_ops, create_fn)
    RETURN 0

FUNCTION LookupKernel(op_type, OUT hit_binding):
    FOR binding IN g_v2_bindings:
        k = binding.get_cpu_kernel_v2(binding.instance, op_type)
        IF k != NULL: hit_binding = &binding; RETURN k
    hit_binding = NULL
    RETURN Instance().GetCpuKernel(op_type)                              // V1 fallback

FUNCTION CpuConstantFoldingComputeNew(op, inputs, outputs):
    op_type = op.GetOpType()
    (kernel, hit_binding) = LookupKernel(op_type)
    IF kernel == NULL: RETURN -1
    node_def = BuildNodeDef(...)
    ctx.Init(&node_def)
    IF hit_binding != NULL:
        ret = hit_binding->run_cpu_kernel_v2(hit_binding->instance, ctx) // 严格配对
    ELSE:
        ret = Instance().RunCpuKernel(ctx)
    RETURN ret == 0 ? 0 : -1
```

### 10.2 V2 ABI 符号名（`_GLIBCXX_USE_CXX11_ABI=0`）

| 接口 | mangled |
| --- | --- |
| `CpuKernelRegister::Instance` | `_ZN5aicpu17CpuKernelRegister8InstanceEv` |
| `GetCpuKernelV2` | `_ZN5aicpu17CpuKernelRegister14GetCpuKernelV2ERKSs` |
| `GetAllRegisteredOpTypesV2` | `_ZNK5aicpu17CpuKernelRegister25GetAllRegisteredOpTypesV2Ev` |
| `RunCpuKernelV2` | `_ZN5aicpu17CpuKernelRegister14RunCpuKernelV2ERNS_16CpuKernelContextE` |

---

## 11. 日志设计

### 11.1 初始化阶段

| 级别 | 日志 | 触发 |
| --- | --- | --- |
| INFO | `Init cpu constant folding begin.` | 进入初始化 |
| ERROR | `ASCEND_HOME_PATH environment variable not found` | 环境变量缺失 |
| INFO | `ASCEND_HOME_PATH is {path}` | 取到环境变量 |
| WARN | `Failed to open directory: {path}` | 目录不存在 |
| INFO | `Found constant folding so: {path}` | 发现匹配 SO |
| WARN | `dlopen failed: {path}, reason: {dlerror}` | SO 加载失败 |
| INFO | `Successfully loaded: {path}` | 加载成功 |
| INFO | `Instance symbol not found in handle, skip V2 binding.` | 无 Instance 符号（非 V2 so） |
| INFO | `V2 symbols not found in handle, skip V2 binding.` | 三个 V2 符号都不在 |
| INFO | `Registered V1 ops: {count}` | V1 注册完成 |
| INFO | `Registered V2 ops from handle {h}: {count}` | V2 注册完成（每 binding 一条） |

### 11.2 计算阶段

| 级别 | 日志 | 触发 |
| --- | --- | --- |
| INFO | `Enter cpu op[{type}].` | 进入计算 |
| INFO | `Op[{type}] V2 not hit, fallback to V1.` | V2 查找未命中，回退 V1 处理（正常路径，非异常）|
| WARN | `Op[{type}] is not registered.` | V1 V2 均未注册 |
| INFO | `RunCpuKernelV2 op[{type}].` / `RunCpuKernel op[{type}].` | 执行路径 |
| INFO | `Finish cpu op[{type}].` | 完成 |

---

## 12. 函数描述

### 12.1 folding.cc

| 函数 | 职责 |
| --- | --- |
| `IsConstantFoldingSo` | 判断文件名匹配 `lib*constant_folding_ops.so` 且 ≠ `libconstant_folding_ops.so` |
| `TryBindV2Symbols` | 从 handle dlsym Instance + 3 个 V2 成员函数，组装 `V2ModuleBinding` |
| `LoadConstantFoldingSo` | 遍历目录加载匹配 SO 并调用 `TryBindV2Symbols` |
| `RegisterHostCpuOp` | 将算子类型列表注册到 HostCpuOp 工厂（过滤黑名单） |
| `InitCpuConstantFoldingNew` | extern "C" 初始化入口 |
| `LookupKernel` | 在所有 binding 中查找 V2 算子，未命中则 V1 fallback；返回命中的 binding |
| `BuildInputTensors` / `BuildOutputTensors` / `BuildNodeDefAttrs` / `BuildNodeDef` | 构建 NodeDef 的拆分子函数 |
| `CpuConstantFoldingComputeNew` | extern "C" 计算入口，使用命中 binding 的 Instance 执行 |

### 12.2 host_cpu_engine.cc

| 函数 | 修改内容 |
| --- | --- |
| `LoadAicpuConstFoldingSo` | 原 `LoadOpsHostCpuNew` 重命名；`libops_host_cpu.so` → `libaicpu_const_folding.so`；`require_init=true` |
| `LoadLib` | 增加 `require_init` 参数（默认 false）。true 时要求 Initialize 存在且返回 SUCCESS |
| `Initialize` | 调 `LoadAicpuConstFoldingSo`，失败回退加载 `libops_host_cpu.so` |

### 12.3 host_cpu_kernel_wrapper.cpp

| 函数 | 职责 |
| --- | --- |
| `Initialize` (extern "C") | SO 加载时框架自动调用，转调 InitCpuConstantFoldingNew |
| `HostCpuKernelWrapperOpV2::Compute` | 常量折叠计算代理，调 CpuConstantFoldingComputeNew |

---

## 13. 多线程多模块时序

1. `HostCpuEngine::Initialize` 外层 `std::mutex` 保证只执行一次 SO 加载。
2. `g_v2_bindings` 仅在初始化阶段写，计算阶段只读；初始化锁保护下无竞争。
3. opbase `creatorMapV2_` 由 opbase 内部的 `g_mutexV2` 保护，ge 侧无感知。

---

## 14. 系统函数使用

| 系统函数 | 位置 | 用途 | 注意 |
| --- | --- | --- | --- |
| `dlopen` | `LoadConstantFoldingSo` | 加载常量折叠 SO | `RTLD_NOW \| RTLD_GLOBAL` |
| `dlsym` | `TryBindV2Symbols` | 查找 Instance 与 V2 成员函数 mangled 名 | 返 null 表示不可用，跳过该 binding |
| `opendir/readdir/closedir` | `LoadConstantFoldingSo` | 遍历目录 | opendir 失败打 WARN |
| `realpath` | `GetRealPath` | 路径规范化 | 缓冲区 PATH_MAX |
| `getenv`（`MM_SYS_GET_ENV`） | `InitCpuConstantFoldingNew` | 取环境变量 | MMPA 安全封装 |

### 14.1 兼容性说明

- **ABI**：ge 与 opbase 均 `_GLIBCXX_USE_CXX11_ABI=0`，dlsym 用 ABI=0 mangled 名。mangled 名以常量字符串集中管理 (`kInstanceSym` / `kGetCpuKernelV2Sym` 等)。
- **SO 名**：新名失败自动回退旧名，新旧部署都能工作。
- **V1/V2 并存**：每个 binding 独立，opbase 未升级时 `g_v2_bindings` 为空，完全走 V1 路径。

---

## 15. V2 反向索引（op_type → binding）性能优化

### 15.1 背景

若典型场景 4 个 V2 ops.so、每 so ≈ 300 op_type，`LookupKernel` 原设计按 `g_v2_bindings` 顺序逐 binding 调用 `get_cpu_kernel_v2`，每次调用在 opbase 内部需抢 `g_mutexV2` 互斥锁 + `std::map<string, creator_fn>` O(log N) 查询 + 创建 shared_ptr。4 次查询在未命中时累计 4 次加解锁。大量图节点 Compute 时锁竞争可观。

### 15.2 设计选型

| 方案 | 查找复杂度 | 内存 | 线程安全 | 评价 |
| --- | --- | --- | --- | --- |
| A. 原实现（遍历 + opbase 查询） | N_so × (lock + log₂N_per_so) | 0 | opbase 锁 | 基线，锁竞争明显 |
| B. **Init 期构建反向索引 `unordered_map<op_type, const V2ModuleBinding*>`** | **O(1) 无锁** | ~24 KB（1200 条） | 初始化阶段写、计算阶段只读，天然安全 | **✅ 选定** |
| C. 懒加载缓存 | 首次 miss 昂贵 | 同 B | 需双重检查锁 | 复杂度高 |

选 **方案 B**：Init 后索引只读，Compute 期纯 hash 查询；最坏情况 ≤50 ns，比原方案快 ~20 倍；内存增量可忽略。

### 15.3 实现要点

```cpp
struct V2ModuleBinding {
  void *handle;
  std::string so_name;                // 新增：basename，用于外层日志
  aicpu::CpuKernelRegister *instance;
  GetCpuKernelV2Fn get_cpu_kernel_v2;
  GetAllRegisteredOpTypesV2Fn get_all_registered_op_types_v2;
  RunCpuKernelV2Fn run_cpu_kernel_v2;
};
static std::vector<V2ModuleBinding> g_v2_bindings;
static std::unordered_map<std::string, const V2ModuleBinding *> g_v2_op_index;
```

**InitCpuConstantFoldingNew** 末尾构建索引：

```cpp
g_v2_op_index.clear();
for (const auto &binding : g_v2_bindings) {
  auto ops = binding.get_all_registered_op_types_v2(binding.instance);
  for (const auto &op_type : ops) {
    auto ret = g_v2_op_index.emplace(op_type, &binding);
    if (!ret.second) {
      AICPUE_LOGW("Op[%s] V2 already registered in so[%s], skip so[%s] (first-load-wins).",
                  op_type.c_str(), ret.first->second->so_name.c_str(), binding.so_name.c_str());
    }
  }
}
```

**LookupKernel** 改为 O(1)：

```cpp
auto it = g_v2_op_index.find(op_type);
if (it != g_v2_op_index.cend()) {
  hit_binding = it->second;
  return hit_binding->get_cpu_kernel_v2(hit_binding->instance, op_type);
}
hit_binding = nullptr;
return Instance().GetCpuKernel(op_type);   // V1 fallback
```

### 15.4 跨 so 重复注册策略

**First-load-wins**：多 so 同 op_type V2 注册时，索引保留首个绑定，WARN 日志标注被跳过的 so。原因：

1. 保持行为可预测（按 `readdir` 顺序确定）。
2. 避免运行时计数器 / 引用开销。
3. 生产配置不鼓励跨 so 重复算子。

### 15.5 日志外层化（需求变更）

opbase 侧 `GetCpuKernelV2` 内部的 `KERNEL_LOG_INFO("not registered in V2")` 已移除。ge 侧在 `CpuConstantFoldingComputeNew` 中统一打印查询语义：

| 级别 | 日志 | 触发 |
| --- | --- | --- |
| INFO | `Op[%s] V2 kernel hit in so[%s].` | V2 命中 |
| INFO | `Op[%s] V2 not hit, use V1 kernel from local register.` | V2 未命中 |
| INFO | `RunCpuKernelV2 op[%s] in so[%s].` | V2 执行 |
| INFO | `RunCpuKernel op[%s] (V1).` | V1 执行 |

这样多 so 部署下每次 Compute 仅产生 1 条查询日志（原来 N_so 条 not-registered），且能明确显示命中来源 so。

### 15.6 UT 覆盖

| UT | 覆盖点 |
| --- | --- |
| `CpuConstantFoldingComputeNew_Success` | V2 命中分支 |
| `CpuConstantFoldingComputeNew_V2Miss_FallbackV1` | V2 反向索引未命中 → V1 fallback 路径 |
| `InitCpuConstantFoldingNew_MultiOpsSoNoCrash` | 多 so 初始化 + 索引构建不 crash |


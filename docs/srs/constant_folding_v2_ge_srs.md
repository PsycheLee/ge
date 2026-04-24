# 常量折叠 V2 接口适配 — ge 仓 SRS

## 1. 背景

### 1.1 需求来源

legacy 包下线后，常量折叠链路中原位于 CANN 仓和黄区 ops 仓的代码需要迁移到 ge 仓，同时适配 opbase 仓新增的 V2 接口。本文只覆盖 **ge 仓侧的改动**，opbase 仓侧改动详见 [`constant_folding_v2_opbase_srs.md`](constant_folding_v2_opbase_srs.md)。

### 1.2 调用流程对比

**迁移前**：

```
ge 仓 host_cpu_engine → 黄区ops仓 host_cpu_kernel_wrapper → ge 仓 folding.cc → opbase 仓 RunCpuKernel (C++ 直链)
```

**迁移后**：

```
ge 仓 host_cpu_engine → ge 仓 host_cpu_kernel_wrapper → ge 仓 folding.cc
                                                              │  dlopen + dlsym (C ABI 裸名)
                                                              ▼
                                                       opbase 仓 RunCpuKernelV2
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

1. **host_cpu_kernel_wrapper 迁移**：新增 `compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/host_cpu_kernel_wrapper.cpp/.h`（原位于黄区 ops 仓），与 `folding.cc` 一起编译为 `libaicpu_const_folding.so`。
2. **host_cpu_engine 加载策略调整**：`LoadLib` 拆分为 `DlopenLib` + `InvokeLibInitialize`；优先加载新 SO 名 `libaicpu_const_folding.so`，失败时回退加载旧名 `libops_host_cpu.so`。
3. **folding.cc V2 接口适配**：通过 dlopen + dlsym 绑定 opbase 暴露的 C ABI 裸名符号 `GetAllRegisteredOpTypesV2` / `IsRegisteredV2` / `RunCpuKernelV2`。每个 ops.so 对应一个 `V2ModuleBinding`；Init 阶段一次性构建 `op_type → binding*` 反向索引，运行期 O(1) 命中。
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
│  加载 libconstant_folding_ops.so│  ← V1 常量折叠 SO
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  LoadAicpuConstFoldingSo()      │  ← 【修改1】原 LoadOpsHostCpuNew
│  加载 libaicpu_const_folding.so │  ← 【修改2】原 libops_host_cpu.so
│  失败回退 libops_host_cpu.so    │
└──────────────┬──────────────────┘
               │ SO 内 REGISTER_HOST_CPU_OP_BUILDER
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
┌─────────────────────────────────────┐
│  TryBindV2Symbols(handle, so_name)  │  ← 【修改3】per-handle 绑定
│  从同一 handle dlsym C ABI 裸名:    │
│  - GetAllRegisteredOpTypesV2        │
│  - IsRegisteredV2                   │
│  - RunCpuKernelV2                   │
│  组成 V2ModuleBinding 存入 vector   │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│  注册 V1 算子                       │
│  Instance().GetAllRegisteredOpTypes │
└──────────────┬──────────────────────┘
               ▼
┌─────────────────────────────────────┐
│  遍历 g_v2_bindings, 调本 binding   │
│  的 get_all_op_types() 拿 vector,   │
│  逐项 emplace 到 g_v2_op_index      │
│  (first-load-wins, WARN 标记冲突)   │
└─────────────────────────────────────┘
```

#### 4.2.2 常量折叠计算流程

```
┌─────────────────────────────────┐
│  CpuConstantFoldingComputeNew   │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  LookupV2Binding(op_type)       │  ← 【修改5】O(1) 反向索引查询
│  it = g_v2_op_index.find(...)   │
│  命中 → 返回 binding             │
│  未命中 → 返回 nullptr           │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  BuildNodeDef / InputTensors /  │  ← 【修改6】子函数拆分
│  OutputTensors / NodeDefAttrs   │
└──────────────┬──────────────────┘
               ▼
┌─────────────────────────────────┐
│  hit_binding != nullptr ?       │  ← 【修改7】严格按 binding 取符号
│  yes → hit->run_cpu_kernel(ctx) │
│  no  → V1 fallback              │
│        Instance().RunCpuKernel  │
└─────────────────────────────────┘
```

#### 4.2.3 修改点汇总

| 编号 | 修改位置 | 修改内容 |
| --- | --- | --- |
| 1 | `base/host_cpu_engine` | `LoadOpsHostCpuNew` 重命名为 `LoadAicpuConstFoldingSo` |
| 2 | `base/host_cpu_engine` | SO 名从 `libops_host_cpu.so` 改为 `libaicpu_const_folding.so`，失败回退旧名 |
| 3 | `compiler/.../folding.cc` | 新增 `TryBindV2Symbols`，**per-handle 绑定** 三个 C ABI 函数指针到 `V2ModuleBinding` |
| 4 | `compiler/.../folding.cc` | Init 阶段遍历所有 binding，调 `get_all_op_types()` 直接拿 `std::vector<std::string>` 注册 V2 算子 |
| 5 | `compiler/.../folding.cc` | 新增 `LookupV2Binding(op_type)`，基于 `g_v2_op_index` O(1) 命中 |
| 6 | `compiler/.../folding.cc` | Compute 拆分为 `BuildInputTensors`/`BuildOutputTensors`/`BuildNodeDefAttrs`/`BuildNodeDef` |
| 7 | `compiler/.../folding.cc` | Compute 阶段严格使用 `hit_binding->run_cpu_kernel(ctx)`，V2/V1 不可混用跨 binding |
| 8 | `base/host_cpu_engine` | `LoadLib` 拆分为 `DlopenLib` + `InvokeLibInitialize`，便于单元测试和错误日志统一 |
| 9 | `compiler/.../folding.cc` | `IsConstantFoldingSo` 排除 `libconstant_folding_ops.so`（该 SO 由 host_cpu_engine 单独加载） |
| 10 | `compiler/.../` | 新增 `host_cpu_kernel_wrapper.cpp/.h`（从黄区 ops 仓迁移） |
| 11 | `compiler/.../` | 新增 `weak_cpu_kernel_register.h`，头文件代理 |
| 12 | `compiler/.../CMakeLists.txt` | 新增编译源文件、include 路径、链接库；新增 `HOST_VISIBILITY` 编译定义使 `Initialize` 符号可见 |

### 4.3 per-handle 绑定 + 反向索引设计说明（关键）

**问题**：opbase 将 `cpu_kernel_register.cc` 编入 `aicpu_context` 静态库，并以 `-fvisibility=hidden` 编译。每个静态链接了 `aicpu_context` 的 `libXXX_constant_folding_ops.so` 拥有**独立**的 `CpuKernelRegister::Instance()` 单例与 `creatorMapV2_`；dynamic linker 不会合并这些符号。

**后果**：若 ge 侧从 handleA dlsym 拿到 V2 函数指针，却调用本 so 或另一 handleB 的同名函数，则注册表来源与执行入口不一致，读到空 map 甚至 coredump。

**解决**：opbase 在每个 ops.so 中以 `extern "C"` + default visibility 暴露三个**裸名** C ABI 符号；ge 侧的 `V2ModuleBinding` 把同一 handle 上 dlsym 出的三个函数指针打包，调用时严格按 binding 取函数指针。Instance 的归属问题被收敛在 opbase 透传函数内部，ge 侧不再需要 dlsym `Instance` 符号或显式 per-handle Instance 配对。

**进一步优化**：典型场景下若有 N 个 V2 ops.so、每 so ~300 op_type，原 `LookupKernel` 按 `g_v2_bindings` 顺序逐个调 `is_registered`/`get_cpu_kernel_v2` 在未命中时累计 N 次跨 so 调用。改为 Init 阶段一次性构建 `unordered_map<op_type, const V2ModuleBinding*>`，运行期 O(1) 命中，无锁。

**数据结构**：

```cpp
using GetAllRegisteredOpTypesV2Fn = std::vector<std::string>(*)();
using IsRegisteredV2Fn            = bool(*)(const std::string &);
using RunCpuKernelV2Fn            = uint32_t(*)(aicpu::CpuKernelContext &);

struct V2ModuleBinding {
  void *handle = nullptr;
  GetAllRegisteredOpTypesV2Fn get_all_op_types = nullptr;
  IsRegisteredV2Fn            is_registered    = nullptr;
  RunCpuKernelV2Fn            run_cpu_kernel   = nullptr;
  std::string                 so_name;
};
std::vector<V2ModuleBinding> g_v2_bindings;
std::unordered_map<std::string, const V2ModuleBinding *> g_v2_op_index;
```

---

## 5. 性能需求

不涉及。本次修改为代码迁移与接口适配。dlsym 绑定仅在初始化阶段完成一次；运行时常量折叠路径上，V2 路由复杂度从 O(N_so × log N_per_so) 降为 O(1) hash 查询，再加一次跨 so 函数指针调用，与 V1 同阶或更优。

---

## 6. 质量需求

### 6.1 可测试性

| 测试项 | UT | 说明 |
| --- | --- | --- |
| 初始化成功 | `Init_Success` | 设置 ASCEND_HOME_PATH，验证返回 0 |
| 环境变量缺失 | `Init_NoEnvFail` | 验证返回 -1 |
| SO 遍历加载 | `Init_LoadSoTraversal` | 创建匹配 `lib*constant_folding_ops.so` 的空文件，验证遍历与排除逻辑 |
| 路径尾部斜杠处理 | `Init_PathWithTrailingSlash` | 验证路径拼接正确 |
| 多 ops.so 不 crash | `Init_MultiOpsSoNoCrash` | 多个 `lib*_constant_folding_ops.so` 共存，Init 全路径不崩 |
| Compute 成功 | `Compute_Success` | 构造含多种属性的算子，验证返回 0 |
| 输入缺失 | `Compute_MissingInput` | 返回 -1 |
| 输出缺失 | `Compute_MissingOutput` | 返回 -1 |
| V2 未命中回退 V1 | `Compute_V2Miss_FallbackV1` | V2 反向索引未命中 → V1 fallback 路径 |

### 6.2 DFX

- 初始化和计算关键路径均有 INFO 日志；异常路径有 WARN/ERROR。
- 初始化失败返回 -1（转 `GRAPH_FAILED`），计算失败返回 -1。
- 日志级别：
  - `AICPUE_LOGI`：关键流程节点
  - `AICPUE_LOGW`：非致命异常（目录不存在、dlopen 失败、V2 重复注册被跳过、I/O 缺失）
  - `AICPUE_LOGE`：致命错误（环境变量缺失）
  - `AICPUE_LOGD`：属性添加详情

---

## 7. 异常场景

| 场景 | 现象 | 处理策略 |
| --- | --- | --- |
| ASCEND_HOME_PATH 未设置 | 无法取 SO 路径 | 打 ERROR，返回 -1 |
| SO 目录不存在 | opendir 返 null | 打 WARN，仅用 V1 |
| SO dlopen 失败 | handle 为空 | 打 ERROR（含 dlerror），跳过 |
| C ABI 符号未找到 | dlsym 返 null | 该 binding 未添加到 `g_v2_bindings`，自动走 V1 |
| V2 算子未命中 | `g_v2_op_index.find` 未命中 | 直接走本地 V1 `GetCpuKernel` |
| 算子未注册 | V1 V2 均未命中 | 打 WARN，Compute 返回 -1 |
| Input/Output Tensor 缺失 | map 查不到 key | 打 WARN，返回 -1 |
| OpDesc 取不到 | GetOpDescFromOperator 返 null | 打 WARN，返回 -1 |
| Protobuf 分配失败 | mutable_*/add_* 返 null | 直接返回 -1 |
| libaicpu_const_folding.so 加载失败 | LoadLib 非 SUCCESS | 回退加载 libops_host_cpu.so |
| 多 so 同 op_type V2 重复注册 | `g_v2_op_index.emplace` 返 second=false | 打 WARN，保留先加载者（first-load-wins） |
| libconstant_folding_ops.so 重复加载 | 被 `LoadConstantFoldingSo` 与 `host_cpu_engine` 双重 dlopen | `IsConstantFoldingSo` 排除，仅由 host_cpu_engine 加载 |

---

## 8. 对外接口

### 8.1 extern "C" 接口（folding.cc 提供，被 host_cpu_kernel_wrapper 调用）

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

### 8.3 ge → opbase 反查的 C ABI 符号

| 符号 | 类型 | 来源 |
| --- | --- | --- |
| `GetAllRegisteredOpTypesV2` | `std::vector<std::string>(*)()` | opbase ops.so |
| `IsRegisteredV2` | `bool(*)(const std::string &)` | opbase ops.so |
| `RunCpuKernelV2` | `uint32_t(*)(aicpu::CpuKernelContext &)` | opbase ops.so |

裸名匹配，无需关心 C++ name mangling。

---

## 9. 其他模块告知 / 适配

| 模块 | 适配内容 |
| --- | --- |
| **opbase 仓** | 先合入 PR #299，导出 C ABI 三符号 |
| **runtime 仓** | 先合入 PR #1522 |
| **黄区 ops 仓** | ge PR 合入后，可废弃其 host_cpu_kernel_wrapper |
| **部署/打包** | SO 产物名变更：`libops_host_cpu.so` → `libaicpu_const_folding.so`，部署路径 `{ASCEND_AICPU_PATH}/compiler/lib64/` 不变 |

**合入顺序**：runtime PR #1522 → opbase PR #299 → ge PR #1824

---

## 10. 软件详细设计

### 10.1 关键伪代码

```
FUNCTION TryBindV2Symbols(handle, so_name):
    binding = V2ModuleBinding{handle, so_name}
    binding.get_all_op_types = dlsym(handle, "GetAllRegisteredOpTypesV2")
    binding.is_registered    = dlsym(handle, "IsRegisteredV2")
    binding.run_cpu_kernel   = dlsym(handle, "RunCpuKernelV2")
    IF (get_all_op_types == NULL) AND (run_cpu_kernel == NULL):
        WARN; RETURN
    g_v2_bindings.push_back(binding)

FUNCTION InitCpuConstantFoldingNew(create_fn):
    path = ENV(ASCEND_HOME_PATH)
    IF empty: ERROR; RETURN -1
    LoadConstantFoldingSo(base_path)              // dlopen + TryBindV2Symbols
    RegisterHostCpuOp(Instance().GetAllRegisteredOpTypes(), create_fn)   // V1
    g_v2_op_index.clear()
    FOR binding IN g_v2_bindings:
        v2_ops = binding.get_all_op_types()       // C ABI 直接返 vector
        FOR op_type IN v2_ops:
            ret = g_v2_op_index.emplace(op_type, &binding)
            IF NOT ret.second:
                WARN("first-load-wins, skip [%s] in so[%s]", op_type, binding.so_name)
        RegisterHostCpuOp(v2_ops, create_fn)
    RETURN 0

FUNCTION LookupV2Binding(op_type):
    it = g_v2_op_index.find(op_type)
    RETURN it != end ? it->second : NULL

FUNCTION CpuConstantFoldingComputeNew(op, inputs, outputs):
    op_type     = op.GetOpType()
    hit_binding = LookupV2Binding(op_type)
    IF hit_binding == NULL AND NOT Instance().IsRegistered(op_type):
        WARN; RETURN -1
    BuildNodeDef(...)
    ctx.Init(&node_def)
    IF hit_binding != NULL:
        ret = hit_binding->run_cpu_kernel(ctx)            // V2
    ELSE:
        ret = Instance().RunCpuKernel(ctx)                // V1 fallback
    RETURN ret == 0 ? 0 : -1
```

### 10.2 V2 ABI 符号名（C ABI 裸名）

| 接口 | 符号名 | mangling |
| --- | --- | --- |
| `GetAllRegisteredOpTypesV2` | `GetAllRegisteredOpTypesV2` | 无（`extern "C"`） |
| `IsRegisteredV2` | `IsRegisteredV2` | 无（`extern "C"`） |
| `RunCpuKernelV2` | `RunCpuKernelV2` | 无（`extern "C"`） |

ge 侧 `dlsym` 用裸名查找，不再依赖 `_GLIBCXX_USE_CXX11_ABI` 决定的 mangled 字符串；C++ 类型仍通过两侧统一的 ABI=0 编译选项保证布局一致。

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
| ERROR | `mmDlopen failed, path = {path}, error = {dlerror}` | SO 加载失败 |
| INFO | `Successfully loaded: {path}` | 加载成功 |
| WARN | `V2 C ABI symbols not found in so[{name}], skip V2 binding.` | 三个 C ABI 符号都不在 |
| INFO | `Registered V1 ops: {count}` | V1 注册完成 |
| INFO | `Registered V2 ops from so[{name}]: {count}` | V2 注册完成（每 binding 一条） |
| WARN | `op type [{type}] V2 already indexed by so[{a}], so[{b}] skipped.` | 多 so 同 op_type 冲突 |

### 11.2 计算阶段

| 级别 | 日志 | 触发 |
| --- | --- | --- |
| INFO | `Enter cpu op[{type}].` | 进入计算 |
| INFO | `op type [{type}] run cpu kernel v2 in so[{name}].` | V2 命中并执行 |
| WARN | `op type [{type}] is not registered.` | V1 V2 均未注册 |
| INFO | `Finish cpu op[{type}].` | 完成 |

---

## 12. 函数描述

### 12.1 folding.cc

| 函数 | 职责 |
| --- | --- |
| `IsConstantFoldingSo` | 判断文件名匹配 `lib*constant_folding_ops.so` 且 ≠ `libconstant_folding_ops.so` |
| `TryBindV2Symbols` | 从 handle dlsym 三个 C ABI 裸名，组装 `V2ModuleBinding` |
| `LoadConstantFoldingSo` | 遍历目录加载匹配 SO 并调用 `TryBindV2Symbols` |
| `RegisterHostCpuOp` | 将算子类型列表注册到 HostCpuOp 工厂（过滤黑名单） |
| `InitCpuConstantFoldingNew` | extern "C" 初始化入口；末尾构建 `g_v2_op_index` |
| `LookupV2Binding` | 在反向索引中查找 V2 binding；未命中返 nullptr |
| `BuildInputTensors` / `BuildOutputTensors` / `BuildNodeDefAttrs` / `BuildNodeDef` | 构建 NodeDef 的拆分子函数 |
| `CpuConstantFoldingComputeNew` | extern "C" 计算入口，命中走 V2、未命中 V1 fallback |

### 12.2 host_cpu_engine.cc

| 函数 | 修改内容 |
| --- | --- |
| `LoadAicpuConstFoldingSo` | 原 `LoadOpsHostCpuNew` 重命名；`libops_host_cpu.so` → `libaicpu_const_folding.so` |
| `LoadLib` | 拆分为 `DlopenLib` 与 `InvokeLibInitialize` 两个匿名命名空间助手；`LoadLib` 仅做协调 |
| `Initialize` | 调 `LoadAicpuConstFoldingSo`，失败回退加载 `libops_host_cpu.so` |

### 12.3 host_cpu_kernel_wrapper.cpp

| 函数 | 职责 |
| --- | --- |
| `Initialize` (extern "C") | SO 加载时框架自动调用，转调 `InitCpuConstantFoldingNew` |
| `HostCpuKernelWrapperOpV2::Compute` | 常量折叠计算代理，调 `CpuConstantFoldingComputeNew` |

---

## 13. 多线程多模块时序

1. `HostCpuEngine::Initialize` 外层 `std::mutex` 保证只执行一次 SO 加载。
2. `g_v2_bindings` 与 `g_v2_op_index` 仅在初始化阶段写，计算阶段只读；初始化锁保护下无竞争。
3. opbase 侧 V2 注册表在每个 ops.so 内部由 magic static + dlopen 串行化的静态构造保证一致；运行期只读。

---

## 14. 系统函数使用

| 系统函数 | 位置 | 用途 | 注意 |
| --- | --- | --- | --- |
| `dlopen` (`mmDlopen`) | `LoadConstantFoldingSo` | 加载常量折叠 SO | `RTLD_NOW \| RTLD_GLOBAL` |
| `dlsym` | `TryBindV2Symbols` | 查找 C ABI 裸名符号 | 返 null 表示不可用，跳过该 binding |
| `opendir/readdir/closedir` | `LoadConstantFoldingSo` | 遍历目录 | opendir 失败打 WARN |
| `realpath` | `GetRealPath` | 路径规范化 | 缓冲区 PATH_MAX |
| `getenv`（`MM_SYS_GET_ENV`） | `InitCpuConstantFoldingNew` | 取环境变量 | MMPA 安全封装 |

### 14.1 兼容性说明

- **ABI**：ge 与 opbase 仍以 `_GLIBCXX_USE_CXX11_ABI=0` 编译，C ABI 函数中的 `std::string` / `std::vector` / `aicpu::CpuKernelContext` 内存布局两侧一致。
- **SO 名**：新名失败自动回退旧名，新旧部署都能工作。
- **V1/V2 并存**：每个 binding 独立，opbase 未升级时 `g_v2_bindings` 为空，完全走 V1 路径。

---

## 15. 验收

- UT：`AicpuConstFoldingTest` 9 例全部通过，覆盖 Init 成功/无环境变量/路径遍历/带尾斜杠/多 ops 不崩；Compute 成功/缺输入/缺输出/V2 未命中回落 V1。
- 增量覆盖率：`folding.cc` 行覆盖实测 79.49%（429 行），主要未覆盖支为 dlopen/路径异常分支。
- ge 全量 UT 中 `cpu_engine_utest` 总计与历史基线一致，无新增失败。

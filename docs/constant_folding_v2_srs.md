# 常量折叠V2接口适配迁移 — SRS需求文档

## 1. 背景

### 1.1 需求来源

由于 legacy 包下线，原本常量折叠流程中位于 legacy 包中的 CANN 仓（runtime 仓）和黄区 ops 仓的代码需要重新适配和迁移。本次需求将 host_cpu_kernel_wrapper 从黄区 ops 仓迁移到 ge 仓，同时适配 opbase 仓新增的 V2 接口，完成常量折叠流程的全链路重构。

### 1.2 调用流程对比

**迁移前（legacy 包流程）：**

```
ge仓 host_cpu_engine → 黄区ops仓 host_cpu_kernel_wrapper → ge仓 folding.cc → opbase仓 RunCpuKernel
```

**迁移后（新流程）：**

```
ge仓 host_cpu_engine → ge仓 host_cpu_kernel_wrapper → ge仓 folding.cc → opbase仓 RunCpuKernelV2
```

### 1.3 涉及仓库

| 仓库 | 作用 | PR |
| --- | --- | --- |
| ge | 图引擎，常量折叠核心流程 | https://gitcode.com/cann/ge/pull/1824 |
| opbase | 算子基础库，提供 V2 注册与执行接口 | https://gitcode.com/cann/opbase/pull/299 |
| runtime | 运行时，头文件同步适配 V2 声明 | https://gitcode.com/cann/runtime/pull/1522 |

---

## 2. 硬件约束

不涉及。本次修改不区分具体设备形态，适用于所有支持 AICPU 常量折叠的硬件平台。

---

## 3. 特性描述

本次特性完成 legacy 包下线后常量折叠流程的适配迁移，主要包括：

1. **host_cpu_kernel_wrapper 迁移**：将原位于黄区 ops 仓的 host_cpu_kernel_wrapper 模块迁移到 ge 仓 cpu_engine 目录下，编译为 `libaicpu_const_folding.so`。
2. **V2 接口适配**：ge 仓 folding.cc 通过 dlsym 动态绑定 opbase 仓提供的 V2 接口（`GetCpuKernelV2`、`GetAllRegisteredOpTypesV2`、`RunCpuKernelV2`），实现新旧接口的兼容调用。
3. **加载路径更新**：host_cpu_engine 中 SO 加载路径从 `libops_host_cpu.so` 变更为 `libaicpu_const_folding.so`。
4. **头文件同步**：runtime 仓和 opbase 仓的 `cpu_kernel_register.h` 同步新增 V2 接口声明。

---

## 4. 功能需求

### 4.1 介绍

常量折叠（Constant Folding）是图编译期间的优化手段，在编译阶段提前计算输入已知的算子，将计算结果直接嵌入图中，减少运行时计算量。

本次功能需求涵盖以下内容：

1. **SO 构建与加载**：ge 仓新增 `host_cpu_kernel_wrapper.cpp`，与 `folding.cc` 一起编译为 `libaicpu_const_folding.so`，由 host_cpu_engine 在初始化时加载。
2. **V2 接口动态绑定**：`folding.cc` 在加载常量折叠 SO 时，通过 dlsym 查找 V2 接口的 C++ ABI mangled 符号名，绑定到全局函数指针。每个 V2 函数指针在使用前独立判空，不使用全局标志位耦合。
3. **V1/V2 兼容执行**：初始化阶段同时注册 V1 和 V2 算子；计算阶段优先使用 V2 接口查找和执行算子，V2 不可用时自动回退到 V1 路径。
4. **注册机制**：通过 `REGISTER_HOST_CPU_OP_BUILDER` 宏将 `HostCpuKernelWrapperOpV2` 注册到 HostCpuOp 工厂，使 host_cpu_engine 能够发现并调用常量折叠能力。

### 4.2 流程图 & 修改点

#### 4.2.1 整体初始化流程

```
┌─────────────────────────────────┐
│     HostCpuEngine::Initialize   │
│         (host_cpu_engine.cc)    │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  加载 libconstant_folding_ops.so│ ← 原有V1常量折叠SO
│        (从 lib_dir)             │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  LoadAicpuConstFoldingSo()      │ ← 【修改点1】原名LoadOpsHostCpuNew
│  加载 libaicpu_const_folding.so │ ← 【修改点2】原名libops_host_cpu.so
│  路径: {ASCEND_AICPU_PATH}/     │
│    compiler/lib64/              │
│  require_init=true:             │ ← 【修改点8】要求Initialize成功
│  dlopen成功 且 Initialize成功   │
│  才返回SUCCESS，否则回退加载    │
│  libops_host_cpu.so             │
└──────────────┬──────────────────┘
               │ dlopen触发SO中的
               │ REGISTER_HOST_CPU_OP_BUILDER
               ▼
┌─────────────────────────────────┐
│  extern "C" Initialize()       │ ← host_cpu_kernel_wrapper.cpp
│  (SO加载时通过注册宏触发)       │   【新增文件】从黄区ops仓迁移
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  InitCpuConstantFoldingNew()    │ ← folding.cc
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  LoadConstantFoldingSo()        │
│  遍历 {ASCEND_HOME_PATH}/opp/  │
│  built-in/op_impl/host_cpu/    │
│  加载 lib*constant_folding_     │
│  ops.so (排除                   │
│  libconstant_folding_ops.so)   │ ← 【修改点9】该SO由host_cpu_engine单独加载
└──────────────┬──────────────────┘
               │ 每个SO加载成功后
               ▼
┌─────────────────────────────────┐
│  TryBindV2Symbols(handle)       │ ← 【修改点3】新增V2符号绑定
│  dlsym查找3个V2 mangled符号:    │
│  - GetCpuKernelV2               │
│  - GetAllRegisteredOpTypesV2    │
│  - RunCpuKernelV2               │
│  绑定到全局函数指针             │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  注册V1算子                     │
│  GetAllRegisteredOpTypes()      │
│  → RegisterHostCpuOp()          │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  如果V2指针可用，注册V2算子     │ ← 【修改点4】独立判空
│  GetAllRegisteredOpTypesV2()    │
│  → RegisterHostCpuOp()          │
└─────────────────────────────────┘
```

#### 4.2.2 常量折叠计算流程

```
┌─────────────────────────────────┐
│  CpuConstantFoldingComputeNew() │
│  获取算子类型                    │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  LookupKernel(op_type)          │ ← 【修改点5】新增函数
│  V2指针有效? ─── 是 ──→ 调用    │
│     GetCpuKernelV2 查找算子     │
│     找到? ─── 是 ──→ use_v2=true│
│              └── 否 ──→ 回退V1  │
│  V2指针为空? ──→ 直接V1查找     │
│     GetCpuKernel()              │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  BuildNodeDef()                 │ ← 【修改点6】拆分为子函数
│  ├─ BuildInputTensors()         │
│  ├─ BuildOutputTensors()        │
│  └─ BuildNodeDefAttrs()         │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  初始化 CpuKernelContext        │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  use_v2 且 RunCpuKernelV2       │ ← 【修改点7】独立判空
│  指针有效?                       │
│  ├─ 是: RunCpuKernelV2(&inst,ctx)│
│  └─ 否: RunCpuKernel(ctx)       │ ← V1回退
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  返回执行结果                    │
└─────────────────────────────────┘
```

#### 4.2.3 修改点汇总

| 编号 | 修改位置 | 修改内容 |
| --- | --- | --- |
| 1 | ge/base/host_cpu_engine | 函数 `LoadOpsHostCpuNew` 重命名为 `LoadAicpuConstFoldingSo` |
| 2 | ge/base/host_cpu_engine | SO 名从 `libops_host_cpu.so` 改为 `libaicpu_const_folding.so` |
| 3 | ge/cpu_engine/folding.cc | 新增 `TryBindV2Symbols` 函数，dlsym 绑定3个 V2 接口 |
| 4 | ge/cpu_engine/folding.cc | Init 阶段独立判空 V2 函数指针注册 V2 算子 |
| 5 | ge/cpu_engine/folding.cc | 新增 `LookupKernel` 函数，V2 优先、V1 回退 |
| 6 | ge/cpu_engine/folding.cc | Compute 函数拆分为 `BuildInputTensors`/`BuildOutputTensors`/`BuildNodeDefAttrs`/`BuildNodeDef` |
| 7 | ge/cpu_engine/folding.cc | Compute 阶段独立判空 V2 执行指针 |
| 8 | ge/cpu_engine/ | 新增 `host_cpu_kernel_wrapper.cpp/.h`，从黄区 ops 仓迁移 |
| 9 | ge/cpu_engine/ | 新增 `weak_cpu_kernel_register.h`，头文件代理 |
| 10 | ge/cpu_engine/CMakeLists.txt | 新增编译源文件、include 路径、链接库；新增 `HOST_VISIBILITY` 编译定义以确保 `Initialize` 符号可见 |
| 11 | opbase | `cpu_kernel_register.h` 新增 V2 接口声明和 `RegisterarV2` 内部类 |
| 12 | opbase | `cpu_kernel_register.cc` 新增 V2 接口实现（`creatorMapV2_` 管理） |
| 13 | runtime | `cpu_kernel_register.h` 同步 V2 接口声明 |
| 14 | ge/base/host_cpu_engine | `LoadLib` 增加 `require_init` 参数，为 true 时要求 Initialize 符号存在且执行成功才返回 SUCCESS |
| 15 | ge/cpu_engine/folding.cc | `IsConstantFoldingSo` 排除 `libconstant_folding_ops.so`（该 SO 由 host_cpu_engine 单独加载） |

---

## 5. 性能需求

不涉及。本次修改为代码迁移和接口适配，不改变常量折叠的计算逻辑和性能特征。V2 接口在 opbase 内部使用独立的 `creatorMapV2_` 管理算子注册，查找复杂度与 V1 一致（`O(log n)` 的 map 查找）。

dlsym 绑定仅在初始化阶段进行一次，不影响运行时性能。

---

## 6. 质量需求

### 6.1 可测试性

| 测试项 | 测试方法 | 说明 |
| --- | --- | --- |
| 初始化成功 | UT: `InitCpuConstantFoldingNew_Success` | 设置 ASCEND_HOME_PATH 环境变量，验证初始化返回 0 |
| 环境变量缺失 | UT: `InitCpuConstantFoldingNew_NoEnvFail` | 不设置环境变量，验证返回 -1 |
| SO 遍历加载 | UT: `InitCpuConstantFoldingNew_LoadSoTraversal` | 创建符合 `lib*constant_folding_ops.so` 模式的空文件，验证遍历逻辑 |
| 路径尾部斜杠处理 | UT: `InitCpuConstantFoldingNew_PathWithTrailingSlash` | 路径末尾带 `/`，验证拼接正确 |
| Compute 成功 | UT: `CpuConstantFoldingComputeNew_Success` | 构造包含多种属性类型的算子，验证计算返回 0 |
| 输入缺失 | UT: `CpuConstantFoldingComputeNew_MissingInput` | 不提供必需输入，验证返回 -1 |
| 输出缺失 | UT: `CpuConstantFoldingComputeNew_MissingOutput` | 不提供必需输出，验证返回 -1 |

UT 共 7 个用例，覆盖初始化和计算的正常/异常路径，全部通过。

### 6.2 DFX

- **日志覆盖**：初始化和计算的关键路径均有 INFO 级别日志，异常路径有 WARN/ERROR 级别日志。
- **错误码**：初始化失败返回 -1（转换为 `GRAPH_FAILED`），计算失败返回 -1。
- **多级日志**：
  - `AICPUE_LOGI`：关键流程节点（进入初始化、SO 加载成功、算子注册、计算开始/结束）
  - `AICPUE_LOGW`：非致命异常（目录不存在、dlopen 失败、V2 回退 V1、输入/输出缺失）
  - `AICPUE_LOGE`：致命错误（环境变量缺失）
  - `AICPUE_LOGD`：属性添加详情（各类型 Attr 添加完成）

---

## 7. 异常场景

| 场景 | 现象 | 处理策略 |
| --- | --- | --- |
| ASCEND_HOME_PATH 未设置 | 无法获取 SO 路径 | InitCpuConstantFoldingNew 打印 ERROR 日志，返回 -1 |
| 常量折叠 SO 目录不存在 | opendir 返回 nullptr | 打印 WARN 日志，继续执行（使用已注册的 V1 算子） |
| SO 文件 dlopen 失败 | dlopen 返回 nullptr | 打印 WARN 日志（含 dlerror 信息），跳过该 SO，继续遍历 |
| V2 符号未找到 | dlsym 返回 nullptr | 对应函数指针保持 nullptr，后续使用 V1 路径 |
| V2 算子查找失败 | GetCpuKernelV2 返回 nullptr | 打印 WARN 日志，自动回退到 V1 GetCpuKernel |
| 算子未注册 | V1 和 V2 均未找到 | 打印 WARN 日志，CpuConstantFoldingComputeNew 返回 -1 |
| 输入 Tensor 缺失 | inputs map 中无对应 key | 打印 WARN 日志，返回 -1 |
| 输出 Tensor 缺失 | outputs map 中无对应 key | 打印 WARN 日志，返回 -1 |
| OpDesc 获取失败 | GetOpDescFromOperator 返回 nullptr | 打印 WARN 日志，返回 -1 |
| Protobuf 分配失败 | mutable_xxx / add_xxx 返回 nullptr | 直接返回 -1 |
| libaicpu_const_folding.so 加载失败 | LoadLib 返回非 SUCCESS | 回退加载 libops_host_cpu.so（兼容旧部署） |
| Initialize 符号找不到 | dlsym 返回 nullptr，require_init=true | LoadLib 返回 INTERNAL_ERROR，触发回退加载 libops_host_cpu.so。根因：`-fvisibility=hidden` 编译选项下需在 CMakeLists.txt 中定义 `HOST_VISIBILITY` |
| Initialize 执行失败 | Initialize 返回非 SUCCESS，require_init=true | LoadLib 返回 INTERNAL_ERROR，触发回退加载 libops_host_cpu.so |
| libconstant_folding_ops.so 重复加载 | 被 LoadConstantFoldingSo 和 host_cpu_engine 各加载一次 | `IsConstantFoldingSo` 排除该文件名，仅由 host_cpu_engine 加载 |

---

## 8. 对外接口

### 8.1 ge 仓 extern "C" 接口

以下接口通过 extern "C" 导出，供 host_cpu_kernel_wrapper 调用：

```
接口1: InitCpuConstantFoldingNew
  入参: create_fn — 工厂函数指针，返回 HostCpuOp 实例
  出参: 无
  返回值: 0 成功，-1 失败
  说明: 初始化常量折叠，加载SO、绑定V2符号、注册V1/V2算子

接口2: CpuConstantFoldingComputeNew
  入参: op — 算子描述，inputs — 输入Tensor映射，outputs — 输出Tensor映射
  出参: 无
  返回值: 0 成功，-1 失败
  说明: 执行常量折叠计算，优先V2路径
```

### 8.2 host_cpu_kernel_wrapper extern "C" 接口

```
接口: Initialize
  入参: ctx — HostCpuContext（当前未使用）
  出参: 无
  返回值: GRAPH_SUCCESS 或 GRAPH_FAILED
  说明: SO加载时由框架通过 dlsym(handle, "Initialize") 查找并调用，触发常量折叠初始化
  可见性要求: 编译时需定义 HOST_VISIBILITY 宏，使 FMK_FUNC_HOST_VISIBILITY 展开为
    __attribute__((visibility("default")))，否则在 -fvisibility=hidden 下符号不可见
```

### 8.3 opbase 仓 V2 接口（新增）

| 接口 | 签名 | 说明 |
| --- | --- | --- |
| `GetCpuKernelV2` | `shared_ptr<CpuKernel> GetCpuKernelV2(const string &op_type)` | 从 V2 注册表查找算子 |
| `GetAllRegisteredOpTypesV2` | `vector<string> GetAllRegisteredOpTypesV2() const` | 获取 V2 注册的所有算子类型 |
| `RunCpuKernelV2` | `uint32_t RunCpuKernelV2(CpuKernelContext &ctx)` | 使用 V2 注册表执行算子 |
| `RegisterarV2` | 内部类，构造时注册算子到 `creatorMapV2_` | V2 算子注册器 |

---

## 9. 其他模块告知或者适配

| 模块 | 适配内容 |
| --- | --- |
| **opbase 仓** | 需先合入 PR #299，确保 `cpu_kernel_register.h` 包含 V2 接口声明，`cpu_kernel_register.cc` 包含 V2 接口实现 |
| **runtime 仓** | 需先合入 PR #1522，确保 `cpu_kernel_register.h` 头文件与 opbase 保持一致 |
| **ge 仓** | 依赖 opbase 和 runtime 的头文件合入后，再合入 PR #1824 |
| **黄区 ops 仓** | ge 仓合入后，黄区 ops 仓中 host_cpu_kernel_wrapper 相关代码可废弃删除 |
| **部署/打包** | SO 产物名变更：`libops_host_cpu.so` → `libaicpu_const_folding.so`，部署路径 `{ASCEND_AICPU_PATH}/compiler/lib64/` 不变 |

**合入顺序依赖**：runtime PR #1522 → opbase PR #299 → ge PR #1824

---

## 10. 软件详细设计

### 10.1 具体实现

#### 10.1.1 SO 加载与 V2 符号绑定流程

```
FUNCTION LoadConstantFoldingSo(base_path):
    dir_path = base_path + "opp/built-in/op_impl/host_cpu/"
    dir = opendir(dir_path)
    IF dir == NULL:
        LOG_WARN("目录不存在")
        RETURN

    FOR each entry in dir:
        IF entry不匹配 "lib*constant_folding_ops.so" 模式:
            CONTINUE
        real_path = realpath(dir_path + entry.name)
        IF real_path为空:
            CONTINUE
        handle = dlopen(real_path, RTLD_NOW | RTLD_GLOBAL)
        IF handle == NULL:
            LOG_WARN("dlopen失败: " + dlerror())
            CONTINUE
        LOG_INFO("加载成功: " + real_path)
        TryBindV2Symbols(handle)    // 尝试绑定V2符号
    closedir(dir)


FUNCTION TryBindV2Symbols(handle):
    // 每个函数指针独立绑定，互不影响
    IF g_get_cpu_kernel_v2为空:
        sym = dlsym(handle, GetCpuKernelV2的mangled名)
        IF sym不为空: g_get_cpu_kernel_v2 = sym

    IF g_get_all_registered_op_types_v2为空:
        sym = dlsym(handle, GetAllRegisteredOpTypesV2的mangled名)
        IF sym不为空: g_get_all_registered_op_types_v2 = sym

    IF g_run_cpu_kernel_v2为空:
        sym = dlsym(handle, RunCpuKernelV2的mangled名)
        IF sym不为空: g_run_cpu_kernel_v2 = sym
```

#### 10.1.2 初始化与算子注册流程

```
FUNCTION InitCpuConstantFoldingNew(create_fn):
    // 1. 获取环境变量
    path = GET_ENV("ASCEND_HOME_PATH")
    IF path为空:
        LOG_ERROR("环境变量未设置")
        RETURN -1

    // 2. 加载SO并绑定V2符号
    base_path = EnsureTrailingSlash(path)
    LoadConstantFoldingSo(base_path)

    // 3. 注册V1算子
    v1_ops = CpuKernelRegister.Instance().GetAllRegisteredOpTypes()
    LOG_INFO("V1算子数: " + v1_ops.size())
    RegisterHostCpuOp(v1_ops, create_fn)  // 过滤黑名单后注册

    // 4. 独立判空，注册V2算子
    IF g_get_all_registered_op_types_v2不为空:
        v2_ops = g_get_all_registered_op_types_v2(&instance)
        LOG_INFO("V2算子数: " + v2_ops.size())
        RegisterHostCpuOp(v2_ops, create_fn)

    RETURN 0
```

#### 10.1.3 常量折叠计算流程

```
FUNCTION CpuConstantFoldingComputeNew(op, inputs, outputs):
    op_type = op.GetOpType()
    LOG_INFO("进入算子: " + op_type)

    // 1. 查找算子（V2优先）
    (kernel, use_v2) = LookupKernel(op_type)
    IF kernel为空:
        LOG_WARN("算子未注册")
        RETURN -1

    // 2. 构建NodeDef
    node_def = new NodeDef()
    node_def.set_op(op_type)
    ret = BuildInputTensors(op_desc, inputs, node_def)    // 拆分子函数
    IF ret != 0: RETURN ret
    ret = BuildOutputTensors(op_desc, outputs, node_def)   // 拆分子函数
    IF ret != 0: RETURN ret
    ret = BuildNodeDefAttrs(op, node_def)                   // 拆分子函数
    IF ret != 0: RETURN ret

    // 3. 初始化Context
    ctx = new CpuKernelContext(HOST)
    ctx.Init(&node_def)

    // 4. 执行算子（V2优先，独立判空）
    IF use_v2 AND g_run_cpu_kernel_v2不为空:
        LOG_INFO("RunCpuKernelV2: " + op_type)
        ret = g_run_cpu_kernel_v2(&instance, ctx)
    ELSE:
        LOG_INFO("RunCpuKernel: " + op_type)
        ret = CpuKernelRegister.Instance().RunCpuKernel(ctx)

    IF ret != 0: RETURN -1
    LOG_INFO("完成算子: " + op_type)
    RETURN 0


FUNCTION LookupKernel(op_type):
    use_v2 = false
    IF g_get_cpu_kernel_v2不为空:
        kernel = g_get_cpu_kernel_v2(&instance, op_type)
        IF kernel不为空:
            use_v2 = true
            RETURN (kernel, use_v2)
        LOG_WARN("V2未找到，回退V1")
    kernel = CpuKernelRegister.Instance().GetCpuKernel(op_type)
    RETURN (kernel, use_v2)
```

### 10.2 数据结构描述

#### 10.2.1 V2 函数指针类型

| 类型名 | 原型 | 说明 |
| --- | --- | --- |
| `GetCpuKernelV2Fn` | `shared_ptr<CpuKernel>(*)(CpuKernelRegister*, const string&)` | 通过 op_type 查找 V2 算子 |
| `GetAllRegisteredOpTypesV2Fn` | `vector<string>(*)(const CpuKernelRegister*)` | 获取所有 V2 注册算子类型 |
| `RunCpuKernelV2Fn` | `uint32_t(*)(CpuKernelRegister*, CpuKernelContext&)` | 执行 V2 算子 |

上述函数指针类型对应 C++ 成员函数的调用约定，第一个参数为隐式的 `this` 指针。

#### 10.2.2 全局函数指针

| 变量名 | 类型 | 初始值 | 说明 |
| --- | --- | --- | --- |
| `g_get_cpu_kernel_v2` | `GetCpuKernelV2Fn` | `nullptr` | 绑定后指向 opbase 的 GetCpuKernelV2 |
| `g_get_all_registered_op_types_v2` | `GetAllRegisteredOpTypesV2Fn` | `nullptr` | 绑定后指向 opbase 的 GetAllRegisteredOpTypesV2 |
| `g_run_cpu_kernel_v2` | `RunCpuKernelV2Fn` | `nullptr` | 绑定后指向 opbase 的 RunCpuKernelV2 |

#### 10.2.3 V2 ABI 符号名

由于 ge 仓和 opbase 仓均使用 `_GLIBCXX_USE_CXX11_ABI=0` 编译，dlsym 使用固定的 ABI=0 下的 mangled 符号名：

| 接口 | Mangled 符号名 |
| --- | --- |
| `GetCpuKernelV2` | `_ZN5aicpu17CpuKernelRegister14GetCpuKernelV2ERKSs` |
| `GetAllRegisteredOpTypesV2` | `_ZNK5aicpu17CpuKernelRegister25GetAllRegisteredOpTypesV2Ev` |
| `RunCpuKernelV2` | `_ZN5aicpu17CpuKernelRegister14RunCpuKernelV2ERNS_16CpuKernelContextE` |

#### 10.2.4 opbase 仓 V2 注册表

opbase 的 `CpuKernelRegister` 类新增 `creatorMapV2_` 成员：

```
成员: creatorMapV2_
类型: map<string, KERNEL_CREATOR_FUN>
说明: 独立于V1的creatorMap_，存储V2注册的算子创建函数
保护: 独立互斥锁 g_mutexV2
```

---

## 11. 日志设计

### 11.1 初始化阶段日志

| 级别 | 日志内容 | 触发条件 |
| --- | --- | --- |
| INFO | "Init cpu constant folding begin." | 进入初始化 |
| ERROR | "ASCEND_HOME_PATH environment variable not found" | 环境变量未设置 |
| INFO | "ASCEND_HOME_PATH is {path}" | 获取到环境变量 |
| WARN | "Failed to open directory: {path}" | SO 目录不存在 |
| INFO | "Found constant folding so: {path}" | 发现匹配的 SO 文件 |
| WARN | "dlopen failed: {path}, reason: {dlerror}" | SO 加载失败 |
| INFO | "Successfully loaded: {path}" | SO 加载成功 |
| INFO | "Registered V1 ops: {count}" | V1 算子注册完成 |
| INFO | "Registered V2 ops: {count}" | V2 算子注册完成（仅 V2 可用时） |
| INFO | "Register op[{type}]." | 单个算子注册 |

### 11.2 计算阶段日志

| 级别 | 日志内容 | 触发条件 |
| --- | --- | --- |
| INFO | "Enter cpu op[{type}]." | 进入计算 |
| INFO | "Op set tensor[{name}], tensor info[...]" | 每个输入/输出 Tensor 转换 |
| WARN | "Op[{type}] input[{name}] not found." | 输入缺失 |
| WARN | "Op[{type}] output[{name}] not found." | 输出缺失 |
| WARN | "Op[{type}] V2 not found, fallback to V1." | V2 算子查找失败，回退 |
| WARN | "Op[{type}] is not registered." | V1 和 V2 均未注册 |
| DEBUG | "Finish add {type} attr to node def, name[{name}]." | 属性添加完成 |
| INFO | "RunCpuKernelV2 op[{type}]." | 使用 V2 路径执行 |
| INFO | "RunCpuKernel op[{type}]." | 使用 V1 路径执行 |
| INFO | "Finish cpu op[{type}]." | 计算完成 |

### 11.3 host_cpu_kernel_wrapper 日志

| 级别 | 日志内容 | 触发条件 |
| --- | --- | --- |
| INFO | "Enter host CPU kernel wrapper initialize" | 进入 wrapper 初始化 |
| WARN | "InitCpuConstantFoldingNew run failed, ret: {ret}" | 初始化失败 |
| INFO | "Host CPU kernel wrapper initialize successfully" | 初始化成功 |
| INFO | "Enter host CPU kernel wrapper compute" | 进入 wrapper 计算 |
| WARN | "CpuConstantFoldingComputeNew run failed, ret: {ret}" | 计算失败 |
| INFO | "Host CPU kernel wrapper compute successfully" | 计算成功 |

---

## 12. 函数描述

### 12.1 ge 仓 folding.cc

| 函数 | 职责 | 入参 | 返回值 |
| --- | --- | --- | --- |
| `IsConstantFoldingSo` | 判断文件名是否匹配 `lib*constant_folding_ops.so` 模式 | 文件名 | bool |
| `TryBindV2Symbols` | 从 SO handle 中 dlsym 查找并绑定 3 个 V2 函数指针 | dlopen handle | void |
| `LoadConstantFoldingSo` | 遍历目录加载所有常量折叠 SO 并绑定 V2 符号 | 基路径 | void |
| `EnsureTrailingSlash` | 确保路径以 `/` 结尾 | 路径字符串 | 处理后路径 |
| `GetRealPath` | 获取路径的 realpath | 路径字符串 | 真实路径（空字符串表示失败） |
| `RegisterHostCpuOp` | 将算子类型列表注册到 HostCpuOp 工厂（过滤黑名单） | 算子类型列表, 工厂函数 | void |
| `InitCpuConstantFoldingNew` | 常量折叠初始化入口（extern "C"） | 工厂函数指针 | 0 成功 / -1 失败 |
| `LookupKernel` | V2 优先查找算子，V1 兜底 | 算子类型, use_v2 引用 | CpuKernel 共享指针 |
| `BuildInputTensors` | 从 OpDesc 和 inputs map 构建 NodeDef 输入 | OpDesc, inputs, op_type, node_def | 0 成功 / -1 失败 |
| `BuildOutputTensors` | 从 OpDesc 和 outputs map 构建 NodeDef 输出 | OpDesc, outputs, op_type, node_def | 0 成功 / -1 失败 |
| `BuildNodeDefAttrs` | 遍历算子属性构建 NodeDef attrs | Operator, node_def | 0 成功 / -1 失败 |
| `BuildNodeDef` | 组合构建完整的 NodeDef | Operator, op_type, inputs, outputs, node_def | 0 成功 / -1 失败 |
| `CpuConstantFoldingComputeNew` | 常量折叠计算入口（extern "C"） | Operator, inputs, outputs | 0 成功 / -1 失败 |
| `ConvertGeToAicpuTensor` | GE Tensor 描述转换为 AICPU Tensor | GeTensorDesc, 名称, GeTensor, 目标Tensor | void |
| `AddAttrToNodeDef` | 根据属性类型分发到具体的属性添加函数 | Operator, 属性名, 类型, NodeDef, AttrValue | 0 成功 / -1 失败 |

### 12.2 ge 仓 host_cpu_kernel_wrapper.cpp

| 函数 | 职责 | 说明 |
| --- | --- | --- |
| `Initialize` (extern "C") | SO 加载入口，调用 InitCpuConstantFoldingNew | 框架在加载 SO 时自动调用 |
| `HostCpuKernelWrapperOpV2::Compute` | 常量折叠计算代理，调用 CpuConstantFoldingComputeNew | 框架在执行常量折叠算子时调用 |

### 12.3 ge 仓 host_cpu_engine.cc

| 函数 | 修改内容 |
| --- | --- |
| `LoadAicpuConstFoldingSo` | 原 `LoadOpsHostCpuNew` 重命名，加载路径从 `libops_host_cpu.so` 改为 `libaicpu_const_folding.so`，使用 `require_init=true` 调用 LoadLib |
| `LoadLib` | 增加 `require_init` 参数（默认 false）。当 `require_init=true` 时，要求 Initialize 符号存在且执行成功才返回 SUCCESS |
| `Initialize` | 调用 `LoadAicpuConstFoldingSo`，失败时回退加载 `libops_host_cpu.so` |

### 12.4 opbase 仓 cpu_kernel_register.cc（新增）

| 函数 | 职责 |
| --- | --- |
| `GetCpuKernelV2` | 从 `creatorMapV2_` 查找并创建算子实例 |
| `GetAllRegisteredOpTypesV2` | 遍历 `creatorMapV2_` 返回所有注册类型 |
| `RunCpuKernelV2` | 通过 V2 查找算子并执行 |
| `RunCpuKernelAsyncV2` | V2 异步执行（扩展接口） |
| `RegisterV2` | 向 `creatorMapV2_` 注册算子创建函数 |
| `RegisterarV2::RegisterarV2` | 构造函数中调用 `RegisterV2` |

---

## 13. 多线程多模块时序考虑

### 13.1 初始化时序

`HostCpuEngine::Initialize` 内部有 `std::mutex` 保护，确保多线程环境下只执行一次初始化。SO 加载（dlopen）在初始化阶段完成，后续计算阶段不再加载 SO。

### 13.2 V2 函数指针的线程安全性

三个全局 V2 函数指针（`g_get_cpu_kernel_v2`、`g_get_all_registered_op_types_v2`、`g_run_cpu_kernel_v2`）在初始化阶段写入，计算阶段只读。由于初始化先于计算执行（有锁保护），不存在读写竞争。

### 13.3 opbase 注册表的线程安全性

opbase 的 `creatorMapV2_` 由独立的 `g_mutexV2` 互斥锁保护，注册（写）和查找/执行（读）操作线程安全。V2 注册表与 V1 注册表（`creatorMap_` + `g_mutex`）相互独立，不存在锁竞争。

### 13.4 模块间时序约束

```
阶段1 (初始化):
  host_cpu_engine.Initialize()
    → dlopen(libaicpu_const_folding.so)
      → REGISTER_HOST_CPU_OP_BUILDER 注册 HostCpuKernelWrapperOpV2
      → Initialize() extern "C"
        → InitCpuConstantFoldingNew()
          → dlopen(lib*constant_folding_ops.so)  // 加载opbase的SO
          → TryBindV2Symbols()                    // 绑定V2函数指针
          → 注册V1/V2算子到HostCpuOp工厂

阶段2 (计算，可并发):
  HostCpuEngine::Run()
    → HostCpuKernelWrapperOpV2::Compute()
      → CpuConstantFoldingComputeNew()
        → LookupKernel()          // 只读V2函数指针
        → RunCpuKernelV2/V1()     // 只读V2函数指针
```

---

## 14. 系统函数使用

| 系统函数 | 使用位置 | 用途 | 注意事项 |
| --- | --- | --- | --- |
| `dlopen` | `LoadConstantFoldingSo` | 动态加载常量折叠 SO | 使用 `RTLD_NOW \| RTLD_GLOBAL`，失败时通过 dlerror 获取原因 |
| `dlsym` | `TryBindV2Symbols` | 查找 V2 成员函数的 mangled 符号 | 使用编译期确定的 ABI=0 mangled 名，返回 nullptr 表示不可用 |
| `opendir` / `readdir` / `closedir` | `LoadConstantFoldingSo` | 遍历目录查找匹配的 SO 文件 | opendir 失败打印 WARN 继续 |
| `realpath` | `GetRealPath` | 获取文件真实路径，防止路径遍历 | 缓冲区使用 PATH_MAX |
| `getenv`（通过 `MM_SYS_GET_ENV` 宏） | `InitCpuConstantFoldingNew` | 获取 ASCEND_HOME_PATH 环境变量 | 使用 MMPA 封装的安全接口 |
| `setenv` / `unsetenv` | UT 测试代码 | 设置/清除测试环境变量 | 仅在 UT 中使用 |

### 14.1 兼容性说明

#### ABI 兼容性

ge 仓和 opbase 仓均使用 `_GLIBCXX_USE_CXX11_ABI=0` 编译。V2 接口通过 dlsym 使用 C++ mangled 符号名调用，符号名在 ABI=0 下确定。若未来任一方 ABI 设置变更，需重新确认 mangled 符号名的正确性。

**解决方案**：将 mangled 符号名定义为常量字符串（`kGetCpuKernelV2Sym` 等），集中管理，便于维护和更新。

#### SO 名称兼容性

SO 产物名从 `libops_host_cpu.so` 变更为 `libaicpu_const_folding.so`。`host_cpu_engine` 加载逻辑已做兼容：先尝试加载新名称 `libaicpu_const_folding.so`（使用 `require_init=true` 要求 Initialize 成功），失败后回退加载旧名称 `libops_host_cpu.so`。

**解决方案**：`HostCpuEngine::Initialize` 中 `LoadAicpuConstFoldingSo` 以 `require_init=true` 模式调用 `LoadLib`，只有在 dlopen 成功且 Initialize 函数存在并执行成功时才认为加载成功。任一环节失败则回退加载 `libops_host_cpu.so`，确保新旧部署均可工作。

#### `libconstant_folding_ops.so` 过滤

`folding.cc` 中的 `LoadConstantFoldingSo` 函数遍历 `opp/built-in/op_impl/host_cpu/` 目录加载形如 `lib*constant_folding_ops.so` 的文件。`libconstant_folding_ops.so` 已由 `host_cpu_engine.cc` 在初始化阶段单独加载，为避免重复加载，`IsConstantFoldingSo` 函数显式排除该文件名。

#### V1/V2 接口兼容性

当 opbase 仓尚未升级（不包含 V2 接口）时，dlsym 查找 V2 符号会返回 nullptr，对应函数指针保持 nullptr。每个 V2 函数指针在使用前独立判空，自动回退到 V1 路径，确保前向兼容。

**解决方案**：不使用全局标志位耦合三个 V2 接口的可用性判断，每个函数指针独立检查，即使部分 V2 接口可用也能正常工作。

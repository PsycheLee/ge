# 常量折叠 V2 接口适配 — opbase 仓 SRS

## 1. 背景

### 1.1 需求来源

legacy 包下线后，常量折叠流程需要全链路重构。opbase 仓新增一套 V2 注册/查找/执行接口，将 V2 注册表（`creatorMapV2_`）与原 V1 注册表（`creatorMap_`）物理隔离，允许 V1/V2 并存。本文只覆盖 **opbase 仓侧的改动**，ge 仓侧改动详见 [`constant_folding_v2_ge_srs.md`](constant_folding_v2_ge_srs.md)。

### 1.2 涉及 PR（opbase 仓）

| 仓库 | PR |
| --- | --- |
| opbase | https://gitcode.com/cann/opbase/pull/299 |

---

## 2. 硬件约束

不涉及。

---

## 3. 特性描述

1. **V2 注册器/注册表**：`CpuKernelRegister` 新增 V2 注册表 `creatorMapV2_`、V2 互斥锁 `g_mutexV2`、V2 注册入口 `RegistCpuKernelV2`、V2 注册内部类 `RegisterarV2`。
2. **V2 查找/执行接口**：新增 `GetCpuKernelV2`、`GetAllRegisteredOpTypesV2`、`RunCpuKernelV2`、`RunCpuKernelAsyncV2`。
3. **V2 注册宏**：新增 `REGISTER_CPU_KERNELV2(type, clazz)`，展开为向 V2 注册表注册。
4. **ABI/可见性**：V2 接口保持与 V1 一致的 `AICPU_VISIBILITY`；保持 `_GLIBCXX_USE_CXX11_ABI=0` 编译选项，以便 ge 侧 dlsym 使用稳定 mangled 名。

---

## 4. 功能需求

### 4.1 介绍

opbase 现有 V1 注册链路不变。V2 引入独立一套 map + lock + 注册入口，互不干扰。`GetCpuKernelV2` / `RunCpuKernelV2` 仅访问 `creatorMapV2_`，**不再内建回退到 V1** 的行为；V1/V2 回退策略完全交由调用方（ge 仓 folding.cc）在外部处理，保证注册来源与执行接口严格配对。

### 4.2 修改点汇总

| 编号 | 修改位置 | 修改内容 |
| --- | --- | --- |
| 1 | `pkg_inc/op_common/aicpu_common/context/common/cpu_kernel.h` | 新增 `RegistCpuKernelV2` 声明、新增 `REGISTER_CPU_KERNELV2` 宏 |
| 2 | `pkg_inc/op_common/aicpu_common/context/common/cpu_kernel_register.h` | `CpuKernelRegister` 新增 `GetCpuKernelV2` / `GetAllRegisteredOpTypesV2` / `RunCpuKernelV2` / `RunCpuKernelAsyncV2`；新增内部类 `RegisterarV2`；新增私有 `RegisterV2` 方法、私有成员 `creatorMapV2_` |
| 3 | `aicpu_common/context/common/cpu_kernel_register.cc` | 实现 V2 接口，注册/查找/执行均走 `creatorMapV2_` + `g_mutexV2`；`GetCpuKernelV2` 仅查 V2，未命中即返回 nullptr；`RunCpuKernelV2` 调用 `GetCpuKernelV2` 而非 `GetCpuKernel` |
| 4 | 无新增 so 产物 | 仍链接进 `aicpu_context` 静态库 |

### 4.3 流程图

#### 4.3.1 V2 注册流程

```
REGISTER_CPU_KERNELV2(type, clazz)
        │
        ▼
 static bool g_{type}_Kernel_Creator = RegistCpuKernelV2(type, creator_fn);
        │
        ▼
 RegistCpuKernelV2(type, fn)
        │
        ▼
 CpuKernelRegister::RegisterarV2 RegisterarV2(type, fn)
        │
        ▼
 CpuKernelRegister::Instance().RegisterV2(type, fn)
        │  g_mutexV2 独占
        ▼
 creatorMapV2_[type] = fn
```

#### 4.3.2 V2 查找/执行流程

```
GetCpuKernelV2(op_type)
  lock g_mutexV2; 在 creatorMapV2_ 查
  命中 → 返回 kernel
  未命中 → 返回 nullptr（不再回退 V1，V1 由调用方在外部兜底）

RunCpuKernelV2(ctx)
  kernel = GetCpuKernelV2(op_type)        // 严格走 V2 来源
  kernel 为空 → 返回 KERNEL_STATUS_INNER_ERROR
  命中 → RunCpuKernelCommon(ctx, type, kernel)

RunCpuKernelAsyncV2(ctx, wait_type, wait_id, cb)
  kernel = GetCpuKernelV2(op_type)        // 严格走 V2 来源
  RunCpuKernelAsyncCommon(...)
```

### 4.4 关键设计点

#### 4.4.1 V2 与 V1 的解耦

- 独立 map：`creatorMapV2_`
- 独立锁：`g_mutexV2`
- 独立注册宏：`REGISTER_CPU_KERNELV2`
- 独立注册器：`RegistCpuKernelV2` / `CpuKernelRegister::RegisterarV2`
- 独立注册内部方法：`CpuKernelRegister::RegisterV2`

#### 4.4.2 V2 与 V1 严格分离（不做内建回退）

`GetCpuKernelV2` 只查 `creatorMapV2_`，未命中直接返回 nullptr；`RunCpuKernelV2` / `RunCpuKernelAsyncV2` 均通过 `GetCpuKernelV2` 定位，不会落到 V1。

这样做有两点好处：

1. **来源可追踪**：V2 接口返回的 kernel 一定来自 `creatorMapV2_`，从哪儿注册来就从哪儿执行，避免 V1/V2 两套 map 在同一函数里被隐式混用。
2. **多 so 场景可控**：环境上可能同时存在 `libcvconstant_folding_ops.so`、`libmathconstant_folding_ops.so` 等多个 V2 算子 so；ge 侧按 so 顺序遍历各自的 `GetCpuKernelV2`，命中即用同一 so 的 `RunCpuKernelV2` 执行，V1 兜底再走本地 `CpuKernelRegister::Instance().GetCpuKernel` + `RunCpuKernel`。若 opbase 内部再做 V1 回退，反而会破坏这一"来源严格配对"的语义。

#### 4.4.3 可见性与 ABI 契约（与 ge 仓交互的关键约束）

opbase 的 `aicpu_context` 静态库编译选项包含：

```
-fvisibility=hidden
-fvisibility-inlines-hidden
```

并将 `cpu_kernel_register.cc` 直接打入静态库。**该静态库会被若干 `libXXX_constant_folding_ops.so`（以及 ge 仓的 `libaicpu_const_folding.so`）同时静态链接**，因此每个 so 内部会拥有一份独立的：

- `CpuKernelRegister::Instance()` 单例（函数局部 `static instance`，受各自守卫变量保护）
- `creatorMapV2_` / `creatorMap_` 对象
- `g_mutex` / `g_mutexV2` 对象

且由于符号为 hidden，dynamic linker 不会合并这些同名符号。**结果**：每个 so 的 `REGISTER_CPU_KERNELV2` 只会写入本 so 自己的 `creatorMapV2_`。

为了让 ge 仓能够通过 dlsym 正确访问到**每个** ops.so 注册进来的 V2 算子，必须满足以下两个契约：

| 契约 | 要求 |
| --- | --- |
| **符号导出** | `CpuKernelRegister::Instance`、`GetCpuKernelV2`、`GetAllRegisteredOpTypesV2`、`RunCpuKernelV2` 必须带 `AICPU_VISIBILITY`（即 default visibility），以便 ge 侧 dlsym 能从 ops.so 的动态符号表找到 |
| **ABI 稳定** | 保持 `_GLIBCXX_USE_CXX11_ABI=0`，ge 侧对 mangled 名做硬编码（例如 `_ZN5aicpu17CpuKernelRegister14GetCpuKernelV2ERKSs`），ABI 变更会导致 dlsym 失败 |

ge 侧据此对每个 dlopen 的 ops.so handle 做 per-handle binding（详见 ge 仓 SRS），从而规避多单例错配问题。

---

## 5. 性能需求

不涉及。V2 查找与 V1 复杂度一致（map 查找 O(log n)）。注册均在进程启动阶段一次完成。

---

## 6. 质量需求

### 6.1 可测试性

opbase 侧应覆盖：

| 测试项 | 方法 |
| --- | --- |
| V2 注册重复 | 连续两次 `REGISTER_CPU_KERNELV2` 同一 type，第二次打 WARN，不覆盖旧项 |
| V2 查找命中 | 注册后 `GetCpuKernelV2` 返回非 nullptr |
| V2 查找未命中返回 nullptr | V2 未注册（即使 V1 已注册）：`GetCpuKernelV2` 返回 nullptr，不回退 V1 |
| V2/V1 隔离 | V2 注册 type A、V1 注册 type B，各自 `GetAllRegisteredOpTypes*` 只见本组 |
| V2 RunCpuKernelV2 | 正常执行返回 KERNEL_STATUS_OK |
| V2 AsyncV2 | 异步回调正确触发 |

### 6.2 DFX

- `KERNEL_LOG_DEBUG`：注册成功
- `KERNEL_LOG_WARN`：重复注册、未命中
- `KERNEL_LOG_INFO`：进入 RunCpuKernelV2/RunCpuKernelAsyncV2、执行耗时
- `KERNEL_LOG_ERROR`：异步 notify_info 构造失败、线程上下文设置失败

---

## 7. 异常场景

| 场景 | 现象 | 处理 |
| --- | --- | --- |
| V2 重复注册 | `creatorMapV2_.find(type)` 命中 | WARN，不覆盖，直接返回 |
| V2 查找未命中 | V2 map 无 type | 打 INFO 日志，返回 nullptr（不回退 V1，由调用方决定）|
| RunCpuKernelV2 kernel 为空 | `GetCpuKernelV2` 返 null | 返 `KERNEL_STATUS_INNER_ERROR` |
| RunCpuKernelAsyncV2 kernel 非异步实现 | dynamic_cast 返 null | ERROR，返 `KERNEL_STATUS_INNER_ERROR` |
| SetThreadLocalCtx 失败 | ctx 调用返非 AICPU_ERROR_NONE | ERROR，返 `KERNEL_STATUS_INNER_ERROR` |
| `make_shared<AsyncNotifyInfo>` 抛异常 | 构造失败 | catch 后 ERROR，返 `KERNEL_STATUS_INNER_ERROR` |

---

## 8. 对外接口

### 8.1 C++ 接口（`aicpu` 命名空间）

```cpp
// 注册入口（宏内部调用）
bool RegistCpuKernelV2(const std::string &type, const KERNEL_CREATOR_FUN &fun);

// 注册宏
#define REGISTER_CPU_KERNELV2(type, clazz) /* ... */

// CpuKernelRegister 新增成员
std::shared_ptr<CpuKernel> GetCpuKernelV2(const std::string &op_type);
std::vector<std::string>   GetAllRegisteredOpTypesV2() const;
uint32_t                   RunCpuKernelV2(CpuKernelContext &ctx);
uint32_t                   RunCpuKernelAsyncV2(CpuKernelContext &ctx,
                                               uint8_t wait_type,
                                               uint32_t wait_id,
                                               std::function<uint32_t()> cb);
```

### 8.2 ABI 符号名契约（`_GLIBCXX_USE_CXX11_ABI=0`）

| 接口 | mangled |
| --- | --- |
| `CpuKernelRegister::Instance` | `_ZN5aicpu17CpuKernelRegister8InstanceEv` |
| `GetCpuKernelV2` | `_ZN5aicpu17CpuKernelRegister14GetCpuKernelV2ERKSs` |
| `GetAllRegisteredOpTypesV2` | `_ZNK5aicpu17CpuKernelRegister25GetAllRegisteredOpTypesV2Ev` |
| `RunCpuKernelV2` | `_ZN5aicpu17CpuKernelRegister14RunCpuKernelV2ERNS_16CpuKernelContextE` |

**契约**：该 4 个符号必须以 default visibility 存在于 `libXXX_constant_folding_ops.so` 的动态符号表中，供 ge 仓 dlsym。

---

## 9. 其他模块告知 / 适配

| 模块 | 适配内容 |
| --- | --- |
| **runtime 仓** | `cpu_kernel_register.h` 同步新增 V2 接口声明（PR #1522） |
| **ge 仓** | 依赖本 PR 合入；按 per-handle binding 方式 dlsym 使用 V2（详见 ge 仓 SRS） |
| **各 host_cpu 算子仓** | 可逐步将 `REGISTER_CPU_KERNEL` 迁移为 `REGISTER_CPU_KERNELV2`；也可 V1/V2 并存 |

**合入顺序**：runtime PR #1522 → **opbase PR #299** → ge PR #1824

---

## 10. 软件详细设计

### 10.1 数据结构

`CpuKernelRegister` 新增：

| 成员 | 类型 | 说明 |
| --- | --- | --- |
| `creatorMapV2_` | `std::map<std::string, KERNEL_CREATOR_FUN>` | V2 算子注册表 |

匿名命名空间：

| 变量 | 类型 | 说明 |
| --- | --- | --- |
| `g_mutexV2` | `std::mutex` | 保护 `creatorMapV2_` |

### 10.2 关键实现伪代码

```cpp
bool RegistCpuKernelV2(const std::string &type, const KERNEL_CREATOR_FUN &fun) {
  CpuKernelRegister::RegisterarV2 reg(type, fun);   // ctor 内调 Instance().RegisterV2
  return true;
}

void CpuKernelRegister::RegisterV2(const std::string &type,
                                   const KERNEL_CREATOR_FUN &fun) {
  std::unique_lock<std::mutex> lock(g_mutexV2);
  if (creatorMapV2_.count(type)) {
    KERNEL_LOG_WARN("Register[%s] creator already exist in V2.", type.c_str());
    return;
  }
  creatorMapV2_[type] = fun;
}

std::shared_ptr<CpuKernel> CpuKernelRegister::GetCpuKernelV2(
    const std::string &op_type) {
  { std::unique_lock<std::mutex> lockV2(g_mutexV2);
    auto it = creatorMapV2_.find(op_type);
    if (it != creatorMapV2_.end()) return it->second(); }
  // fallback V1
  std::unique_lock<std::mutex> lock(g_mutex);
  auto it = creatorMap_.find(op_type);
  if (it != creatorMap_.end()) return it->second();
  return nullptr;
}

std::vector<std::string> CpuKernelRegister::GetAllRegisteredOpTypesV2() const {
  std::vector<std::string> ret;
  std::unique_lock<std::mutex> lockV2(g_mutexV2);
  for (auto &kv : creatorMapV2_) ret.push_back(kv.first);
  return ret;
}

uint32_t CpuKernelRegister::RunCpuKernelV2(CpuKernelContext &ctx) {
  auto type = ctx.GetOpType();
  auto kernel = GetCpuKernel(type);   // 当前实现复用 V1 查找
  if (!kernel) return KERNEL_STATUS_INNER_ERROR;
  return RunCpuKernelCommon(ctx, type, kernel);
}

uint32_t CpuKernelRegister::RunCpuKernelAsyncV2(CpuKernelContext &ctx,
    uint8_t wait_type, uint32_t wait_id, std::function<uint32_t()> cb) {
  auto type = ctx.GetOpType();
  auto kernel = GetCpuKernelV2(type);
  if (!kernel) return KERNEL_STATUS_INNER_ERROR;
  return RunCpuKernelAsyncCommon(ctx, wait_type, wait_id, cb, kernel);
}
```

---

## 11. 日志设计

| 级别 | 日志 | 触发 |
| --- | --- | --- |
| DEBUG | `Kernel[{type}] register successfully in V2.` | V2 注册成功 |
| WARN | `Register[{type}] creator already exist in V2.` | V2 重复注册 |
| WARN | `The kernel[{type}] is not registered` | V1/V2 均未命中（走 V1 路径的 `GetCpuKernel`/`RunCpuKernel` 日志） |
| （移除） | ~~`The kernel[...] is not registered in V2`~~ | V2 查询未命中不再由 opbase 打日志，由调用方在外层按场景打印（见 §15.3） |
| INFO | `RunCpuKernelV2[{type}] begin.` | 进入 RunCpuKernelV2 |
| INFO | `RunCpuKernel[{type}], run time is [{us}] us.` | 执行耗时 |
| INFO | `RunCpuKernel[{type}] success` | 执行成功 |

---

## 12. 函数描述

### 12.1 新增

| 函数 | 职责 |
| --- | --- |
| `RegistCpuKernelV2` | V2 注册入口（宏展开使用） |
| `CpuKernelRegister::RegisterV2` | 私有，写入 `creatorMapV2_` |
| `CpuKernelRegister::RegisterarV2` | 内部类，构造时调 `RegisterV2` |
| `CpuKernelRegister::GetCpuKernelV2` | V2 查找，仅查 `creatorMapV2_`，未命中直接返回 nullptr（不打日志、不回退 V1）|
| `CpuKernelRegister::IsRegisteredV2` | V2 轻量级存在性查询，**不创建 kernel 实例**，供 `CpuKernelCache` 判定路由 |
| `CpuKernelRegister::GetAllRegisteredOpTypesV2` | 返回 V2 所有已注册类型 |
| `CpuKernelRegister::RunCpuKernelV2` | V2 同步执行入口 |
| `CpuKernelRegister::RunCpuKernelAsyncV2` | V2 异步执行入口 |

### 12.2 不变

`Register`、`GetCpuKernel`、`GetAllRegisteredOpTypes`、`RunCpuKernel`、`RunCpuKernelAsync` 保持 V1 语义，写/查 `creatorMap_` + `g_mutex`。

---

## 13. 多线程多模块时序

- V1/V2 两套锁独立，不存在锁竞争。
- V2 注册通常发生在 ops.so 加载阶段（静态对象构造），通过 `g_mutexV2` 串行化。
- V2 查找/执行发生在常量折叠调用阶段，可并发；由 `g_mutexV2` 保护。
- `GetCpuKernelV2` / `IsRegisteredV2` 仅持 `g_mutexV2`；V1 路径仅持 `g_mutex`，两把锁相互独立，不存在跨锁路径，不会死锁。

---

## 14. 系统函数使用

| 系统函数 | 位置 | 用途 | 注意 |
| --- | --- | --- | --- |
| `std::mutex` / `std::unique_lock` | cpu_kernel_register.cc | 保护 map | V1/V2 各自独立互斥 |
| `std::map` | cpu_kernel_register.h | V1/V2 注册表容器 | 线程安全靠外部 mutex |
| `std::shared_ptr` / `MakeShared` | cpu_kernel.h | kernel 对象生命周期 | V1/V2 共用 |
| `dynamic_cast` | RunCpuKernelAsyncCommon | 判定 async kernel | 失败时 ERROR |

### 14.1 兼容性

- **前向兼容**：ops.so 可以混用 `REGISTER_CPU_KERNEL` 和 `REGISTER_CPU_KERNELV2`，分别进入 V1/V2 两个 map。
- **ge 仓未升级**：即便 ge 仓仍使用 V1 接口，本 PR 不破坏 V1 语义。
- **ge 仓升级后**：ge 仓按 ABI 符号名 dlsym，并按 per-handle 严格配对，对 opbase 透明。

---

## 15. IsRegisteredV2 与 CpuKernelCache 路由（device 侧）

### 15.1 背景

device 侧算子执行链路 `CpuKernelCache::RunKernel` / `RunCpuKernelWithBlock` 原先直接调用 `RunCpuKernelV2`，这要求被执行算子一定在 V2 注册表中，否则 `RunCpuKernelV2` 返回 `KERNEL_STATUS_INNER_ERROR`。在 V1/V2 并存部署下，这种硬绑定会让只注册 V1 的算子执行失败。

### 15.2 需求

device 侧 Cache 层应遵循**"V2 优先，V1 兜底"**的统一路由策略：

1. 先判断算子是否已在 V2 注册；
2. 命中则走 V2 同步/异步执行路径；
3. 未命中则走 V1 同步/异步执行路径；
4. 路由判断必须轻量，**不得**为此创建临时 kernel 实例。

### 15.3 新增接口 `IsRegisteredV2`

```cpp
// cpu_kernel_register.h
/**
 * 轻量查询 V2 注册表中是否存在 op_type。
 * 仅做 map 存在性判断，不调用 creator 创建 kernel 实例。
 * 供调用方在 V2/V1 之间选择执行路径（避免双重 GetCpuKernelV2 的 shared_ptr 创建开销）。
 */
bool IsRegisteredV2(const std::string &op_type) const;
```

```cpp
// cpu_kernel_register.cc
bool CpuKernelRegister::IsRegisteredV2(const std::string &op_type) const {
  std::unique_lock<std::mutex> lock(g_mutexV2);
  return creatorMapV2_.find(op_type) != creatorMapV2_.cend();
}
```

**契约**：O(log N) map 查找 + 一次互斥锁，比 `GetCpuKernelV2` 省去一次 `shared_ptr<CpuKernel>` 构造。

### 15.4 CpuKernelCache 改动

`cpu_kernel_cache.cc` 中 `RunKernel` / `RunCpuKernelWithBlock` 的同步 + 异步分支统一改为：

```cpp
const std::string &op_type = ctx->GetOpType();
const bool hit_v2 = CpuKernelRegister::Instance().IsRegisteredV2(op_type);
if (async) {
  ret = hit_v2
      ? CpuKernelRegister::Instance().RunCpuKernelAsyncV2(*ctx, wait_type, wait_id, cb)
      : CpuKernelRegister::Instance().RunCpuKernelAsync (*ctx, wait_type, wait_id, cb);
} else {
  ret = hit_v2
      ? CpuKernelRegister::Instance().RunCpuKernelV2(*ctx)
      : CpuKernelRegister::Instance().RunCpuKernel (*ctx);
}
```

保持原有 `KERNEL_STATUS_SILENT_FAULT` 等特殊返回码的处理不变。

### 15.5 日志外层化（需求 2）

`GetCpuKernelV2` 内部的 `KERNEL_LOG_INFO("The kernel[%s] is not registered in V2", ...)` 已移除。原因：

1. 多 so 部署下 ge 侧 `LookupKernel` 会多次调用，造成日志刷屏；
2. 调用方（ge `CpuConstantFoldingComputeNew`、device `CpuKernelCache::RunKernel`）持有更高维度语义（所在 so、是否兜底 V1），由其在外层统一打印更准确。

---

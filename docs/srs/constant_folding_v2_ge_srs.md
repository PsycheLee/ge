# 常量折叠 V2 接口适配 — ge 仓 SRS

## 1. 背景

legacy 包下线后，原 CANN 仓和黄区 ops 仓中常量折叠链路上的代码下沉到 ge 仓，并适配 opbase 仓新增的 V2 注册接口。本文仅覆盖 ge 仓侧的最终形态，opbase 与 runtime 仓改动见同名 SRS。

调用链：

```
HostCpuEngine::Initialize
    └─ 加载 libconstant_folding_ops.so
    └─ 加载 libaicpu_const_folding.so（其 Initialize 触发 V2 注册）
    └─ 加载 libops_host_cpu.so（V1 host cpu 算子注册）
                                                                    │
HostCpuKernelWrapperOpV2::Compute (libaicpu_const_folding.so 内)    │
    └─ CpuConstantFoldingComputeNew (folding.cc)                    │
            └─ dlsym 拿到的 V2 C ABI 函数指针                         │
                  └─ opbase 仓 RunCpuKernelV2                       ◀─┘
```

依赖：opbase PR #299、runtime PR #1522 先合入。ge 侧 PR #1824。

## 2. 硬件约束

不区分具体设备形态，所有支持 AICPU 常量折叠的硬件均生效。

## 3. 特性描述

ge 仓最终形态：

1. `compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/` 下新增 `host_cpu_kernel_wrapper.cpp/.h` 与 `weak_cpu_kernel_register.h`，与 `folding.cc` 一同编译为 `libaicpu_const_folding.so`。
2. `HostCpuEngine::Initialize` 始终 dlopen `libaicpu_const_folding.so` 与 `libops_host_cpu.so` 两个 SO，但 `Initialize` 仅执行其中一个：优先 aicpu，aicpu 失败时 ops_host_cpu 兜底。
3. `LoadLib` 拆分为 `DlopenLib` + `InvokeLibInitialize`，新增 `invoke_init` 参数，按调用方意图决定是否 dlsym + Initialize。
4. `folding.cc` 通过 dlopen + dlsym 绑定 opbase 暴露的 C ABI 裸名符号 `GetAllRegisteredOpTypesV2` / `IsRegisteredV2` / `RunCpuKernelV2`，每个 ops.so 一个 `V2ModuleBinding`，初始化期建立 `op_type → binding*` 反向索引，运行期 O(1) 命中。
5. `IsConstantFoldingSo` 排除 `libconstant_folding_ops.so`，该 SO 由 `host_cpu_engine` 单独加载。

## 4. 功能需求

### 4.1 op_type → wrapper 路由背景

ge 主流程通过 `OpKernelRegistry::CreateHostCpuOp(op_type)` 按算子类型查 `create_fns_`，工厂返回的是 `HostCpuOp *`，调用方再调其 `Compute`。决定运行 V1 (`HostCpuKernelWrapperOp::Compute`) 还是 V2 (`HostCpuKernelWrapperOpV2::Compute`)，本质上取决于「`create_fns_[op_type]` 最后被谁写入」。

具体算子（Add/Cast/...）的 `HostCpuOpRegistrar` 注册不是 file-scope 静态注册，而是在 `InitCpuConstantFoldingNew` 内通过 `RegisterHostCpuOp(ops, create_fn)` 动态构造。`create_fn` 来自 `Initialize` 传入的 lambda：

- `libaicpu_const_folding.so` 的 `Initialize` 传 `[]{ return new HostCpuKernelWrapperOpV2(); }`
- `libops_host_cpu.so` 的 `Initialize` 传 `[]{ return new HostCpuKernelWrapperOp(); }`

`OpKernelRegistry::RegisterHostCpuOp` 内部 `create_fns_[op_type] = create_fn` 是后写覆盖语义。文件作用域里 `REGISTER_HOST_CPU_OP_BUILDER("HostCpuKernelWrapperOp/V2", ...)` 只把这两个固定名字写入注册表，但这两个 key 从不被 `op_type` 查询，对 V1/V2 路由无影响。

结论：路由的胜负完全由两份 SO 中**哪一份的 `Initialize` 跑过**决定（外加 file-scope 静态注册的先后顺序）。dlopen 本身只触发 file-scope 静态注册，不触发 `InitCpuConstantFoldingNew` 内部的动态注册。

### 4.2 SO 加载策略（host_cpu_engine.cc）

`HostCpuEngine::Initialize` 最终行为：

```
读 lib_dir = ASCEND_AICPU_PATH/compiler/lib64

  尝试 LoadLib(lib_dir/libconstant_folding_ops.so)
        invoke_init=false（该 SO 不提供 Initialize 符号, 仅 dlopen）

  ops_host_cpu_handle = DlopenLib(lib_dir/libops_host_cpu.so)  (不调用 Initialize)
        让其文件作用域 REGISTER_HOST_CPU_OP_BUILDER 写入的常量折叠算子先入册
        Initialize 推迟, 给后写 AICPU 留出覆盖机会

  aicpu_init_ok = (LoadLib("libaicpu_const_folding.so", invoke_init=true) == SUCCESS)
        其 Initialize 内部调 InitCpuConstantFoldingNew, 把支持的 op_type
        全部映射到 V2 wrapper 工厂; last-write-wins 覆盖前一步入册的同名条目

  if (!aicpu_init_ok && ops_host_cpu_handle != nullptr):
      InvokeLibInitialize(ops_host_cpu_handle, libops_host_cpu.so)
        AICPU 不可用兜底; 注册 V1 wrapper 保证常量折叠链路可用
```

关键设计：

- 加载顺序: libops_host_cpu.so 先 dlopen (file-scope 静态注册先生效), libaicpu_const_folding.so 后 Initialize (动态注册后写覆盖)。同名 op_type 最终路由到 AICPU 的 V2 wrapper, 满足"AICPU 后写覆盖"约束。
- libops_host_cpu.so 的 Initialize 仅在 AICPU 失败时调用, 避免成功路径上 `InitCpuConstantFoldingNew` 被调两遍、`g_v2_bindings` 同 handle 重复入队的浪费。
- libops_host_cpu.so 包含的其他非常量折叠 host cpu 算子, 通过文件作用域静态注册即已可用, 不依赖该 SO 的 Initialize。

### 4.3 LoadLib / InvokeLibInitialize 重构

`LoadLib(lib_path, invoke_init=false)`：

1. `DlopenLib(lib_path)` 失败返 INTERNAL_ERROR。
2. `invoke_init == false`：仅 dlopen，跳过 dlsym 与 Initialize。
3. `invoke_init == true`：调 `InvokeLibInitialize(handle, lib_path)`，失败返 INTERNAL_ERROR。
4. 维护 `lib_handles_`，必要时记录 `constant_folding_handle_`。

`InvokeLibInitialize(handle, lib_path)`：

1. `dlsym("Initialize")` 找不到 → WARN，返 INTERNAL_ERROR。
2. 执行 Initialize，失败 → WARN，返 INTERNAL_ERROR。
3. 成功返 SUCCESS。

设计原则：调用方先决定是否需要 Initialize；一旦决定调用，缺失或失败都按错误处理。不再保留「调了但不在乎结果」的灰色语义。

对于"先 dlopen 推迟 Initialize"的 libops_host_cpu.so 场景, `HostCpuEngine::Initialize` 直接调用底层 `DlopenLib` 获取 handle, 必要时再以该 handle 调用 `InvokeLibInitialize`, 避免向 `LoadLib` 引入"返回 handle"之类的额外接口。

历史 `libconstant_folding_ops.so` 本就不提供 Initialize 符号，新接口直接传 `invoke_init=false`，仅完成 dlopen 让其 file-scope 静态注册生效。

### 4.4 V2 适配（folding.cc）

per-handle 绑定 + 反向索引：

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

初始化伪代码：

```
InitCpuConstantFoldingNew(create_fn):
    取 ASCEND_HOME_PATH，缺则 ERROR 返 -1
    LoadConstantFoldingSo(base_path)            遍历目录 dlopen + TryBindV2Symbols
    RegisterHostCpuOp(GetAllRegisteredOpTypes(), create_fn)   V1 注册
    g_v2_op_index.clear()
    for binding in g_v2_bindings:
        ops = binding.get_all_op_types()
        for op_type in ops:
            if g_v2_op_index.emplace(op_type, &binding).second == false:
                WARN 重复注册按先到先得
        RegisterHostCpuOp(ops, create_fn)
    return 0
```

计算伪代码：

```
CpuConstantFoldingComputeNew(op, in, out):
    op_type = op.GetOpType()
    hit = LookupV2Binding(op_type)
    if hit == nullptr and not Instance().IsRegistered(op_type):
        WARN 未注册返 -1
    BuildNodeDef(...)
    if hit:
        ret = hit->run_cpu_kernel(ctx)
    else:
        ret = Instance().RunCpuKernel(ctx)
    return ret == 0 ? 0 : -1
```

per-handle 绑定动机：opbase 的 `cpu_kernel_register.cc` 编入 `aicpu_context` 静态库并以 `-fvisibility=hidden` 编译，每个静态链接它的 ops.so 拥有独立的 `Instance()` 与 `creatorMapV2_`，dynamic linker 不合并。从 handleA dlsym 的指针必须配 handleA 的 Instance 调用，跨 binding 调用会读到空 map 甚至 coredump。`V2ModuleBinding` 把同一 handle 的三个函数指针打包，调用时按 binding 取符号即可。

反向索引动机：典型场景 N 个 V2 ops.so 各 ~300 op_type，原顺序遍历 + `is_registered` 在未命中时累计 N 次跨 so 调用。Init 一次性建表后，运行期 O(1) hash 命中、零跨 so 探测。

## 5. 性能需求

不引入新性能瓶颈。dlsym 仅初始化一次。运行期 V2 路由复杂度从 O(N_so × log N_per_so) 降为 O(1) hash。

## 6. 质量需求

UT 用例（`AicpuConstFoldingTest`）：

- Init_Success：环境变量与目录正常，返 0
- Init_NoEnvFail：环境变量缺失返 -1
- Init_LoadSoTraversal：目录下空 SO 文件遍历不崩
- Init_PathWithTrailingSlash：路径尾斜杠处理
- Init_MultiOpsSoNoCrash：多 ops.so 共存
- Compute_Success：含多种属性的算子
- Compute_MissingInput / Compute_MissingOutput
- Compute_V2Miss_FallbackV1：V2 未命中走 V1

UT 用例（`UTEST_host_cpu_engine`）：

- LoadLib：路径非 SO 时返非 SUCCESS
- LoadLib_SkipInvokeInit：`invoke_init=false` 分支，dlopen 失败仍返非 SUCCESS，且不进入 dlsym

DFX：

- INFO 标记关键流程节点
- WARN 标记非致命异常（目录不存在、dlopen 失败、V2 重复注册被跳过、I/O 缺失）
- ERROR 标记致命错误（环境变量缺失）
- DEBUG 标记属性细节

## 7. 异常场景

- ASCEND_HOME_PATH 未设置：ERROR 返 -1
- SO 目录不存在：opendir 返 null，WARN，仅用 V1
- SO dlopen 失败：handle 空，ERROR（含 dlerror），跳过
- C ABI 符号未找到：dlsym 返 null，binding 不入 `g_v2_bindings`
- V2 算子未命中：`g_v2_op_index.find` 失败，走 V1 fallback
- V1 V2 均未命中：WARN，Compute 返 -1
- libaicpu_const_folding.so Initialize 失败：libops_host_cpu.so 接管 Initialize，常量折叠算子由其注册
- libaicpu_const_folding.so Initialize 成功：libops_host_cpu.so 仅 dlopen 不再 Initialize
- 多 so 同 op_type V2 重复：先到先得，WARN 后续命中
- libconstant_folding_ops.so 重复加载：`IsConstantFoldingSo` 排除，仅由 host_cpu_engine 加载

## 8. 对外接口

extern "C"（folding.cc 提供，被 host_cpu_kernel_wrapper.cpp 调）：

```
int InitCpuConstantFoldingNew(create_fn)
int CpuConstantFoldingComputeNew(op, inputs, outputs)
```

extern "C" Initialize（host_cpu_kernel_wrapper.cpp 提供，被 host_cpu_engine 通过 dlsym 调）：

```
Status Initialize(const HostCpuContext &ctx)
编译时定义 HOST_VISIBILITY，使 FMK_FUNC_HOST_VISIBILITY 展开为
__attribute__((visibility("default")))，确保符号外露
```

ge 反查 opbase 的三个 C ABI 裸名符号：

- `GetAllRegisteredOpTypesV2`：`std::vector<std::string>(*)()`
- `IsRegisteredV2`：`bool(*)(const std::string &)`
- `RunCpuKernelV2`：`uint32_t(*)(aicpu::CpuKernelContext &)`

裸名匹配，无 C++ name mangling。

## 9. 上下游适配

- opbase：先合入 PR #299 导出 C ABI 三符号
- runtime：先合入 PR #1522
- 黄区 ops：ge PR 合入后可废弃其 host_cpu_kernel_wrapper
- 部署/打包：新增产物 `libaicpu_const_folding.so`，路径不变 `${ASCEND_AICPU_PATH}/compiler/lib64/`

合入顺序：runtime PR #1522 → opbase PR #299 → ge PR #1824

## 10. 关键函数清单

folding.cc：

- `IsConstantFoldingSo`：匹配 `lib*constant_folding_ops.so` 且排除 `libconstant_folding_ops.so`
- `TryBindV2Symbols`：dlsym 三个 C ABI 裸名，组装 `V2ModuleBinding`
- `LoadConstantFoldingSo`：遍历目录 dlopen 并调 `TryBindV2Symbols`
- `RegisterHostCpuOp`：算子类型批量注册到 HostCpuOp 工厂（黑名单过滤）
- `InitCpuConstantFoldingNew`：extern "C" 初始化入口；末尾构建 `g_v2_op_index`
- `LookupV2Binding`：反向索引查询 V2 binding
- `BuildInputTensors` / `BuildOutputTensors` / `BuildNodeDefAttrs` / `BuildNodeDef`：NodeDef 构建子函数
- `CpuConstantFoldingComputeNew`：extern "C" 计算入口

host_cpu_engine.cc：

- `DlopenLib`：mmDlopen 封装，集中处理 dlerror 日志
- `InvokeLibInitialize`：dlsym Initialize 并执行；缺失或失败统一返 INTERNAL_ERROR
- `LoadLib(path, invoke_init)`：协调上述两步，按 `invoke_init` 决定是否调用 dlsym
- `Initialize`：依次加载 `libconstant_folding_ops.so` → `libaicpu_const_folding.so` → `libops_host_cpu.so`，按前者 Initialize 结果决定后者是否调 Initialize

host_cpu_kernel_wrapper.cpp：

- `Initialize`（extern "C"）：转调 `InitCpuConstantFoldingNew`
- `HostCpuKernelWrapperOpV2::Compute`：转调 `CpuConstantFoldingComputeNew`

## 11. 日志要点

初始化阶段：

- INFO `Init cpu constant folding begin.`
- ERROR `ASCEND_HOME_PATH environment variable not found`
- INFO `ASCEND_HOME_PATH is {path}`
- WARN `Failed to open directory: {path}`
- INFO `Found constant folding so: {path}`
- INFO `To invoke dlopen on lib: {path}` + ERROR `mmDlopen failed, ...` 失败时
- INFO `Invoke function Initialize in lib: {path}`
- WARN `Initialize symbol not found in lib: {path}, reason = ...`（调用方决定不需要时不会进入此路径）
- INFO `Lib: {path} has been opened`
- WARN `V2 C ABI symbols not found in so[{name}], skip V2 binding.`
- WARN `op type [{type}] V2 already indexed by so[{a}], so[{b}] skipped.`

计算阶段：

- INFO `Enter cpu op[{type}].`
- INFO `op type [{type}] run cpu kernel v2 in so[{name}].`
- WARN `op type [{type}] is not registered.`
- INFO `Finish cpu op[{type}].`

## 12. 多线程

- `HostCpuEngine::Initialize` 持有 `mu_`，SO 加载与 Initialize 调用单线程化
- `g_v2_bindings` 与 `g_v2_op_index` 仅初始化期写、运行期只读，受 Initialize 锁保护
- opbase 单 ops.so 内部 V2 注册表由 magic static 与 dlopen 序列化保证

## 13. 系统函数

- `mmDlopen`：`RTLD_NOW | RTLD_GLOBAL`
- `mmDlsym`：查找 C ABI 裸名；按需调用，失败可降级
- `opendir / readdir / closedir`：遍历 SO 目录
- `realpath`：路径规范化，PATH_MAX 缓冲区
- MMPA `MM_SYS_GET_ENV`：取环境变量

ABI 兼容性：ge 与 opbase 仍以 `_GLIBCXX_USE_CXX11_ABI=0` 编译，`std::string` / `std::vector` / `aicpu::CpuKernelContext` 内存布局两侧一致；C ABI 裸名 dlsym 不依赖 C++ mangling。

## 14. 验收

- `cpu_engine_utest --gtest_filter='AicpuConstFoldingTest.*'` 9/9 通过
- `folding.cc` 行覆盖率 79.49%（429 行），主要未覆盖支为 dlopen/路径异常
- `ut_libge_multiparts_utest` 中 `UTEST_host_cpu_engine.LoadLib*` 通过，覆盖 `invoke_init=false` 跳过 dlsym 分支
- 无新增编译告警，全量构建保持 ENGINE_DT 通过

# 常量折叠 V2 路径接入（ge）SRS

## 1 背景

ge host 引擎当前直接链接 `libaicpu_const_folding.so` 并通过 `aicpu::CpuKernelRegister` 访问 ops .so 中的算子注册表，与 ops 模块强耦合于同一份 C++ ABI。V2 路径要求 ge 不再直接 C++ 互访 ops .so，改为运行期 dlopen + dlsym 调用稳定 C ABI。

## 2 适用范围

- ge 侧 host CPU 引擎初始化与常量折叠 Compute。
- 不影响其他引擎、不影响 V1 已有兼容路径。

## 3 功能需求

### 3.1 模块加载

- 进程初始化时由 host CPU 引擎按以下顺序加载：
  - `libconstant_folding_ops.so`
  - `libops_host_cpu.so`
  - `libaicpu_const_folding.so`
- 路径取自环境变量 `ASCEND_HOME_PATH`，`dlopen` 失败仅记录 WARN，不阻塞引擎初始化。
- 每个 ops .so 加载后立即尝试反查 V2 C ABI 符号，构建本 so 的 V2 binding。

### 3.2 V2 binding 与索引

- 对每个 ops .so，缓存 `dlsym` 得到的三个函数指针（`GetAllRegisteredOpTypesV2`/`IsRegisteredV2`/`RunCpuKernelV2`）以及 so 名。
- 启动期遍历各 binding 的 `GetAllRegisteredOpTypesV2`，构建全局 `op_type → binding*` 反向索引。
- 同 op_type 在多 so 中重复注册时保留先加载者，并记录 WARN，避免静默覆盖。

### 3.3 Compute 路由

- 收到 `Compute(op_type, ...)` 后先查 V2 反向索引：
  - 命中：通过该 binding 的 `RunCpuKernelV2(ctx)` 执行。
  - 未命中：回落到 V1 路径（`aicpu::CpuKernelRegister::Instance().GetCpuKernel/RunCpuKernel`），保持已有行为。

### 3.4 算子可执行性查询

- `Initialize` 阶段仍需把 host CPU 算子集合上报给上层调度。
- V1 集合通过 C++ `GetAllRegisteredOpTypes` 获取；V2 集合通过 binding 的 `GetAllRegisteredOpTypesV2` 获取；两者合并去重后注册到 host CPU op store。

## 4 非功能需求

- 运行期常量折叠路径不引入新锁，索引在 Initialize 后只读。
- dlsym 失败、so 缺失等异常路径必须有 WARN 日志，方便维测。
- 热路径（Compute）不重复打印枚举/初始化类日志；命中信息按 INFO 输出 op_type 与 so 名，便于追踪。

## 5 约束

- 不允许在 ge 侧持有任何 ops 内部 C++ 符号（包括 `aicpu::CpuKernelRegister`、`Register` 等），仅通过 C ABI 调用。
- C ABI 三个符号的签名必须与 opbase 端一致：返回 `std::vector<std::string>`、`bool`、`uint32_t`，参数 `const std::string&` 与 `aicpu::CpuKernelContext&`。

## 6 接口清单

ge 侧通过 `dlsym` 反查的符号（由 opbase 导出）：

- `GetAllRegisteredOpTypesV2`
- `IsRegisteredV2`
- `RunCpuKernelV2`

ge 侧对外不新增 API。

## 7 验收

- UT：`AicpuConstFoldingTest` 9 例全部通过，覆盖 Init 成功/无环境变量/路径遍历/带尾斜杠/多 ops 不崩；Compute 成功/缺输入/缺输出/V2 未命中回落 V1。
- 增量覆盖：`folding.cc` 行覆盖 ≥ 80% 目标，当前实测约 79.5%。
- ge 全量 UT 中 `cpu_engine_utest` 总计 65 通过 / 30 失败均为既有非相关用例，无新增失败。

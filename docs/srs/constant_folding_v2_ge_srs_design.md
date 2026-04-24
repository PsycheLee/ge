# 常量折叠 V2 路径接入（ge）设计说明

## 1 总体方案

ge 不再直接链接 `libaicpu_const_folding.so` 内部的 C++ 注册表，而是：

- 由 host CPU 引擎在初始化阶段 dlopen 三个 so：`libconstant_folding_ops.so`、`libops_host_cpu.so`、`libaicpu_const_folding.so`。
- 在 dlopen 之后，通过 `dlsym` 反查 opbase 暴露的三个 C ABI 符号建立 V2 binding。
- 在 Compute 路径上以 op_type → binding 的反向索引做路由，命中走 V2，未命中回落 V1。

## 2 模块划分

- `base/host_cpu_engine/host_cpu_engine.cc`：负责三个 so 的加载与 `Initialize` 调用，剥离原有内嵌的注册表互访。
- `compiler/engines/cpu_engine/cpu_engine/aicpu_const_folding/folding.cc`：负责 V2 binding 缓存、反向索引构建、Compute 路由。
- 头文件保持不变，仅实现层重构。

## 3 数据结构

```cpp
using GetAllRegisteredOpTypesV2Fn = std::vector<std::string>(*)();
using IsRegisteredV2Fn            = bool(*)(const std::string &);
using RunCpuKernelV2Fn            = uint32_t(*)(aicpu::CpuKernelContext &);

struct V2ModuleBinding {
  void *handle = nullptr;
  GetAllRegisteredOpTypesV2Fn get_all_op_types = nullptr;
  IsRegisteredV2Fn            is_registered    = nullptr;
  RunCpuKernelV2Fn            run_cpu_kernel   = nullptr;
  std::string so_name;
};

std::vector<V2ModuleBinding> g_v2_bindings;
std::unordered_map<std::string, const V2ModuleBinding *> g_v2_op_index;
```

`g_v2_bindings` 与 `g_v2_op_index` 在 Initialize 完成后只读，运行期无锁访问。

## 4 加载与 binding

`host_cpu_engine.cc` 中拆分两个匿名命名空间内的小工具：

- `DlopenLib(path)`：包装 `dlopen` 并把失败原因（`dlerror`）以 WARN 输出。
- `InvokeLibInitialize(handle, lib_name)`：可选反查 `Initialize` 符号并调用，未导出则按设计跳过。
- 顶层 `LoadLib` 仅协调上述两个步骤。

`folding.cc` 中：

- `TryBindV2Symbols(handle, so_name)`：dlsym 三个 C ABI 符号；任一关键符号缺失（`get_all_op_types == nullptr` 且 `run_cpu_kernel == nullptr`）则记 WARN 并跳过，不阻断流程。
- `LoadOpsSo(path, so_name)`：dlopen 后调用 `TryBindV2Symbols` 写入 `g_v2_bindings`。

## 5 Initialize 流程

1. 读取 `ASCEND_HOME_PATH`，规范化为带末尾 `/` 的目录。
2. 顺序 dlopen 三个 so，记录 binding。
3. 通过 V1 注册表导出全部 V1 op_type。
4. 遍历 `g_v2_bindings`，对每个 binding 调用 `get_all_op_types()` 拿到 `std::vector<std::string>`，逐项 emplace 到 `g_v2_op_index`，命中冲突写 WARN。
5. 把 V1 与 V2 的 op_type 集合合并注册到 host CPU op store。

热路径不再使用回调式枚举（先前的 `CollectCtx` + `emit` 已删除），直接迭代 vector，简化逻辑且与 opbase 侧 C++ 签名严格一致。

## 6 Compute 路径

```cpp
auto it = g_v2_op_index.find(op_type.GetString());
const V2ModuleBinding *hit = (it != g_v2_op_index.end()) ? it->second : nullptr;
if (hit != nullptr) {
  ret = static_cast<int32_t>(hit->run_cpu_kernel(ctx));   // V2
} else {
  ret = static_cast<int32_t>(
      aicpu::CpuKernelRegister::Instance().RunCpuKernel(ctx)); // V1 fallback
}
```

注意 V2 调用按引用传递 `aicpu::CpuKernelContext`，与 opbase 端签名匹配，跨 so 的 C++ 类型布局由两侧使用一致的 GLIBCXX 保证。

## 7 维测与日志

- WARN：`dlopen` 失败、关键 dlsym 缺失、V2 同 op_type 重复注册。
- INFO：`ASCEND_HOME_PATH` 取值、各 so 加载到的 V1/V2 算子数量、Compute 命中走的 so 名。
- 不在 Compute 热路径打印冗余 DEBUG 日志。

## 8 测试设计

UT 文件：`tests/engines/cpueng/ut/cpu_engine/folding_ut.cpp`

- `Init_Success`：环境正常时，三个 so 加载与 V2 索引构建成功。
- `Init_NoEnvFail`：`ASCEND_HOME_PATH` 未设置时返回失败。
- `Init_LoadSoTraversal`：覆盖三个候选 so 中部分缺失场景。
- `Init_PathWithTrailingSlash`：路径带尾 `/` 与不带均正常。
- `Init_MultiOpsSoNoCrash`：多 so 注册同 op_type 不崩溃且 WARN。
- `Compute_Success`：V2 命中并执行成功。
- `Compute_MissingInput` / `Compute_MissingOutput`：异常构造下返回错误码。
- `Compute_V2Miss_FallbackV1`：V2 索引未命中时回落 V1 注册表。

stub：`tests/engines/cpueng/stub/aicpu/aicpu_stub.cpp` 提供 `aicpu::CpuKernelRegister` 的 V1/V2 双注册表实现，使 ge UT 能在不依赖真实 ops .so 的情况下覆盖路由分支。

## 9 验收指标

- UT：9/9 通过。
- 行覆盖（folding.cc）：实测 79.49%（目标 ≥ 80%，差距由错误处理分支构成，可通过补充注入测试逐步达成）。
- 与历史基线相比，`cpu_engine_utest` 失败用例集合不变（30 例既有失败，与本次改动无关）。

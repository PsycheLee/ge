# ATT Tiling stable/非stable 拆分设计（第一阶段：solver stable 化）

## 1. 背景与目标

基于 `round_055_stable_header_minimal_includes_snapshot` 的验证结果，当前 TilingFunc 代码已经可以清晰分为：

- **stable 部分**：与具体融合算子字段、shape 个数、group/result 实例无关，可被多个融合算子共享
- **非stable 部分**：与当前融合算子实例强绑定，必须继续按算子生成

本设计只针对：

**ATT 生成出来的 TilingFunc 源码的 stable/非stable 拆分**

不包含 ATT 框架自身源码的“stable 化”改造，例如：
- `generator/generator_config.h`
- `util/thread_local_context.*`
- `base/base_types.h`

这些文件最多只是 stable code generator 的实现依赖，**不是本次 stable 输出物的一部分**。

第一阶段目标限定为：

> 只将 solver 相关 stable 内容抽出，生成公共静态库 `.a`，其余非stable 代码保持现有输出协议不变。

---

## 2. 当前样板结论（来自 round_055）

`round_055_stable_header_minimal_includes_snapshot` 已验证：

### 2.1 stable 样板
可稳定下沉的 solver 相关文件为：

```cpp
stable/
  tiling_solver_types.h
  tiling_solver_class.h
  tiling_solver_func.cpp
```

### 2.2 非stable 样板
必须继续按融合算子生成的核心内容：

```cpp
当前算子输出核心文件（保持现有协议）
  tiling_data.h
  tiling_func_common.h
  schedule_group_tail_tiling_func.cpp
  schedule_result*_g*.cpp
```

说明：
- `round_055` snapshot 中出现的 `register/`、`tiling/` 目录仅是分析/快照配套内容
- 它们不作为本次 ATT stable/非stable 拆分设计中的“非stable核心样板”
- 如果现有上层编译链路仍需要相关桩文件，则继续由现有调用者逻辑处理，不纳入本设计的拆分主体

### 2.3 第一阶段边界
第一阶段只做：
- solver stable 化

第一阶段不做：
- cache stable 化
- math/common/runtime stable 产物编译复用
- shape-count 相关常量下沉
- operator-specific `TilingData/TilingDataCopy` 下沉

---

## 3. 当前文件生成与编译链路职责

这是本次设计的关键前提。

### 3.1 ATT 层职责
ATT 当前接口只负责：
- 根据输入图/融合结果生成 Tiling 相关源码文本
- 以 `文件名 -> 文件内容` 的 map 形式返回

ATT **当前不负责**：
- 创建目录
- 真正写文件
- 编译源码
- 管理跨进程锁
- 管理 cache 目录生命周期

### 3.2 Codegen 层职责
Codegen 层当前负责：
- 调用 ATT / tiling 相关 generator
- 汇总生成结果
- 在不同场景下做一定的文件组织/合并

已确认的一点：
- **inductor 路径下会将 nonstable tiling 文件再次合并**，而 stable 部分不参与合并

### 3.3 Compile / 上层调用者职责
上层调用者负责：
- 真正创建目录
- 写入文件
- 调用编译工具链
- 管理 `cache_dir` / `pgo_dir` 等目录
- 管理编译缓存与复用

### 3.4 设计约束
因此本次 stable/非stable 拆分必须遵守：

> ATT 负责“产出 stable/nonstable 文件内容”；
> Codegen/Compile 上层负责“落盘、建目录、编译、加锁、复用”。

这意味着第一阶段不应将 `EnsureStableArtifactsReady()` 这类职责直接下沉到 ATT 内部执行，而应由上层调用者基于 ATT 输出结果来完成。

### 3.6 当前实际接口调用链（按现代码）

当前 Python -> Codegen -> ATT 的主调用链已经落地为：

```mermaid
flowchart TD
    A[compute_graph_compile<br/>asc_codegen_compile.py:1383] --> B[Schedule.scheduleV2]
    B --> C[asc_graph_compile<br/>asc_codegen_compile.py:1319]
    C --> D[generate_device_and_host_code<br/>asc_codegen_compile.py:465]
    D --> E[CodeGen.host_code_generator<br/>asc_codegen_compile.py:536]
    E --> F[codegen::Codegen::Generate / GenerateForInductor]
    F --> G[Codegen::GenerateStableSplit<br/>codegen.cpp:212]
    G --> H[TilingLib::GenerateStableSplit<br/>codegen_tiling.cpp:226]
    H --> I[att::GenTilingImplAutoFuseV3StableSplit<br/>gen_tiling_impl.cpp:167]
    I --> J[TilingCodeGenerator::GenTilingCode<br/>生成 nonstable_files]
    I --> K[StableSolverCodegen::Generate<br/>生成 stable_solver_files]
    K --> L[tiling_solver_types.h]
    K --> M[tiling_solver_class.h]
    K --> N[tiling_solver_func.cpp]
    J --> O[nonstable_files<br/>TilingHead/schedule_result/tail/solver_func]
    L --> P[pyautofuse host_code_generator 返回 py_tilings]
    M --> P
    N --> P
    O --> P
    P --> Q[pyautofuse.codegen/autofuse_backend<br/>返回 4 元组:<br/>tiling_def, host_tiling, op_kernel, stable_version]
    Q --> R[inductor 调用方仅落盘 nonstable 三件套<br/>并把 stable_version 传给 jit_compile argv]
    R --> S[jit_compile / compile_inner]
    S --> T[append_stable_solver_args<br/>按 stable_version + cache_dir/common_src 复用 stable 目录]
    T --> U[prepare_stable_solver_artifact<br/>若目录缺失且有源码则补构建]
    U --> V[write_stable_solver_files]
    U --> W[compile_stable_solver_objects]
    U --> X[archive_stable_solver_library]
    X --> Y[libatt_tiling_solver_stable.a]
    Y --> Z[generate_cmake_lists / ascbc_host_compile 注入 include/lib]
    O --> Z
    Z --> AA[最终 host tiling_func 与 stable solver .a 完成链接]
```

补充说明：
- `Codegen::Generate(...)` / `GenerateForInductor(...)` 只会对 `nonstable_files` 做 `CombineTilings(...)`，`stable_solver_files` 原样保留给上层复用。
- `TilingLib` 默认会走 `att::GenTilingImplAutoFuseV3StableSplit`；empty-tensor 场景仍按非 stable fallback 处理。
- 当前 nonstable `TilingHead` 已改为 `#include "tiling_solver_class.h"`，不再内嵌 `AxesReorderSolver` 主实现；真正的 solver 主实现只保留在 stable `.a` 对应源码中。
- 当前仓内已删除 `att::GenTilingImplAutoFuseV3(...)` 旧接口调用链；`codegen_func_` 仍保留，但其语义已统一为 split ABI，外部动态库仍只使用单一符号名 `CodegenTiling`。

### 3.7 当前第一阶段落地状态（相对本设计）

当前分支相对第一阶段设计的完成度如下：

- 已完成
  - ATT 显式返回 `stable_solver_files` + `nonstable_files`
  - Codegen split 接线完成，inductor 只合并 `nonstable_files`
  - 默认 ATT 内建 codegen 路径已优先走 `GenTilingImplAutoFuseV3StableSplit(...)`
  - 仓内 `GenTilingImplAutoFuseV3(...)` 调用者已清零，旧 ATT 接口已删除
  - 外部动态库 `CodegenTiling` 已统一到 split ABI，仍保持单一符号名
  - inductor/codegen Python 边界已返回 4 元组：`tiling_def, host_tiling, op_kernel, stable_version`
  - Python 层 stable artifact 生命周期完成：`stable_version`、`ready/failed`、`lock`、落盘、bisheng 编译、`ar` 打包
  - 后端在返回给 inductor 前已自动准备 stable artifact
  - `stable_solver_types.h / tiling_solver_class.h / tiling_solver_func.cpp` 可由真实生成结果编译成 `libatt_tiling_solver_stable.a`
  - nonstable `tiling_func` 已改为引用 stable solver 头，不再内嵌 solver 主实现
  - host 编译链已注入 stable include/lib，并已有 Python UT 覆盖
  - `jit_compile(...)` 保持原接口兼容：未显式传 `stable_version` 时会自动搜索默认 ready 版本，若存在多个 ready 版本则报错
  - tf / graph compile 主链和 PGO host so 编译链都已补齐 stable include/lib 透传
  - ATT ST/UT 本地编译链已新增公共 helper `CompileTilingBinaryWithStableSolver(...)`，统一生成 stable solver 三件套并自动链接 `tiling_solver_func.cpp`
  - 已完成 scenario / v35 / source_mirror 多处 axes_reorder stable case 的本地编译链收口，减少手工拼接 `GenerateAndWriteStableSolverFiles()` + `g++ ... tiling_solver_func.cpp ...` 的重复逻辑

- 当前已验证通过的关键闭环
  - `host_code_generator` 可返回 `__stable_solver_files__`
  - 真实 `stable_solver_files -> libatt_tiling_solver_stable.a` smoke check 通过
  - `TilingHead` 已 include stable solver header
  - `solver_func` 不再携带 `AxesReorderSolver::Run` 等主实现
  - `generate_cmake_lists(...)` 已验证会注入 stable include/lib
  - `fuser.codegen(...) / fuser.autofuse_backend(...)` 已返回 `stable_version`
  - `jit_compile(...)` 已验证在 `stable_version=None` 时能自动命中唯一 ready 版本，并在多版本冲突时报错
  - ATT ST 关键回归已通过：`TestGenAddLayerNormalModelInfoV2.case_axes_reorder_by_env`、`STestGenConcat.equal_priority_tiling`、`STestGenConcat.equal_priority_tiling_trade_off`、`STestGenConcat.case_axes_reorder`、`STestReduceSplitPenaltyV2.reduce_split_penalty_run`
  - helper 收口后的更大 ATT ST 子集已通过，包括 `test_autofuse_v2_axes_reorder*`、`test_autofuse_v2_axes_reorder_with_score_funcs*`、`TestApiTilingGen.gen_transpose021_split_api_tiling_success`、`STestGenConcatV2` 部分 case

- 还需要做的（待办）
  - [ ] 对外部 inductor 调用方做最终接线：把 `stable_version` 显式追加到 `jit_compile(..., argv)`
  - [ ] 补充外部 inductor 接入文档中的最终样例代码，覆盖显式传 `stable_version` 与不传时的兼容行为
  - [x] 增加端到端 ST：从 inductor 入口验证 `stable_version -> common_src/<stable_version>/solver/ -> jit_compile` 的真实复用链

- 还需要增强的（待办）
  - [x] 更严格的锁机制（当前已改为原子创建 build.lock，避免并发覆盖）
  - [x] 更强的 `stable_version` 输入白名单治理（如 compiler id / abi tag / stable generator 白名单源码摘要）
  - [ ] 更完整的 TF / inductor / 普通 JIT 端到端矩阵回归
  - [ ] 继续扩大 ATT ST 子集回归范围，覆盖更多 source_mirror / scenario / v35 本地编译路径
  - [x] 增加真实多进程并发复用验证，确认只有一个进程构建 stable solver，其余进程等待 ready/failed

---

## 4. 设计原则

### 4.1 不破坏现有文件生成协议
ATT 当前生成的非stable 文件组织方式保持不变：
- 不新增 `oo/` 目录语义
- 不改现有 result/tail/common/data 文件名协议
- 不强制改变现有上层写文件/合并文件方式

本次改动只改变：
- stable solver 的公共产物生成与复用方式
- 当前非stable 文件的内容引用方式
- compile 输入注入 include/lib 的方式

### 4.2 场景兼容优先
必须兼容：
- 普通 ATT JIT 路径
- inductor 场景
- tf 场景

兼容策略为：

> ATT 内部只提供 stable/nonstable 文件内容；
> Codegen/Compile 上层先完成 stable 产物准备，再向各 compile 场景暴露兼容旧协议的 nonstable 文件 + 增量 stable include/lib。

inductor/tf 不直接理解 stable/非stable 语义。

### 4.3 多进程并发而非多线程并发
当前多个算子编译是多进程并发，而不是多线程并发。
因此不能使用：
- 进程内 mutex
- condition_variable
- 静态状态变量

必须使用：
- 文件锁
- ready/failed 状态文件
- 版本目录隔离

---

## 5. 第一阶段总体方案

### 5.1 stable 产物形态
第一阶段 stable 产物为：

- 头文件：solver stable headers
- 源文件：solver stable source
- 编译结果：静态库 `.a`

最终产物：

```cpp
libatt_tiling_solver_stable.a
```

### 5.2.1 完整目录模型（stable 目录 + 易变编译目录）
第一阶段需要明确区分两类目录：

1. **公共 stable 目录**：跨算子、跨场景共享，仅承载 stable solver 公共产物
2. **易变编译目录**：单次算子编译工作目录，承载当前算子的 nonstable host/device 文件

公共 stable 目录统一为：

```cpp
cache_dir/
  pgo_dir/
  common_src/
    <stable_version>/
      solver/
        include/
          tiling_solver_types.h
          tiling_solver_class.h
        src/
          tiling_solver_func.cpp
        obj/
          tiling_solver_func.o
        lib/
          libatt_tiling_solver_stable.a
        stable.ready
        stable.failed
        stable.meta.json
        build.lock
```

易变编译目录不放在 `common_src/` 下，而是保留各场景现有单次编译临时目录语义：

```cpp
<temp_dir>/
  host/
    autofuse_tiling_data.h
    autofuse_tiling_func_common.h
    <graph_name>_tiling_func_*.cpp
    <graph_name>_infershape.cpp
    <graph_name>_get_kernel.cpp
  device/
    autofuse_tiling_data.h
    <graph_name>_op_kernel.cpp
```

场景约束：
- **tf 场景**继续使用现有 host/device 目录组织 nonstable 文件，再额外注入 stable include/lib
- **inductor 场景**虽然编译方式是 bisheng 直编，但 nonstable 输入目录仍可使用轻量的 host/device 临时目录；不会把 `common_src/` 拆成 host/device 子目录
- `common_src/<stable_version>/solver/` 始终只表达共享 stable artifact，不复制 tf/inductor 场景侧目录语义

因此完整模型是：
- `cache_dir/common_src/<stable_version>/solver/`：稳定、共享、跨算子复用
- `<temp_dir>/host|device`：易变、单次编译、算子专属


用户确认：
- `pgo_dir` 仅用于 PGO 相关 so/txt 文件
- 新增同级目录 `common_src/` 存放公共 stable 产物

第一阶段前置约束：
- 普通 JIT / inductor / tf 场景都必须能解析到同一语义、可共享、可写的公共 `cache_dir`
- 若某个场景无法提供公共 `cache_dir`，则该场景不进入 stable 复用路径，退化为原有路径

第一阶段 stable solver 目录定为：

```cpp
cache_dir/common_src/<stable_version>/solver/
```

完整布局：

```cpp
cache_dir/
  pgo_dir/
  common_src/
    <stable_version>/
      solver/
        include/
          tiling_solver_types.h
          tiling_solver_class.h
        src/
          tiling_solver_func.cpp
        obj/
          tiling_solver_func.o
        lib/
          libatt_tiling_solver_stable.a
        stable.ready
        stable.failed
        stable.meta.json
        build.lock
```

### 5.3 stable version 策略
采用**保守型** version 计算策略，纳入：
- stable generator 相关源码 hash
- 编译选项摘要
- 平台 / ABI 信息

第一阶段目标实现中，`stable generator 相关源码` 采用**固定白名单文件集合**，至少包括：
- `generator/stable/stable_solver_codegen.*`
- `generator/stable/stable_manifest.*`
- `generator/stable/stable_artifact_manager.*`
- 第一阶段实际参与生成 solver stable 输出的 `axes_reorder_solver_code` 模板文件

即：
只要 stable 模板或编译环境变化，就重建 stable solver 产物。

#### 5.3.1 当前实现状态
当前代码已经支持在 Python artifact 生命周期层**自动生成 stable_version**：
- 若调用方显式传入 `stable_version`，则优先使用传入值
- 若未传入，但存在 `stable_solver_files`，则自动基于以下输入生成 version：
  - `stable_solver_files` 内容摘要
  - `soc_version`
  - `compile_options`
  - `compiler_id`
  - `abi_tag`
  - stable generator 白名单源码摘要

当前自动生成输出格式为：

```cpp
stable_solver_v_<hash_prefix>
```

例如：

```cpp
stable_solver_v_a13f92c1
```

#### 5.3.2 当前仍存在的差距
当前自动 version 已能保证：
- stable solver 文件内容变化 => version 变化
- `compile_options` 变化 => version 变化
- `soc_version` 变化 => version 变化
- `compiler_id` 变化 => version 变化
- `abi_tag` 变化 => version 变化
- stable generator 白名单源码变化 => version 变化

与最初设计相比，当前剩余增强空间主要是：
- 如后续需要，可继续扩展更多平台/工具链环境摘要
- 进一步收敛白名单范围和治理策略

#### 5.3.3 后续增强方向
后续如果需要把 version 进一步收敛到“源码级唯一性”，可继续扩展输入：
- stable generator 白名单源码内容
- compiler id / abi tag
- 其他平台差异摘要

在当前第一阶段范围内，基于 `stable_solver_files + soc_version + compile_options` 的自动 version 已足以满足安全复用要求。

### 5.4 多进程等待策略
- 首个进程负责生成并编译 stable solver
- 其他进程阻塞等待
- 等待直到：
  - `stable.ready` 出现，成功继续
  - `stable.failed` 出现，直接失败返回

失败策略：
- 直接失败并上报 `stable.failed`
- 不在等待者中自动接管重试
- 第一阶段只在 `stable_version` 变化后允许重新尝试构建

### 5.5 原子落盘约束
为避免其他进程读到半成品目录，stable solver 产物必须采用：
- 临时目录生成
- 编译完成后原子 rename 到正式目录
- 最后再写 `stable.ready`

示例：

```cpp
cache_dir/common_src/<stable_version>/solver.tmp.<pid>/
```

构建完成后再原子切换为：

```cpp
cache_dir/common_src/<stable_version>/solver/
```

---

## 6. 输出物划分

### 6.1 stable 输出（第一阶段）
第一阶段只输出 solver stable 文件：

```cpp
include/
  tiling_solver_types.h
  tiling_solver_class.h

src/
  tiling_solver_func.cpp

lib/
  libatt_tiling_solver_stable.a
```

这些文件的内容来源于 ATT 当前 solver 代码模板：

```cpp
generator/solver_pass/axes_reorder_solver_code/
  axes_reorder_solver_class_def.cpp
  axes_reorder_solver_data_struct.cpp
  axes_reorder_solver_core_impl.cpp
  axes_reorder_solver_multicore.cpp
  axes_reorder_solver_local_buf.cpp
  axes_reorder_solver_autotuning.cpp
  axes_reorder_solver_equal_priority.cpp
  axes_reorder_solver_utility.cpp
  axes_reorder_solver_main.cpp
```

### 6.2 非stable 输出
继续保留现有 ATT 输出协议：

```cpp
当前算子输出核心文件
  tiling_data.h
  tiling_func_common.h
  schedule_group_tail_tiling_func.cpp
  schedule_result*_g*.cpp
```

这些文件中：
- 不再重复生成完整 solver 主算法实现
- 改为 include stable solver 头并在最终编译时 link stable solver `.a`

---

## 7. inductor / tf 场景梳理与修改点

### 7.1 当前 inductor 场景
从当前 codegen 逻辑可确认：

```cpp
Codegen::GenerateForInductor(...)
  -> GenerateTilingForInductor(...)
  -> CombineTilings(...)
```

即：
- inductor 路径不会直接按“拆分文件集合”消费 ATT 输出
- 而是会在 Codegen 层对 tiling 文件再次合并

### 7.2 inductor 场景的修正规则
第一阶段明确规定：

- `stable_solver_files`：**不参与** `CombineTilings`
- `nonstable_files`：继续按当前 inductor 逻辑执行 `CombineTilings`
- stable solver 产物目录与 tf / 普通场景保持一致：

```cpp
cache_dir/common_src/<stable_version>/solver/
```

也就是说：
- inductor 只对当前算子实例专属文件做合并
- stable 部分始终保持独立公共目录和统一复用方式

### 7.3 tf 场景
对于 tf 场景，当前设计要求同样成立：
- tf 不直接感知 stable/非stable 概念
- tf 只接收已整理好的 compile 输入
- stable solver 通过额外 include/lib 注入
- stable 目录与 inductor/普通场景一致

### 7.4 场景兼容原则
总结为：

- ATT：只负责内容生成
- Codegen：按场景组织/合并 nonstable 内容
- Compile/调用者：负责 stable 落盘、编译、锁和最终 compile 输入拼装

---

## 8. ATT 显式双 map 接口设计

### 8.1 ATT 侧接口设计
ATT 第一阶段不负责直接执行 stable 构建，而是显式提供两类文件内容：

```cpp
struct StableSplitTilingResult {
  std::map<std::string, std::string> stable_solver_files;
  std::map<std::string, std::string> nonstable_files;
};
```

推荐 ATT 侧生成接口演进为：

```cpp
Status GenerateStableSplitTilingFiles(..., StableSplitTilingResult &result);
```

其中：
- `stable_solver_files`：只包含第一阶段 solver stable 文件
- `nonstable_files`：包含当前算子实例专属的 tiling 文件

第一阶段建议 `stable_solver_files` 的 key 采用当前实现形式的文件名：

```cpp
tiling_solver_types.h
tiling_solver_class.h
tiling_solver_func.cpp
```

上层落盘时再映射到：

```cpp
cache_dir/common_src/<stable_version>/solver/
  include/
  src/
```

### 8.2 设计收益
显式双 map 的好处：
- 上层不需要通过命名规则猜哪些文件属于 stable
- inductor 可以明确只对 `nonstable_files` 执行 `CombineTilings`
- tf / 普通场景也能直接消费 `nonstable_files`
- 第二阶段扩展 cache stable 化时边界更自然

### 8.3 上层 Codegen / Compile 接口设计
由上层调用者新增：

```cpp
EnsureStableSolverArtifactsReady(...)
WriteStableSolverFiles(...)
CompileStableSolverLibrary(...)
BuildCompileInputsForScene(...)
```

即：
- ATT 不直接调用 `EnsureStableArtifactsReady()`
- 该职责属于 Codegen / Compile / 调用者层

---

## 9. 当前实现中的关键文件

### 9.1 已实际落地的实现文件

#### `att/generator/stable/stable_codegen_context.h`
职责：
- 定义 stable 构建上下文与产物信息的基础结构

#### `att/generator/stable/stable_solver_codegen.h/.cpp`
职责：
- 负责生成 solver stable 文件内容
- 输出：
  - `tiling_solver_types.h`
  - `tiling_solver_class.h`
  - `tiling_solver_func.cpp`

#### `compiler/python/compile_adapter.py`
职责：
- 当前 stable artifact 生命周期主实现
- 包含：
  - `stable_version` 解析
  - `common_src` 目录布局
  - ready/failed/lock
  - stable solver 文件落盘
  - bisheng 编译
  - `ar` 打包
  - inductor 默认 stable_version 搜索兼容逻辑

#### `compiler/py_module/pyautofuse.cpp`
职责：
- inductor Python/C++ 边界返回 4 元组
- 在返回给 inductor 前触发 stable artifact 准备

### 9.2 原始设计中提到但当前未按该路径落地的文件
以下文件仍属于原设计草案概念，当前实现未以它们作为主路径落地：
- `stable_manifest.h/.cpp`
- `stable_artifact_manager.h/.cpp`

如后续需要把 Python 侧 artifact 生命周期再上移/下沉，可再评估是否补回这组 C++ 管理文件。

---

## 10. 需要修改的文件

### 10.1 `att/CMakeLists.txt`
新增编译：

```cpp
generator/stable/stable_manifest.cpp
generator/stable/stable_solver_codegen.cpp
generator/stable/stable_artifact_manager.cpp
```

说明：
这里编译的是 stable 生成器能力，不是直接在 GE 主构建时产出 solver stable `.a`。

### 10.2 `att/gen_tiling_impl.h/.cpp`
修改职责：
- ATT 侧只负责构造 `StableSplitTilingResult`
- 不直接在 ATT 内调用 `EnsureSolverStableReady()`

### 10.3 `att/generator/tiling_code_generator.h/.cpp`
修改职责：
- 只负责当前算子 nonstable 文件生成
- nonstable 文件通过 include stable solver 头来引用 solver 能力
- 不再重复生成完整 solver 主算法实现

### 10.4 Codegen / Compile 上层调用链
需要在上层调用链中新增：
- `stable_solver_files` 落盘
- stable solver `.a` 编译
- compile 输入注入 include/lib/version
- inductor 场景仅对 `nonstable_files` 执行 `CombineTilings`

---

## 11. compile 输入设计

### 11.1 上层统一 compile inputs
compile inputs 由上层统一组织，再分别传给 inductor/tf。

建议结构：

```cpp
struct TilingCompileInputs {
  std::vector<std::string> source_files;
  std::vector<std::string> include_dirs;
  std::vector<std::string> static_libs;
  std::vector<std::string> extra_flags;
  std::string entry_source;
  std::string cache_key_suffix;
};
```

### 11.2 第一阶段注入内容
在原有 compile inputs 基础上新增：

#### include_dirs 增加
```cpp
cache_dir/common_src/<stable_version>/solver/include
```

#### static_libs 增加
```cpp
cache_dir/common_src/<stable_version>/solver/lib/libatt_tiling_solver_stable.a
```

#### cache_key_suffix 增加
```cpp
stable_version
```

### 11.3 inductor 场景 compile 输入规则
- `source_files` 中只放 **合并后的 nonstable 结果**
- `stable_solver_files` 不参与 `CombineTilings`
- inductor 的 `entry_source` 继续沿用当前 `CombineTilings` 的产物命名和入口规则，不因 stable 引入而改变
- stable 仍通过统一的 include/lib 注入：
  - include_dirs += stable solver include
  - static_libs += stable solver `.a`

### 11.4 场景兼容原则
- inductor/tf 仍然只看到原有 nonstable 文件协议
- stable 只作为额外 include/lib 注入
- 场景方不负责等待锁、不负责判断 stable 是否 ready

---

## 12. 跨进程构建机制

### 12.1 锁文件
```cpp
build.lock
```

当前实现已改为：
- 使用原子方式创建 `build.lock`
- 若锁已存在，则后续进程不会覆盖，而是进入等待 `ready/failed` 分支

### 12.2 成功标记
```cpp
state/stable.ready
```
写入时机：
- stable solver 文件已生成
- `libatt_tiling_solver_stable.a` 已成功生成
- `stable.meta.json` 已写完

### 12.3 失败标记
```cpp
state/stable.failed
```
写入失败摘要与时间。

### 12.4 等待逻辑
等待者阻塞等待，释放锁后重新检查：
- 若 `stable.ready` 存在 -> 成功继续
- 若 `stable.failed` 存在 -> 直接失败返回

---

## 13. 第一阶段关键时序图

```mermaid
sequenceDiagram
    autonumber

    participant Op1 as 首个算子编译请求
    participant Op2 as 第二个算子编译请求
    participant ATT as ATT generator
    participant CG as Codegen层
    participant MGR as 上层stable artifact管理
    participant FS as cache_dir/common_src
    participant PY as Python编译脚本层
    participant CC as 编译工具链

    rect rgb(235, 245, 255)
    Note over ATT,CG: ATT 侧显式双 map 输出<br/>stable_solver_files + nonstable_files
    Op1->>ATT: GenerateStableSplitTilingFiles(...)
    ATT-->>Op1: stable_solver_files + nonstable_files
    Op1->>CG: 传入 StableSplitTilingResult
    end

    rect rgb(245, 255, 235)
    Note over MGR,FS: 上层负责 stable 落盘/锁/编译/ready-failed
    Op1->>MGR: EnsureStableSolverArtifactsReady(cache_dir, stable_version, stable_solver_files)
    MGR->>FS: 检查 common_src/<stable_version>/solver/state/stable.ready
    alt stable 已存在
        FS-->>MGR: ready = true
        MGR-->>Op1: 返回 stable include/lib 路径
    else stable 不存在
        MGR->>FS: 获取 build.lock
        FS-->>MGR: 锁成功
        MGR->>FS: 创建 solver.tmp.<pid>/
        MGR->>FS: 落盘 stable_solver_files
        MGR->>PY: 请求编译 stable solver .a
        PY->>CC: 调用现有 compile 工具链
        CC-->>PY: 生成 libatt_tiling_solver_stable.a
        PY-->>MGR: 编译成功/失败
        alt 编译成功
            MGR->>FS: 原子 rename tmp -> solver/
            MGR->>FS: 写 stable.meta.json
            MGR->>FS: 写 stable.ready
            MGR-->>Op1: 返回 stable include/lib 路径
        else 编译失败
            MGR->>FS: 写 stable.failed
            MGR-->>Op1: 返回失败
        end
    end
    end

    rect rgb(255, 248, 235)
    Note over CG,PY: nonstable 引用 stable solver 头并进入场景编译
    Op1->>CG: 继续生成/整理 nonstable_files
    alt 普通/tf场景
        CG->>CG: 直接使用 nonstable_files
    else inductor场景
        CG->>CG: CombineTilings(nonstable_files only)
    end
    CG->>PY: 注入 stable include/lib/version
    PY->>CC: 编译当前算子
    CC-->>PY: 编译成功
    PY-->>Op1: 首个算子编译完成
    end

    rect rgb(245, 245, 245)
    Note over Op2,MGR: 第二个算子等待/复用 stable
    Op2->>ATT: GenerateStableSplitTilingFiles(...)
    ATT-->>Op2: stable_solver_files + nonstable_files
    Op2->>CG: 传入 StableSplitTilingResult
    Op2->>MGR: EnsureStableSolverArtifactsReady(...)
    alt 首个算子仍在构建 stable
        MGR->>FS: 检查 stable.ready / stable.failed
        FS-->>MGR: ready 不存在，failed 不存在
        MGR->>FS: 等待 build.lock 释放
        alt 首个算子成功
            FS-->>MGR: stable.ready 出现
            MGR-->>Op2: 返回 stable include/lib 路径
        else 首个算子失败
            FS-->>MGR: stable.failed 出现
            MGR-->>Op2: 失败返回
        end
    else stable 已就绪
        FS-->>MGR: stable.ready = true
        MGR-->>Op2: 直接复用 stable include/lib 路径
    end

    alt stable 已就绪
        alt 普通/tf场景
            CG->>CG: 使用 nonstable_files
        else inductor场景
            CG->>CG: CombineTilings(nonstable_files only)
        end
        CG->>PY: 注入 stable include/lib/version
        PY->>CC: 编译第二个算子
        CC-->>PY: 编译成功
        PY-->>Op2: 第二个算子编译完成
    else stable 失败
        Op2-->>Op2: 编译失败退出
    end
    end
```

---

## 14. 第一阶段实施状态与待办

### 14.1 已完成
- [x] ATT 输出 `StableSplitTilingResult`
- [x] stable solver 三件套生成：
  - `tiling_solver_types.h`
  - `tiling_solver_class.h`
  - `tiling_solver_func.cpp`
- [x] stable solver `.a` 构建与 `ready/failed/lock` 生命周期
- [x] nonstable 代码改为引用 stable solver 头，不再重复生成 solver 主实现
- [x] compile 输入注入 stable include/lib/version
- [x] inductor 边界升级为 4 元组：
  - `tiling_def, host_tiling, op_kernel, stable_version`
- [x] 后端在返回给 inductor 前自动准备 stable artifact
- [x] `jit_compile(...)` 保持接口兼容：未显式传 `stable_version` 时自动搜索唯一 ready 版本，多版本时报错

### 14.2 还需要做的（待办）
- [ ] 外部 inductor 调用方最终接线：把 `stable_version` 追加到 `jit_compile(..., argv)`
- [ ] 补一条正式 ST，覆盖 inductor 入口到 `common_src/<stable_version>/solver/` 的真实复用链
- [ ] 将外部 inductor 调用链文档中的样例代码完全更新为当前 4 元组协议

### 14.3 还需要增强的（待办）
- [ ] 更严格的锁机制（当前为 lock 文件 + wait）
- [ ] 更强的 `stable_version` 输入白名单治理
- [ ] 更完整的 TF / inductor / 普通 JIT 回归矩阵
- [ ] 增加真实多进程并发复用验证

---

## 14. 验证要求

### 14.1 功能验证
1. 首次编译会生成 stable solver 产物
2. 后续算子复用 stable solver `.a`
3. nonstable 文件协议不变

### 14.2 并发验证
1. 多进程并发时只有一个进程真正 build stable solver
2. 其他进程等待 ready/failed

### 14.3 场景验证
1. 普通 ATT JIT 可编
2. inductor 可编
3. tf 可编

### 14.4 回归矩阵（当前建议执行集）

| 场景 | 输入方式 | stable 传递方式 | 期望验证点 | 当前验证入口 |
|------|----------|-----------------|------------|--------------|
| 普通 JIT | `compile_adapter.jit_compile(...)` | 显式 `stable_version` | 能解析 `common_src/<stable_version>/solver/`，host/link 使用 stable include/lib | `tests/autofuse/ut/python/test_replace_kernel.py` |
| 普通 JIT | `compile_adapter.jit_compile(...)` | 不传 `stable_version` | 仅 1 个 ready 版本时自动命中；多个 ready 版本时报错 | `tests/autofuse/ut/python/test_replace_kernel.py` |
| inductor 分步式 | `fuser.schedule(...)` + `fuser.codegen(...)` | 返回 4 元组中的 `stable_version` | `fuser.codegen(...)` 返回 `stable_version`；后端已提前准备 stable artifact | `tests/autofuse/ut/python/test_python_ascir.py` |
| inductor 一体式 | `fuser.autofuse_backend(...)` | 返回 4 元组中的 `stable_version` | `fuser.autofuse_backend(...)` 返回 `stable_version`；后端已提前准备 stable artifact | `tests/autofuse/ut/python/test_python_ascir.py` |
| inductor ST | `fuser.codegen(...)` + `jit_compile(...)` | 显式 / fallback | `stable_version -> common_src/<stable_version>/solver/ -> jit_compile` 真实复用链 | `tests/autofuse/st/python/test_python_ascir_st.py` |
| stable artifact 并发 | `prepare_stable_solver_artifact(...)` | 同一 `stable_version` | 多进程并发下仅 1 个进程真正构建，其余进程复用 ready 结果 | `tests/autofuse/st/python/test_stable_solver_artifact_st.py` |
| TF / graph compile | `asc_codegen_compile.py` | `host_code_generator` 返回 `stable_solver_files`，再转 `stable_version/include/lib` | `generate_device_and_host_code -> get_stable_solver_compile_args -> generate_cmake_lists` 链路保持可用 | 现有 UT + 后续外部联调 |

说明：
- 当前仓内对 TF 路径已有 host/device/stable 注入逻辑和相关 UT 覆盖，但真正依赖外部框架编排的端到端联调仍建议在框架侧做补充验证。
- 对 inductor，建议外部调用方最终统一使用显式 `--stable_version=<stable_version>`，fallback 仅作为兼容策略。

### 14.5 可执行回归清单（当前建议顺序）

#### A. 普通 JIT（仓内已覆盖）
- [x] `jit_compile(..., --stable_version=<stable_version>)` 成功复用 stable solver
- [x] `jit_compile(...)` 不传 `stable_version` 时自动命中唯一 ready 版本
- [x] `jit_compile(...)` 不传 `stable_version` 且存在多个 ready 版本时报错

对应入口：
- `tests/autofuse/ut/python/test_replace_kernel.py`

#### B. inductor（仓内已覆盖）
- [x] `fuser.codegen(...)` 返回 4 元组
- [x] `fuser.autofuse_backend(...)` 返回 4 元组
- [x] 后端返回前已准备 stable artifact
- [x] inductor ST 验证 `stable_version -> common_src/<stable_version>/solver/ -> jit_compile`

对应入口：
- `tests/autofuse/ut/python/test_python_ascir.py`
- `tests/autofuse/st/python/test_python_ascir_st.py`

#### C. stable artifact 并发（仓内已覆盖）
- [x] 两进程并发调用 `prepare_stable_solver_artifact(...)` 最终都成功
- [x] 最终只生成一份 ready artifact，无 failed 标记

对应入口：
- `tests/autofuse/st/python/test_stable_solver_artifact_st.py`

#### D. TF / graph compile（仓内主链已覆盖，外部框架仍建议联调）
- [x] `host_code_generator` 返回 `__stable_solver_files__`
- [x] `get_stable_solver_compile_args(...)` 能把 stable version/include/lib 解析给 graph compile
- [x] `generate_cmake_lists(...)` 已验证注入 stable include/lib
- [x] `pgo_kernel_compile(...)` 已验证透传 stable include/lib 到 PGO host so 编译链
- [x] `asc_graph_compile(...)` 已验证向 `asc_pgo_exec(...)` 透传 stable include/lib
- [ ] 在真实 TF/graph compile 外部编排下跑一次端到端联调，确认框架侧完整闭环

对应入口：
- `tests/autofuse/ut/python/test_python_ascir.py`
- `tests/autofuse/ut/python/test_replace_kernel.py`
- 外部框架联调

---

## 15. 非目标
第一阶段明确不做：
- cache stable 化
- math/common/runtime stable 编译复用
- `TilingData/TilingDataCopy` stable 化
- shape-count 常量下沉
- 改 ATT 自身工程源码的 stable 分层

---

## 16. 后续阶段展望
第二阶段可扩展：
- `tiling_cache_types.h`
- `tiling_cache_common.h`
- `tiling_cache_context.h`

第三阶段可扩展：
- `tiling_math_common.h`
- `tiling_runtime_context.h`
- 其他公共 stable 头

但均建立在第一阶段 solver stable 化验证通过的基础上。

# ATT solver stable 化第一阶段 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 ATT 生成的 TilingFunc 中 solver 相关 stable 内容拆出为公共静态库 `libatt_tiling_solver_stable.a`，由 Codegen/Compile 上层负责落盘、编译与跨进程复用，同时保持 ATT 当前 nonstable 文件输出协议不变。

**Architecture:** ATT 第一阶段显式返回 `stable_solver_files` 与 `nonstable_files` 两份源码 map；Codegen/Compile 上层将 stable solver 文件落盘到 `cache_dir/common_src/<stable_version>/solver/`，通过文件锁和 ready/failed 状态管理跨进程复用，再把 stable include/lib 注入普通、inductor、tf 三类 compile 输入。inductor 仅对 `nonstable_files` 执行 `CombineTilings`，stable 路径与 tf/普通场景统一。


当前执行状态快照（2026-04-09）
Task 1: 已完成（stable 生成器骨架已接入，提交：6d76526d）
Task 2: 已完成（ATT 显式双 map 已接入，提交：864e1ca6）
Task 3: 已完成（stable solver 文件生成骨架已接入，提交：6d76526d, 864e1ca6）
Task 4: 已完成（nonstable 侧引用 stable 路径与 split 逻辑已接入，提交：864e1ca6, 70111af1）
Task 5: 已完成（Codegen 层显式双 map 与 inductor nonstable-only 合并已接入，提交：70111af1）
Task 6: 已完成（compile_adapter 生命周期与 .a 构建入口已接入，提交：59573ef5）
Task 7: 已完成（tf/inductor/普通场景 stable include/lib/version 注入链路已接入，提交：59059505, 0c5111d8, 59573ef5）
Task 8: 已完成（host_code_generator 相关 UT 通过；stable artifact 生命周期回归用例通过；真实 `.a` 落盘验证通过）

## 时序图（任务映射）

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
    Note over ATT,CG: Task 1-4<br/>ATT 显式双 map + stable solver 文件生成
    Op1->>ATT: GenerateStableSplitTilingFiles(...)
    ATT-->>Op1: stable_solver_files + nonstable_files
    Op1->>CG: 接收 StableSplitTilingResult
    end

    rect rgb(245, 255, 235)
    Note over MGR,FS: Task 6<br/>上层 stable 落盘、锁、编译、ready-failed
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
    Note over CG,PY: Task 4-5, 7<br/>nonstable 引用 stable solver 头 + 场景 compile 输入注入
    Op1->>CG: 继续整理 nonstable_files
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
    Note over Op2,MGR: Task 6, 8<br/>第二个算子等待/复用 stable
    Op2->>ATT: GenerateStableSplitTilingFiles(...)
    ATT-->>Op2: stable_solver_files + nonstable_files
    Op2->>CG: 接收 StableSplitTilingResult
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

### 模板来源与 stable 生成关系
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/*` 是 ATT 当前 solver 代码模板来源，承载 solver 各段代码的生成素材和拼接逻辑。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.*` 是第一阶段新增的 **stable 导出适配器**，职责不是重写一套 solver，而是复用/汇总 `axes_reorder_solver_code/*` 的稳定子集，生成：
  - `include/tiling_solver_types.h`
  - `include/tiling_solver_class.h`
  - `src/tiling_solver_func.cpp`
- 调用方向必须保持为：
  - ATT 主生成链路调用 `stable_solver_codegen.*`
  - `stable_solver_codegen.*` 再复用 `axes_reorder_solver_code/*` 的模板/片段生成 stable_solver_files
- 实现约束：`stable_solver_codegen.cpp` 不允许手工长期维护一套与 `axes_reorder_solver_code/*` 平行的 solver 正文；若需要新增/修改 solver 主逻辑，应优先修改模板来源，再由 stable 导出适配器复用。

### 模板来源与 stable 生成关系
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/*` 是 ATT 当前 solver 代码模板来源，承载 solver 各段代码的生成素材和拼接逻辑。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.*` 是第一阶段新增的 **stable 导出适配器**，职责不是重写一套 solver，而是复用/汇总 `axes_reorder_solver_code/*` 的稳定子集，生成：
  - `include/tiling_solver_types.h`
  - `include/tiling_solver_class.h`
  - `src/tiling_solver_func.cpp`
- 调用方向必须保持为：
  - ATT 主生成链路调用 `stable_solver_codegen.*`
  - `stable_solver_codegen.*` 再复用 `axes_reorder_solver_code/*` 的模板/片段生成 `stable_solver_files`
- 第一阶段实现上，优先方式是：
  - 从 `axes_reorder_solver_code/*` 抽取可复用的稳定代码片段生成函数
  - 由 `stable_solver_codegen.*` 调用这些片段函数并重组为 stable 三件套
- 明确禁止：
  - 在 `stable_solver_codegen.cpp` 中长期手工维护一套与 `axes_reorder_solver_code/*` 平行的 solver 正文
  - 让 stable 与 nonstable 分别维护两套独立 solver 实现
- 若当前阶段无法一次性把所有片段函数抽平，允许先打通 stable 骨架链路，再逐步把 solver 正文从 `axes_reorder_solver_code/*` 向可复用片段收敛。

## 文件职责与改动范围

### 新增文件
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h` — 定义 stable 构建上下文与产物信息结构。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h` — 声明 solver stable 文件生成器。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp` — 从 ATT solver 模板生成 `tiling_solver_types.h`、`tiling_solver_class.h`、`tiling_solver_func.cpp`。

### 修改文件（ATT 层）
- `compiler/graph/optimize/autofuse/att/CMakeLists.txt` — 编译 stable 生成器能力源文件。
- `compiler/graph/optimize/autofuse/att/gen_tiling_impl.h` — 暴露 stable split 结果结构或相关接口声明。
- `compiler/graph/optimize/autofuse/att/gen_tiling_impl.cpp` — ATT 侧返回显式双 map：`stable_solver_files` / `nonstable_files`。
- `compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.h` — 扩展生成配置，支持 nonstable 引用 stable solver 头。
- `compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.cpp` — 停止重复生成 solver 主算法实现，只在 nonstable 文件中 include stable solver 头。

### 修改文件（Codegen / Compile 上层）
- `compiler/graph/optimize/autofuse/codegen/codegen.h` — 扩展 codegen 结果结构或 compile 输入结构，承载 stable/nonstable 双 map 与 stable compile 输入附加字段。
- `compiler/graph/optimize/autofuse/codegen/codegen.cpp` — inductor 仅对 `nonstable_files` 执行 `CombineTilings`，并把 stable include/lib/version 注入 compile 输入。
- `compiler/graph/optimize/autofuse/codegen/codegen_tiling.h` — 声明新的 stable split 生成接口。
- `compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp` — 接线 stable split 生成、inductor nonstable 合并与稳定产物路径注入。
- `compiler/graph/optimize/autofuse/compiler/python/compile_adapter.py` — inductor 场景编译输入适配脚本，负责接收 stable include/lib 参数并将其透传给编译入口。
- `compiler/graph/optimize/autofuse/compiler/python/ascendc_compile.py` — inductor/common host-device 编译与链接脚本，支持稳定 solver include/lib 注入。
- `compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py` — tf 场景完整编译链路，接收并透传 stable solver 相关参数。
- `compiler/graph/optimize/autofuse/compiler/python/ascbc_kernel_compile.py` — tf 场景 kernel 编译脚本，若 compile options / link inputs 需要扩展，补充 stable 参数接入。

### 只读参考文件（不直接改动，作为 stable 生成模板来源）
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_class_def.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_data_struct.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_core_impl.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_multicore.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_local_buf.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_autotuning.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_equal_priority.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_utility.cpp`
- `compiler/graph/optimize/autofuse/att/generator/solver_pass/axes_reorder_solver_code/axes_reorder_solver_main.cpp`
- `docs/superpowers/specs/2026-04-08-att-tiling-stable-solver-phase1-design.md`

### 测试 / 验证关注点
- ATT 侧 stable/nonstable 双 map 内容正确性。
- stable 目录：`cache_dir/common_src/<stable_version>/solver/`。
- Codegen/Compile 上层的多进程锁与 `stable.ready` / `stable.failed` 行为。
- 普通 / inductor / tf 三场景 compile 输入是否正确注入 stable include/lib。
- inductor 仅合并 nonstable，stable 不参与 `CombineTilings`。

---

### Task 1: 新增 ATT stable solver 生成器骨架

**Files:**
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp`
- Modify: `compiler/graph/optimize/autofuse/att/CMakeLists.txt`
- Test: `ninja ge_ir_proto -v`（或当前工程最小可编目标）

- [ ] **Step 1: 先建立 stable 骨架链路，不抽取 solver 正文**

目标：
- `stable_solver_codegen.*` 先只提供最小可编接口
- 不在这一步复制或重写 `axes_reorder_solver_code/*` 中的 solver 正文
- 先保证后续可以挂接 ATT 双 map 和上层 stable artifact 生命周期

- [ ] **Step 2: 新增 stable 上下文与最小生成器接口**

```cpp
// compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h
#ifndef COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_CODEGEN_CONTEXT_H_
#define COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_CODEGEN_CONTEXT_H_

#include <string>

namespace ge::autofuse::att {

struct StableCodegenContext {
  std::string cache_dir;
  std::string common_src_dir;
  std::string stable_version;
  std::string compiler_id;
  std::string abi_tag;
  std::string compile_flags_digest;
};

}  // namespace ge::autofuse::att

#endif
```

```cpp
// compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h
#ifndef COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_SOLVER_CODEGEN_H_
#define COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_SOLVER_CODEGEN_H_

#include <map>
#include <string>

#include "compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h"
#include "graph/status.h"

namespace ge::autofuse::att {

class StableSolverCodegen {
 public:
  Status Generate(const StableCodegenContext &ctx,
                  std::map<std::string, std::string> &stable_solver_files) const;
};

}  // namespace ge::autofuse::att

#endif
```

- [ ] **Step 2: 先写最小实现，保证新增文件能进编译**

```cpp
// compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
#include "compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h"

namespace ge::autofuse::att {

Status StableSolverCodegen::Generate(const StableCodegenContext &,
                                     std::map<std::string, std::string> &stable_solver_files) const {
  stable_solver_files.clear();
  return SUCCESS;
}

}  // namespace ge::autofuse::att
```

- [ ] **Step 3: 在 `att/CMakeLists.txt` 接线新增源文件**

```cmake
compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
```

- [ ] **Step 4: 编译验证新增模块不破坏工程**

Run: `ninja ge_ir_proto -v`
Expected: 编译通过；若该目标不覆盖 ATT，则运行当前工程中最小可编目标，要求新增文件无编译错误。

- [ ] **Step 5: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/att/CMakeLists.txt \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
git commit -m "feat: add ATT stable solver codegen scaffolding"
```

### Task 2: ATT 显式输出 stable/nonstable 双 map

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/gen_tiling_impl.h`
- Modify: `compiler/graph/optimize/autofuse/att/gen_tiling_impl.cpp`
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h`
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp`
- Test: 触发 ATT 生成路径，检查是否得到双 map 结果

- [ ] **Step 1: 在 ATT 侧定义显式双 map 结构**

```cpp
// in gen_tiling_impl.h
struct StableSplitTilingResult {
  std::map<std::string, std::string> stable_solver_files;
  std::map<std::string, std::string> nonstable_files;
};
```

- [ ] **Step 2: 为 stable solver 文件生成定义固定 key**

```cpp
Status StableSolverCodegen::Generate(const StableCodegenContext &,
                                     std::map<std::string, std::string> &stable_solver_files) const {
  stable_solver_files.clear();
  stable_solver_files["include/tiling_solver_types.h"] = "...";
  stable_solver_files["include/tiling_solver_class.h"] = "...";
  stable_solver_files["src/tiling_solver_func.cpp"] = "...";
  return SUCCESS;
}
```

- [ ] **Step 3: 在 `gen_tiling_impl.cpp` 中输出 stable/nonstable 双 map**

```cpp
Status GenerateStableSplitTilingFiles(..., StableSplitTilingResult &result) {
  result.stable_solver_files.clear();
  result.nonstable_files.clear();

  StableCodegenContext stable_ctx;
  stable_ctx.cache_dir = cache_dir;
  stable_ctx.common_src_dir = cache_dir + "/common_src";
  stable_ctx.compiler_id = compiler_id;
  stable_ctx.abi_tag = abi_tag;
  stable_ctx.compile_flags_digest = compile_flags_digest;

  StableSolverCodegen stable_codegen;
  GE_CHK_STATUS_RET(stable_codegen.Generate(stable_ctx, result.stable_solver_files),
                    "Generate stable solver files failed");

  auto nonstable_files = GenerateCurrentOperatorNonStableFiles(...);
  result.nonstable_files = std::move(nonstable_files);
  return SUCCESS;
}
```

- [ ] **Step 4: 验证 stable 与 nonstable 文件集合边界**

Run: 打印或断言 `stable_solver_files` 和 `nonstable_files`
Expected:
- stable 只包含 3 个 solver 文件
- nonstable 只包含当前算子实例文件（`tiling_data.h`、`tiling_func_common.h`、tail/result cpp）

- [ ] **Step 5: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/att/gen_tiling_impl.h \
  compiler/graph/optimize/autofuse/att/gen_tiling_impl.cpp \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
git commit -m "feat: split ATT tiling output into stable and nonstable maps"
```

### Task 3: 生成 solver stable 文件内容并保证 stable 头自包含

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp`
- Test: 对照设计文档检查 stable solver 文件文本

- [ ] **Step 1: 生成 `include/tiling_solver_types.h` 内容**

```cpp
stable_solver_files["include/tiling_solver_types.h"] = R"CPP(#ifndef ATT_TILING_SOLVER_TYPES_H_
#define ATT_TILING_SOLVER_TYPES_H_

namespace ge::autofuse::att {
// types extracted from axes_reorder solver code
}

#endif
)CPP";
```

- [ ] **Step 2: 生成 `include/tiling_solver_class.h` 内容，且仅依赖 stable 头**

```cpp
stable_solver_files["include/tiling_solver_class.h"] = R"CPP(#ifndef ATT_TILING_SOLVER_CLASS_H_
#define ATT_TILING_SOLVER_CLASS_H_

#include "tiling_solver_types.h"

namespace ge::autofuse::att {
class AxesReorderSolver {
 public:
  explicit AxesReorderSolver(const AxesReorderSolverInput &input) : input_(input) {}
  virtual ~AxesReorderSolver() = default;
  bool Run(bool is_trade_off, bool block_loop_auto_tune, bool enable_auto_tune,
           bool enable_equal_order = false);
 protected:
  virtual bool CalUsedCoreNum(double &used_core_num) = 0;
  virtual bool CalRealUsedCoreNum(int64_t &used_corenum) = 0;
  virtual bool SatisfyThresholdUBSize() = 0;
  virtual double GetPerf() = 0;
  virtual bool SatisfyUBSizeCacheLine(uint32_t idx) = 0;
  AxesReorderSolverInput input_;
  bool is_empty_tensor_{false};
};
}

#endif
)CPP";
```

- [ ] **Step 3: 生成 `src/tiling_solver_func.cpp` 内容**

```cpp
stable_solver_files["src/tiling_solver_func.cpp"] = R"CPP(#include "tiling_solver_class.h"

namespace ge::autofuse::att {

bool AxesReorderSolver::Run(bool is_trade_off, bool block_loop_auto_tune,
                            bool enable_auto_tune, bool enable_equal_order) {
  // emit solver body extracted from ATT solver templates
  return false;
}

}  // namespace ge::autofuse::att
)CPP";
```

- [ ] **Step 4: 校验 stable 头不 include nonstable 文件**

Run: 检查 `tiling_solver_class.h` / `tiling_solver_types.h`
Expected:
- 不 include `tiling_func_common.h` / `tiling_data.h`
- 仅依赖 stable 头自身

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
git commit -m "feat: generate ATT stable solver source files"
```

### Task 4: nonstable 生成结果改为引用 stable solver 头

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.h`
- Modify: `compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.cpp`
- Test: 当前算子 nonstable 文件不再重复生成 solver 实现

- [ ] **Step 1: 为 nonstable 生成引入 stable solver 配置**

```cpp
struct TilingCodegenOptions {
  bool use_solver_stable = false;
};
```

- [ ] **Step 2: 在 nonstable common/entry 文件中 include stable solver 头**

```cpp
#include "tiling_solver_types.h"
#include "tiling_solver_class.h"
```

- [ ] **Step 3: 删除/跳过重复生成 solver 主算法实现的逻辑**

```cpp
if (options.use_solver_stable) {
  // do not emit solver implementation body here
}
```

- [ ] **Step 4: 验证 nonstable 文件协议不变**

Run: 触发一条 ATT 生成链路并检查输出文件名
Expected:
- 仍有 `tiling_data.h`
- 仍有 `tiling_func_common.h`
- 仍有 tail/result cpp
- 但不再内嵌完整 solver 主实现

- [ ] **Step 5: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.h \
  compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.cpp
git commit -m "feat: make ATT nonstable tiling reference stable solver headers"
```

### Task 5: Codegen 层接入显式双 map，并让 inductor 仅合并 nonstable

**Files:**
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen.h`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen.cpp`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen_tiling.h`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp`
- Test: 普通 / inductor 场景下 codegen 结果正确

- [ ] **Step 1: 在 codegen 层接收 ATT 显式双 map 结果**

```cpp
struct StableSplitTilingResult {
  std::map<std::string, std::string> stable_solver_files;
  std::map<std::string, std::string> nonstable_files;
};
```

- [ ] **Step 2: 普通 / tf 路径直接消费 `nonstable_files`，保留 `stable_solver_files` 供上层落盘**

```cpp
auto split_result = tiling_lib_.GenerateStableSplit(...);
result.tiling_files = split_result.nonstable_files;
result.stable_solver_files = split_result.stable_solver_files;
```

- [ ] **Step 3: inductor 路径仅对 `nonstable_files` 执行 `CombineTilings`**

```cpp
auto split_result = tiling_lib_.GenerateStableSplitForInductor(...);
GE_CHK_STATUS_RET(CombineTilings(split_result.nonstable_files, result.tiling), ...);
result.stable_solver_files = split_result.stable_solver_files;
```

- [ ] **Step 4: 验证 inductor 不合并 stable 文件**

Run: 打印或断言 inductor 路径输入
Expected:
- `CombineTilings` 输入仅来自 `nonstable_files`
- `stable_solver_files` 仍保持 3 个独立文件

- [ ] **Step 5: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/codegen/codegen.h \
  compiler/graph/optimize/autofuse/codegen/codegen.cpp \
  compiler/graph/optimize/autofuse/codegen/codegen_tiling.h \
  compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp
git commit -m "feat: split stable and nonstable tiling files in codegen"
```

### Task 6: 在 Compile / 上层调用者实现 stable 目录、锁、落盘与 `.a` 编译

**Files:**
- Modify: `compiler/graph/optimize/autofuse/compiler/python/compile_adapter.py`
- Modify: `compiler/graph/optimize/autofuse/compiler/python/ascendc_compile.py`
- Modify: `compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py`
- Modify: `compiler/graph/optimize/autofuse/compiler/python/ascbc_kernel_compile.py`
- Test: 生成 `cache_dir/common_src/<stable_version>/solver/lib/libatt_tiling_solver_stable.a`

- [ ] **Step 1: 在上层定义 stable version 与目录 helper**

```python
def build_stable_solver_version(compiler_id: str, abi_tag: str, compile_flags_digest: str) -> str:
    digest = f"{compiler_id}|{abi_tag}|{compile_flags_digest}|stable_solver_codegen|axes_reorder_solver_code"
    return str(hash(digest))

def get_stable_solver_root(cache_dir: str, stable_version: str) -> str:
    return os.path.join(cache_dir, "common_src", stable_version, "solver")
```

- [ ] **Step 2: 用 `solver.tmp.<pid>` 临时目录落盘 `stable_solver_files`**

```python
def write_stable_solver_files(tmp_root: str, stable_solver_files: dict):
    for relative_path, content in stable_solver_files.items():
        full_path = os.path.join(tmp_root, relative_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as f:
            f.write(content)
```

- [ ] **Step 3: 在上层实现 `build.lock` / `stable.ready` / `stable.failed`**

```python
def get_build_lock_file(solver_root: str) -> str:
    return os.path.join(solver_root, "state", "build.lock")

def get_ready_file(solver_root: str) -> str:
    return os.path.join(solver_root, "state", "stable.ready")

def get_failed_file(solver_root: str) -> str:
    return os.path.join(solver_root, "state", "stable.failed")
```

- [ ] **Step 4: 复用现有 compile 工具链生成 `.a`，并在成功后原子 rename + 写 ready**

```python
def ensure_stable_solver_artifacts_ready(cache_dir: str, stable_version: str,
                                         stable_solver_files: dict, compile_options: str):
    solver_root = get_stable_solver_root(cache_dir, stable_version)
    ready_file = get_ready_file(solver_root)
    failed_file = get_failed_file(solver_root)
    if os.path.exists(ready_file):
        return solver_root
    tmp_root = solver_root + f".tmp.{os.getpid()}"
    write_stable_solver_files(tmp_root, stable_solver_files)
    compile_stable_solver_library(tmp_root, compile_options)
    os.rename(tmp_root, solver_root)
    open(ready_file, "w").close()
    return solver_root
```

- [ ] **Step 5: 验证稳定库产物存在**

Run: `ls cache_dir/common_src/<stable_version>/solver/lib/libatt_tiling_solver_stable.a`
Expected: 文件存在且大小非 0

- [ ] **Step 6: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/compiler/python/compile_adapter.py \
  compiler/graph/optimize/autofuse/compiler/python/ascendc_compile.py \
  compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py \
  compiler/graph/optimize/autofuse/compiler/python/ascbc_kernel_compile.py
git commit -m "feat: build ATT stable solver artifacts in compiler layer"
```

### Task 7: 在 tf / inductor / 普通场景注入 stable include/lib/version

**Files:**
- Modify: `compiler/graph/optimize/autofuse/compiler/python/compile_adapter.py`
- Modify: `compiler/graph/optimize/autofuse/compiler/python/ascendc_compile.py`
- Modify: `compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen.cpp`
- Test: 三场景 compile 输入均包含 stable solver 路径

- [ ] **Step 1: compile_adapter.py 增加 stable solver 参数透传**

```python
parser.add_argument('--stable_solver_include_dir', default='', type=str)
parser.add_argument('--stable_solver_lib', default='', type=str)
parser.add_argument('--stable_version', default='', type=str)
```

- [ ] **Step 2: ascendc_compile.py host 编译与链接注入 stable include/lib**

```python
if args.stable_solver_include_dir:
    compile_command.extend(["-I", args.stable_solver_include_dir])
if args.stable_solver_lib:
    link_command.append(args.stable_solver_lib)
```

- [ ] **Step 3: asc_codegen_compile.py / ascbc_kernel_compile.py 在 tf 路径透传 stable 参数**

```python
extra_compile_args.extend(["--stable_solver_include_dir", stable_include_dir])
extra_compile_args.extend(["--stable_solver_lib", stable_lib_path])
extra_compile_args.extend(["--stable_version", stable_version])
```

- [ ] **Step 4: codegen.cpp 在最终 cache key 中追加 stable_version**

```cpp
result.extra_cache_key_suffix = stable_version;
```

- [ ] **Step 5: 验证三场景 compile 输入**

Run:
- 普通 ATT JIT 一次
- tf 一次
- inductor 一次

Expected:
- include_dirs 含 stable solver include
- link 输入含 stable solver `.a`
- cache key 含 `stable_version`

- [ ] **Step 6: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/compiler/python/compile_adapter.py \
  compiler/graph/optimize/autofuse/compiler/python/ascendc_compile.py \
  compiler/graph/optimize/autofuse/compiler/python/asc_codegen_compile.py \
  compiler/graph/optimize/autofuse/compiler/python/ascbc_kernel_compile.py \
  compiler/graph/optimize/autofuse/codegen/codegen.cpp
git commit -m "feat: inject ATT stable solver inputs into tf and inductor compile paths"
```

### Task 8: 端到端验证与回归检查

**Files:**
- Modify: none (verification only)
- Test: 普通/inductor/tf + 并发 + 性能

- [ ] **Step 1: 验证首次构建路径**

Run: 触发一个全新的 `stable_version`
Expected:
- 生成 `cache_dir/common_src/<stable_version>/solver/`
- 产出 `.a`
- 写 `stable.ready`

- [ ] **Step 2: 验证第二个算子复用 stable**

Run: 同一版本下再触发另一个算子编译
Expected:
- 不再重新编译 stable solver
- 直接复用现有 `.a`

- [ ] **Step 3: 验证多进程并发**

Run: 两个进程并发请求同一 `stable_version`
Expected:
- 只有一个真正 build stable
- 另一个等待 ready

- [ ] **Step 4: 验证 inductor/tf/普通场景**

Run:
- 普通 ATT JIT 路径
- inductor 路径
- tf 路径

Expected:
- 均可成功编译
- inductor 仅合并 nonstable
- stable 目录保持统一

- [ ] **Step 5: 验证执行性能不回退**

Run: 对已有 round_055 / 当前 ATT 用例执行基准或回归
Expected:
- solver stable 化后执行性能不回退
- 编译时第二个算子开始有复用收益

- [ ] **Step 6: Commit**

```bash
git add -u
git commit -m "test: verify ATT stable solver split phase 1"
```

# ATT solver stable 化第一阶段 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 ATT 生成的 TilingFunc 中 solver 相关 stable 内容拆出为公共静态库 `libatt_tiling_solver_stable.a`，由上层调用者负责落盘、编译与跨进程复用，同时保持 ATT 当前 nonstable 文件输出协议不变。

**Architecture:** ATT 第一阶段改为显式返回 `stable_solver_files` 与 `nonstable_files` 两份源码 map；Codegen/Compile 上层将 stable solver 文件落盘到 `cache_dir/common_src/<stable_version>/solver/`，通过文件锁和 ready/failed 状态管理跨进程复用，再把 stable include/lib 注入普通、inductor、tf 三类 compile 输入。inductor 仅对 `nonstable_files` 执行 `CombineTilings`，stable 路径与 tf/普通场景统一。

**Tech Stack:** C++17、ATT generator、autofuse codegen、现有 compile 工具链、文件锁（flock/fcntl）、git worktree

---

## 文件职责与改动范围

### 新增文件
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h` — 定义 stable 构建上下文与产物信息结构。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.h` — 声明 stable meta 文件读写接口。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp` — 实现 stable.meta.json 的写入/读取。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h` — 声明 solver stable 文件生成器。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp` — 从 ATT solver 模板生成 `tiling_solver_types.h`、`tiling_solver_class.h`、`tiling_solver_func.cpp`。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h` — 声明 stable solver 产物管理接口。
- `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp` — 负责 version 目录、文件锁、临时目录原子落盘、`.a` 编译与 ready/failed 状态。

### 修改文件
- `compiler/graph/optimize/autofuse/att/CMakeLists.txt` — 编译 stable 生成器能力源文件。
- `compiler/graph/optimize/autofuse/att/gen_tiling_impl.h` — 暴露 stable split 结果结构或相关接口声明。
- `compiler/graph/optimize/autofuse/att/gen_tiling_impl.cpp` — ATT 侧返回显式双 map：`stable_solver_files` / `nonstable_files`。
- `compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.h` — 扩展生成配置，支持 nonstable 引用 stable solver 头。
- `compiler/graph/optimize/autofuse/att/generator/tiling_code_generator.cpp` — 停止重复生成 solver 主算法实现，只在 nonstable 文件中 include stable solver 头。
- `compiler/graph/optimize/autofuse/codegen/codegen.h` — 若需要，扩展 codegen 结果结构以承载 stable/nonstable 双 map 或 compile 输入附加字段。
- `compiler/graph/optimize/autofuse/codegen/codegen.cpp` — inductor 仅对 `nonstable_files` 执行 `CombineTilings`，并把 stable include/lib/version 注入 compile 输入。
- `compiler/graph/optimize/autofuse/codegen/codegen_tiling.h` — 若需要，声明新的 stable split 生成接口。
- `compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp` — 实现/接线 stable split 生成、inductor nonstable 合并与稳定产物路径注入。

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
- 多进程锁与 `stable.ready` / `stable.failed` 行为。
- 普通 / inductor / tf 三场景 compile 输入是否正确注入 stable include/lib。
- inductor 仅合并 nonstable，stable 不参与 `CombineTilings`。

---

### Task 1: 新增 stable 基础结构与 CMake 接线

**Files:**
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.h`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h`
- Create: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp`
- Modify: `compiler/graph/optimize/autofuse/att/CMakeLists.txt`
- Test: `ninja ge_ir_proto -v`（或当前工程最小可编目标）

- [ ] **Step 1: 写一个最小可编接口清单（头文件内容先占位但不留 TODO）**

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

struct StableArtifactInfo {
  bool ready = false;
  std::string version;
  std::string root_dir;
  std::string include_dir;
  std::string lib_path;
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

```cpp
// compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h
#ifndef COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_ARTIFACT_MANAGER_H_
#define COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_ARTIFACT_MANAGER_H_

#include <map>
#include <string>

#include "compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h"
#include "graph/status.h"

namespace ge::autofuse::att {

class StableArtifactManager {
 public:
  Status EnsureSolverStableReady(const StableCodegenContext &ctx,
                                 const std::map<std::string, std::string> &stable_solver_files,
                                 StableArtifactInfo &artifact) const;
};

}  // namespace ge::autofuse::att

#endif
```

- [ ] **Step 2: 先写最小实现，保证新增文件能进编译**

```cpp
// compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp
#include "compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.h"

namespace ge::autofuse::att {

Status WriteStableManifest(const StableCodegenContext &, const StableArtifactInfo &,
                           const std::map<std::string, std::string> &) {
  return SUCCESS;
}

Status ReadStableManifest(const std::string &, StableArtifactInfo &) {
  return SUCCESS;
}

}  // namespace ge::autofuse::att
```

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

```cpp
// compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp
#include "compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h"

namespace ge::autofuse::att {

Status StableArtifactManager::EnsureSolverStableReady(const StableCodegenContext &,
                                                      const std::map<std::string, std::string> &,
                                                      StableArtifactInfo &artifact) const {
  artifact = {};
  return SUCCESS;
}

}  // namespace ge::autofuse::att
```

- [ ] **Step 3: 在 `att/CMakeLists.txt` 接线新增源文件**

```cmake
# add these source files into the existing ATT target source list
compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp
compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp
```

- [ ] **Step 4: 编译验证新增模块不破坏工程**

Run: `ninja ge_ir_proto -v`
Expected: 编译通过；若该目标不覆盖 ATT，则运行当前工程中最小可编目标，要求新增文件无编译错误。

- [ ] **Step 5: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/att/CMakeLists.txt \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_codegen_context.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp
git commit -m "feat: add ATT stable solver scaffolding"
```

### Task 2: 实现 stable version 与目录布局规则

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h`
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp`
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.h`
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp`
- Test: 手工运行相关 helper 的 UT/最小驱动（若无 UT 则通过日志与目录结果验证）

- [ ] **Step 1: 定义路径 helper 与 version 计算接口**

```cpp
// in stable_artifact_manager.h
class StableArtifactManager {
 public:
  Status EnsureSolverStableReady(const StableCodegenContext &ctx,
                                 const std::map<std::string, std::string> &stable_solver_files,
                                 StableArtifactInfo &artifact) const;

 private:
  std::string BuildStableSolverVersion(const StableCodegenContext &ctx) const;
  std::string GetCommonSrcRoot(const StableCodegenContext &ctx) const;
  std::string GetStableSolverRoot(const StableCodegenContext &ctx) const;
  std::string GetStableSolverTmpRoot(const StableCodegenContext &ctx, int pid) const;
  std::string GetBuildLockFile(const std::string &solver_root) const;
  std::string GetReadyFile(const std::string &solver_root) const;
  std::string GetFailedFile(const std::string &solver_root) const;
  std::string GetManifestFile(const std::string &solver_root) const;
};
```

- [ ] **Step 2: 实现固定白名单 version 计算**

```cpp
std::string StableArtifactManager::BuildStableSolverVersion(const StableCodegenContext &ctx) const {
  std::string digest = ctx.compiler_id + "|" + ctx.abi_tag + "|" + ctx.compile_flags_digest;
  digest += "|stable_solver_codegen";
  digest += "|stable_manifest";
  digest += "|stable_artifact_manager";
  digest += "|axes_reorder_solver_code";
  return std::to_string(std::hash<std::string>{}(digest));
}
```

- [ ] **Step 3: 实现目录规则，固定落到 `cache_dir/common_src/<stable_version>/solver/`**

```cpp
std::string StableArtifactManager::GetCommonSrcRoot(const StableCodegenContext &ctx) const {
  return ctx.cache_dir + "/common_src";
}

std::string StableArtifactManager::GetStableSolverRoot(const StableCodegenContext &ctx) const {
  return GetCommonSrcRoot(ctx) + "/" + ctx.stable_version + "/solver";
}

std::string StableArtifactManager::GetStableSolverTmpRoot(const StableCodegenContext &ctx, int pid) const {
  return GetCommonSrcRoot(ctx) + "/" + ctx.stable_version + "/solver.tmp." + std::to_string(pid);
}
```

- [ ] **Step 4: 实现 manifest 基本写入字段**

```cpp
Status WriteStableManifest(const StableCodegenContext &ctx, const StableArtifactInfo &artifact,
                           const std::map<std::string, std::string> &stable_solver_files) {
  std::ofstream out(artifact.root_dir + "/state/stable.meta.json");
  out << "{\n";
  out << "  \"version\": \"" << artifact.version << "\",\n";
  out << "  \"compiler_id\": \"" << ctx.compiler_id << "\",\n";
  out << "  \"abi_tag\": \"" << ctx.abi_tag << "\",\n";
  out << "  \"compile_flags_digest\": \"" << ctx.compile_flags_digest << "\",\n";
  out << "  \"stable_solver_file_count\": " << stable_solver_files.size() << "\n";
  out << "}\n";
  return out.good() ? SUCCESS : FAILED;
}
```

- [ ] **Step 5: 验证路径与 version 结果稳定**

Run: 通过最小调用链打印或日志输出 `stable_version`、`common_src`、`solver root`
Expected:
- 同样输入多次输出完全一致
- 输出路径包含 `cache_dir/common_src/<stable_version>/solver`

- [ ] **Step 6: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_manifest.cpp
git commit -m "feat: add ATT stable solver version and layout rules"
```

### Task 3: 生成 ATT 显式双 map 结果结构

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

### Task 4: 生成 solver stable 文件内容

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp`
- Test: 对照 `round_055`/设计文档检查 stable solver 文件文本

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

- [ ] **Step 2: 生成 `include/tiling_solver_class.h` 内容**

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

- [ ] **Step 4: 校验 stable 头自包含约束**

Run: 检查 `tiling_solver_class.h` / `tiling_solver_types.h` 不 include 当前算子的 nonstable 文件
Expected:
- 只依赖 stable 头
- 不 include `tiling_func_common.h` / `tiling_data.h`

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/generator/stable/stable_solver_codegen.cpp
git commit -m "feat: generate ATT stable solver source files"
```

### Task 5: 上层落盘 stable solver 文件并编译 `.a`

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h`
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp`
- Test: 生成 `cache_dir/common_src/<stable_version>/solver/lib/libatt_tiling_solver_stable.a`

- [ ] **Step 1: 写 stable_solver_files 到临时目录**

```cpp
Status WriteStableSolverFiles(const std::string &tmp_root,
                              const std::map<std::string, std::string> &stable_solver_files) {
  for (const auto &[relative_path, content] : stable_solver_files) {
    const std::string full_path = tmp_root + "/" + relative_path;
    // create parent dirs, then write file
  }
  return SUCCESS;
}
```

- [ ] **Step 2: 复用现有 compile 工具链编译 `.a`**

```cpp
Status CompileStableSolverLibrary(const StableCodegenContext &ctx,
                                  const std::string &solver_root,
                                  std::string &lib_path) {
  lib_path = solver_root + "/lib/libatt_tiling_solver_stable.a";
  // invoke existing compile pipeline/toolchain instead of hand-written g++/ar
  return SUCCESS;
}
```

- [ ] **Step 3: 用 `solver.tmp.<pid>` 临时目录 + 原子 rename**

```cpp
const std::string tmp_root = GetStableSolverTmpRoot(ctx, getpid());
const std::string final_root = GetStableSolverRoot(ctx);
GE_CHK_STATUS_RET(WriteStableSolverFiles(tmp_root, stable_solver_files), ...);
GE_CHK_STATUS_RET(CompileStableSolverLibrary(ctx, tmp_root, lib_path), ...);
// rename tmp_root -> final_root
```

- [ ] **Step 4: 仅在成功后写 `stable.ready`，失败写 `stable.failed`**

```cpp
if (build_success) {
  // write manifest
  // write ready
} else {
  // write failed
}
```

- [ ] **Step 5: 验证最终产物存在**

Run: `ls cache_dir/common_src/<stable_version>/solver/lib/libatt_tiling_solver_stable.a`
Expected: 文件存在且大小非 0

- [ ] **Step 6: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.h \
  compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp
git commit -m "feat: build ATT stable solver library in common_src"
```

### Task 6: 加入多进程锁与 failed/version 约束

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp`
- Test: 两个进程并发验证

- [ ] **Step 1: 实现 `build.lock` 获取与释放**

```cpp
Status AcquireBuildLock(const std::string &lock_file, int &fd) {
  fd = open(lock_file.c_str(), O_CREAT | O_RDWR, 0644);
  if (fd < 0) {
    return FAILED;
  }
  return (flock(fd, LOCK_EX) == 0) ? SUCCESS : FAILED;
}
```

- [ ] **Step 2: 等待者只检查 `stable.ready` / `stable.failed`**

```cpp
Status WaitUntilReadyOrFailed(const std::string &ready_file, const std::string &failed_file) {
  while (true) {
    if (access(ready_file.c_str(), F_OK) == 0) {
      return SUCCESS;
    }
    if (access(failed_file.c_str(), F_OK) == 0) {
      return FAILED;
    }
    usleep(100000);
  }
}
```

- [ ] **Step 3: `stable.failed` 仅在 `stable_version` 变化后重试**

```cpp
if (failed_exists && existing_failed_version == ctx.stable_version) {
  return FAILED;
}
```

- [ ] **Step 4: 验证双进程只有一个真正 build**

Run: 启动两个并发进程同时请求同一 `stable_version`
Expected:
- 只有一个进程执行 stable 编译
- 另一个进程等待 ready 后复用

- [ ] **Step 5: Commit**

```bash
git add compiler/graph/optimize/autofuse/att/generator/stable/stable_artifact_manager.cpp
git commit -m "feat: add cross-process ATT stable solver build lock"
```

### Task 7: nonstable 生成结果改为引用 stable solver 头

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

### Task 8: 在 Codegen/Compile 上层注入 stable include/lib/version

**Files:**
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen.h`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen.cpp`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen_tiling.h`
- Modify: `compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp`
- Test: 普通 / tf / inductor 场景 compile 输入均包含 stable solver 路径

- [ ] **Step 1: 在 codegen 层接收 ATT 显式双 map 结果**

```cpp
struct StableSplitTilingResult {
  std::map<std::string, std::string> stable_solver_files;
  std::map<std::string, std::string> nonstable_files;
};
```

- [ ] **Step 2: 普通 / tf 场景直接消费 `nonstable_files`，并注入 stable include/lib**

```cpp
inputs.include_dirs.push_back(cache_dir + "/common_src/" + stable_version + "/solver/include");
inputs.static_libs.push_back(cache_dir + "/common_src/" + stable_version + "/solver/lib/libatt_tiling_solver_stable.a");
inputs.cache_key_suffix += stable_version;
```

- [ ] **Step 3: inductor 场景只对 `nonstable_files` 执行 `CombineTilings`**

```cpp
auto combined_nonstable = CombineTilings(nonstable_files);
inputs.source_files = {combined_nonstable.entry_file};
inputs.entry_source = combined_nonstable.entry_file;
inputs.include_dirs.push_back(stable_include_dir);
inputs.static_libs.push_back(stable_lib_path);
inputs.cache_key_suffix += stable_version;
```

- [ ] **Step 4: 验证 inductor 不合并 stable 文件**

Run: 打印或断言 inductor 路径的输入
Expected:
- `CombineTilings` 的输入仅来自 `nonstable_files`
- stable solver 文件仍位于 `cache_dir/common_src/<stable_version>/solver/`

- [ ] **Step 5: 验证三场景 compile 输入**

Run:
- 普通 ATT JIT 一次
- tf 一次
- inductor 一次

Expected:
- include_dirs 含 stable solver include
- static_libs 含 stable solver `.a`
- cache key 含 `stable_version`

- [ ] **Step 6: Commit**

```bash
git add \
  compiler/graph/optimize/autofuse/codegen/codegen.h \
  compiler/graph/optimize/autofuse/codegen/codegen.cpp \
  compiler/graph/optimize/autofuse/codegen/codegen_tiling.h \
  compiler/graph/optimize/autofuse/codegen/codegen_tiling.cpp
git commit -m "feat: inject ATT stable solver artifacts into compile inputs"
```

### Task 9: 端到端验证与回归检查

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

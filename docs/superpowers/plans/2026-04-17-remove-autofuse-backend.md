# Remove Autofuse Backend from GE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 删除 ge 仓中已迁移到 graph-autofusion 仓的 autofuse 后端相关代码，保证保留在 ge 仓的 autofuse 前端代码能正常编译通过，依赖从 CANN 包引入。

**Architecture:** 两阶段：(1) 执行删除；(2) 修改 CMakeLists.txt 适配依赖路径，然后尝试编译验证。所有改动须经用户确认后才执行，不得擅自提交。

**Tech Stack:** C++17, CMake, CANN Toolkit (cann-9.0.0)

---

## 精确删除清单（已与用户逐轮确认）

### 判定依据
- 只删除已迁移到 graph-autofusion 仓、且 ge 仓保留的前端代码（can_fuse/、lowering/、pattern_fusion/、autofuser.cpp、autofuse_optimize.cc、utils/）**没有直接引用**的文件/目录。
- 经过完整的反向依赖分析（grep 所有保留代码的 #include），确认以下删除范围。

---

### A. `compiler/graph/optimize/autofuse/` 下整目录删除

| 目录/文件 | 理由 |
|-----------|------|
| `ascendc/` | 完整迁出，无保留代码依赖 |
| `ascir/` | 完整迁出，无保留代码依赖 |
| `att/` | 完整迁出；保留代码通过 `base/base_types.h` 等引用的内容后续由 CANN 包提供 |
| `codegen/` | 完整迁出，无保留代码依赖 |
| `compiler/` | 完整迁出，无保留代码依赖 |
| `examples/` | 完整迁出，无保留代码依赖 |
| `optimize/` | 完整迁出，无保留代码依赖 |
| `v35/` | 完整迁出，无保留代码依赖 |
| `blacklist.txt` | 完整迁出，无保留代码依赖 |

### B. `compiler/graph/optimize/autofuse/common/` 下精确删除

**整目录删除**（无保留代码直接引用）：
- `common/autofuse_config/`
- `common/CMakeLists.txt`

**单文件删除**（无保留代码直接引用）：
- `common/ascgen_log.h`
- `common/ascgraph_info_complete.cpp`
- `common/ascgraph_info_complete.h`
- `common/code_printer.cpp`
- `common/code_printer.h`
- `common/common_utils.cpp`
- `common/common_utils.h`
- `common/platform_context.cpp`（实现在 `inc/common/platform_context.h` 中声明，.cpp 可随后端删除）
- `common/schedule_result.h`

**保留**：
- `common/atrace/`（整子目录，用户明确说明需要保留）

### C. `autofuse/autofuse/post_process/` 下精确删除

**删除**（已迁出，无保留代码依赖）：
- `post_process/asc_backend_post_processor.cpp`
- `post_process/asc_backend_post_processor.h`
- `post_process/pass/asc_graph_pass.cpp`
- `post_process/pass/asc_graph_pass.h`
- `post_process/pass/broadcast_backward_pass.cpp`
- `post_process/pass/broadcast_backward_pass.h`
- `post_process/pass/cse_pass.cpp`
- `post_process/pass/cse_pass.h`
- `post_process/pass/cube_fixpip_pass.cpp`
- `post_process/pass/cube_fixpip_pass.h`
- `post_process/pass/cyclic_external_lift_pass.cpp`
- `post_process/pass/cyclic_external_lift_pass.h`
- `post_process/scheduler_adapter/`（整目录）

**保留**：
- `post_process/post_process_util.h`

### D. ascendc_ir 相关

- `graph_metadef/graph/ascendc_ir/`（整目录删除）
- `inc/graph_metadef/graph/ascendc_ir/`（整目录删除）

---

### 保留不动的目录/文件（确认）

| 路径 | 理由 |
|------|------|
| `autofuse/CMakeLists.txt` | 保留并修改内容，此目录下还有代码要编译 |
| `autofuse/cmake/` | 根 CMakeLists.txt 引用了 cmake/third_party/scripts/modules/ |
| `autofuse/inc/` | 保留代码引用 inc/ 下多个头文件（autofuse_frames.h、scope_tracing_recorder.h 等）|
| `autofuse/common/atrace/` | 用户明确说明需要保留 |
| `autofuse/autofuse/can_fuse/` | ge 仓独有前端代码 |
| `autofuse/autofuse/lowering/` | ge 仓独有前端代码 |
| `autofuse/autofuse/pattern_fusion/` | ge 仓独有前端代码 |
| `autofuse/autofuse/utils/` | 保留代码（can_fuse 等）大量引用 |
| `autofuse/autofuse/autofuser.cpp/.h` | ge 仓独有前端代码 |
| `autofuse/autofuse/CMakeLists.txt` | 保留 |
| `autofuse/autofuse/post_process/post_process_util.h` | 保留 |
| `autofuse/autofuse_optimize.h` | 前端接口 |
| `autofuse/autofuse_optimize.cc` | 前端实现 |

---

### 需要修改的文件

- `compiler/graph/optimize/autofuse/CMakeLists.txt`：删除后端编译相关目标（aihac_codegen、aihac_autofusion 的构建），保留前端代码编译部分，调整 include 路径（att/ 删除后需从 CANN 包找）
- `compiler/CMakeLists.txt`：删除 `add_subdirectory(graph/optimize/autofuse)`（BUILD_METADEF 块），确认 `aihac_autofusion` 链接来自 CANN 包

---

## 执行约束

- 所有改动须经用户确认后才执行，不得擅自提交
- 删除前逐项核对路径，确认无误后执行

---

### Task 1: 执行删除

**Files:** 按上述清单逐项删除

- [ ] **Step 1: 删除 A 类整目录（autofuse/ 根下）**

```bash
GE_AF=/home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/compiler/graph/optimize/autofuse
rm -rf $GE_AF/ascendc $GE_AF/ascir $GE_AF/att $GE_AF/codegen \
       $GE_AF/compiler $GE_AF/examples $GE_AF/optimize $GE_AF/v35 \
       $GE_AF/blacklist.txt
```

- [ ] **Step 2: 删除 B 类 common/ 下文件**

```bash
GE_AF=/home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/compiler/graph/optimize/autofuse
rm -rf $GE_AF/common/autofuse_config $GE_AF/common/CMakeLists.txt
rm -f  $GE_AF/common/ascgen_log.h \
       $GE_AF/common/ascgraph_info_complete.cpp $GE_AF/common/ascgraph_info_complete.h \
       $GE_AF/common/code_printer.cpp $GE_AF/common/code_printer.h \
       $GE_AF/common/common_utils.cpp $GE_AF/common/common_utils.h \
       $GE_AF/common/platform_context.cpp \
       $GE_AF/common/schedule_result.h
```

- [ ] **Step 3: 删除 C 类 post_process/ 下文件**

```bash
GE_AF=/home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/compiler/graph/optimize/autofuse
rm -f  $GE_AF/autofuse/post_process/asc_backend_post_processor.cpp \
       $GE_AF/autofuse/post_process/asc_backend_post_processor.h \
       $GE_AF/autofuse/post_process/pass/asc_graph_pass.cpp \
       $GE_AF/autofuse/post_process/pass/asc_graph_pass.h \
       $GE_AF/autofuse/post_process/pass/broadcast_backward_pass.cpp \
       $GE_AF/autofuse/post_process/pass/broadcast_backward_pass.h \
       $GE_AF/autofuse/post_process/pass/cse_pass.cpp \
       $GE_AF/autofuse/post_process/pass/cse_pass.h \
       $GE_AF/autofuse/post_process/pass/cube_fixpip_pass.cpp \
       $GE_AF/autofuse/post_process/pass/cube_fixpip_pass.h \
       $GE_AF/autofuse/post_process/pass/cyclic_external_lift_pass.cpp \
       $GE_AF/autofuse/post_process/pass/cyclic_external_lift_pass.h
rm -rf $GE_AF/autofuse/post_process/scheduler_adapter
```

- [ ] **Step 4: 删除 D 类 ascendc_ir 目录**

```bash
rm -rf /home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/graph_metadef/graph/ascendc_ir
rm -rf /home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/inc/graph_metadef/graph/ascendc_ir
```

- [ ] **Step 5: 确认删除结果**

```bash
# 确认保留的目录结构完整
ls /home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/compiler/graph/optimize/autofuse/
ls /home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/compiler/graph/optimize/autofuse/common/
ls /home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge/compiler/graph/optimize/autofuse/autofuse/post_process/
```

- [ ] **Step 6: 生成删除结果审阅包给用户确认**

列出已删除目录/文件清单及保留结构，等待用户确认后进入 Task 2。

---

### Task 2: 修改 CMakeLists.txt

**Files:**
- Modify: `compiler/graph/optimize/autofuse/CMakeLists.txt`
- Modify: `compiler/CMakeLists.txt`

- [ ] **Step 1: 分析 autofuse/CMakeLists.txt 当前内容，确认需要删除/修改的部分**

Read: `compiler/graph/optimize/autofuse/CMakeLists.txt`（已在之前分析中读取）

需要删除/修改：
- `add_subdirectory(ascendc/ascir/att/codegen/common/...)` 等后端子目录
- `include_directories(${CODE_ROOT_DIR}/att)` 等指向已删除目录的路径
- `add_library(aihac_codegen ...)` 及其 `target_link_libraries`（后端 so 构建）
- `add_subdirectory(autofuse)` 中与后端相关的 install 目标

- [ ] **Step 2: 修改 autofuse/CMakeLists.txt**

按 Step 1 分析结果修改，生成 diff 给用户审阅。

- [ ] **Step 3: 修改 compiler/CMakeLists.txt**

删除：
```cmake
if (BUILD_METADEF)
    add_subdirectory(graph/optimize/autofuse)
endif()
```
确认 `aihac_autofusion` 链接目标来自 CANN 包（`${ASCEND_ROOT}/lib64` 或 `x86_64-linux/lib64`）。

- [ ] **Step 4: 生成 CMake 修改审阅包给用户确认**

---

### Task 3: 编译验证

- [ ] **Step 1: 尝试编译**

```bash
cd /home/xingzhixiong/TSPD_CODE/qiancang/ge2graphAutofusion/ge
bash build.sh --ge_compiler 2>&1 | head -150
```

- [ ] **Step 2: 处理编译错误**

若失败，定位首个阻塞错误，判断是否在预期范围（att/ 头文件缺失、common/ 文件缺失等从 CANN 包找），整理给用户确认后再修复。

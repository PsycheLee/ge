# Portable Add Custom Op 到 OM 产物 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `examples/custom_op/portable_add_custom` 下完成“自定义算子构建（so+kernel bin）→ C++ IR 导出 `single_add.air` → ATC 固定 `Ascend910B1` 转 `single_add.om`”的端到端闭环。

**Architecture:** 以 `triton_add_custom` 为参考，复用 GE 自定义算子注册与安装模式，新增 `portable_add_custom` 独立目录承载 kernel 与 opapi 交付件。IR 侧使用单独 C++ 程序调用 `Graph::SaveToFile("single_add.air")` 固化离线模型输入。最终通过 `atc --soc_version=Ascend910B1` 生成 OM，并通过产物检查与日志校验完成验收。

**Tech Stack:** C++17、CMake、Ascend CANN（ascendcl/lowering）、Python3（kernel 生成脚本）、ATC CLI、Bash

---

### Task 1: 搭建 portable_add_custom 工程骨架与统一脚本入口

**Files:**
- Create: `examples/custom_op/portable_add_custom/CMakeLists.txt`
- Create: `examples/custom_op/portable_add_custom/run.sh`
- Create: `examples/custom_op/portable_add_custom/build_atc.sh`
- Create: `examples/custom_op/portable_add_custom/README.md`
- Create: `examples/custom_op/portable_add_custom/src/custom_op.cpp`
- Create: `examples/custom_op/portable_add_custom/add_custom_kernel/add_custom_kernel.py`
- Create: `examples/custom_op/portable_add_custom/ir/demo.cc`
- Test: `examples/custom_op/portable_add_custom/run.sh`（脚手架可执行性检查）

- [ ] **Step 1: 创建目录与基础文件（空壳）**

```bash
mkdir -p examples/custom_op/portable_add_custom/{src,add_custom_kernel,ir,build,output}
touch examples/custom_op/portable_add_custom/{CMakeLists.txt,run.sh,build_atc.sh,README.md}
touch examples/custom_op/portable_add_custom/src/custom_op.cpp
touch examples/custom_op/portable_add_custom/add_custom_kernel/add_custom_kernel.py
touch examples/custom_op/portable_add_custom/ir/demo.cc
```

- [ ] **Step 2: 写入 run.sh 主流程脚本（串联三步主线）**

```bash
#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
OUT_DIR="${ROOT_DIR}/output"

mkdir -p "${BUILD_DIR}" "${OUT_DIR}"

echo "[1/3] Build custom op deliverables"
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${BUILD_DIR}" -j"$(nproc)"
cmake --install "${BUILD_DIR}"

echo "[2/3] Build AIR exporter and dump single_add.air"
g++ -std=c++17 "${ROOT_DIR}/ir/demo.cc" -o "${OUT_DIR}/dump_air" \
  -I"${ASCEND_HOME_PATH}/include" -L"${ASCEND_HOME_PATH}/lib64" -lgraph
"${OUT_DIR}/dump_air"

echo "[3/3] Convert AIR to OM"
bash "${ROOT_DIR}/build_atc.sh"
```

- [ ] **Step 3: 写入 build_atc.sh（固定 soc_version）**

```bash
#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${ROOT_DIR}/output"

atc \
  --mode=0 \
  --framework=1 \
  --model="${OUT_DIR}/single_add.air" \
  --output="${OUT_DIR}/single_add" \
  --soc_version=Ascend910B1

echo "[ATC] Generated ${OUT_DIR}/single_add.om"
```

---

### Task 2: 实现自定义算子 so + kernel bin 生成链路

**Files:**
- Modify: `examples/custom_op/portable_add_custom/CMakeLists.txt`
- Modify: `examples/custom_op/portable_add_custom/src/custom_op.cpp`
- Modify: `examples/custom_op/portable_add_custom/add_custom_kernel/add_custom_kernel.py`
- Create: `examples/custom_op/portable_add_custom/gen_npu_supported_ops_json.sh`

- [ ] **Step 1: 实现 CMake 产物（libcust_opapi.so + npu_supported_ops.json）**
- [ ] **Step 2: 实现 custom_op.cpp（注册 AddCustom）**
- [ ] **Step 3: 实现 add_custom_kernel.py，输出 kernel bin 到 output/kernel/**
- [ ] **Step 4: 执行第 1 阶段并验证产物存在**

---

### Task 3: 实现 C++ IR 构图并导出 `single_add.air`

**Files:**
- Modify: `examples/custom_op/portable_add_custom/ir/demo.cc`
- Modify: `examples/custom_op/portable_add_custom/run.sh`

- [ ] **Step 1: 按用户给定模式实现 demo.cc（Graph::SaveToFile）**
- [ ] **Step 2: 编译并执行 AIR 导出程序，生成 output/single_add.air**
- [ ] **Step 3: 在 run.sh 中固化 AIR 产物检查**

---

### Task 4: 用 ATC 固定 Ascend910B1 转换 OM

**Files:**
- Modify: `examples/custom_op/portable_add_custom/build_atc.sh`
- Modify: `examples/custom_op/portable_add_custom/README.md`

- [ ] **Step 1: 完整化 ATC 命令与参数检查**
- [ ] **Step 2: 校验 output/single_add.om 生成**
- [ ] **Step 3: README 补充固定 SOC 说明与执行示例**

---

### Task 5: 端到端验证与收尾

**Files:**
- Modify: `examples/custom_op/portable_add_custom/run.sh`
- Modify: `examples/custom_op/portable_add_custom/README.md`

- [ ] **Step 1: 执行端到端命令并检查 3 阶段日志**
- [ ] **Step 2: 验证关键产物**
- [ ] **Step 3: 更新 README 一键命令与环境变量说明**

---

### 验收标准（Done Definition）

- `examples/custom_op/portable_add_custom/output/libcust_opapi.so` 存在。
- `examples/custom_op/portable_add_custom/output/kernel/add_custom.bin` 存在。
- `examples/custom_op/portable_add_custom/output/single_add.air` 由 `Graph::SaveToFile("single_add.air")` 产生。
- `examples/custom_op/portable_add_custom/output/single_add.om` 由 `atc --soc_version=Ascend910B1` 产生。
- `run.sh` 一次执行可串联三步主线。

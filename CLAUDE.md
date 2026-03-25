# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**对话语言**：优先使用中文进行交流与回复。

## 项目定位

GE（Graph Engine）是面向昇腾的图编译器与执行器。整体链路是：
- 前端框架适配层（如 TorchAir / TF Adapter）或离线模型文件（ONNX/PB）
- 转换到 AscendIR
- GE Compiler 做图优化、算子编译、流与内存规划
- GE Executor 负责模型加载与执行（含下沉执行能力）

核心参考文档：`README.md`、`docs/build.md`、`docs/architecture.md`。

## 常用命令

### 环境与依赖

```bash
# 安装 Python 依赖（仓库根目录）
pip3 install -r requirements.txt

# 检查编译环境依赖（gcc/cmake/bash/python 等）
bash scripts/check_env.sh

# 使能 CANN 环境（按实际安装路径选择）
source /usr/local/Ascend/cann/set_env.sh
# 或
source ${install_path}/cann/set_env.sh
```

> `build.sh` 会检查 `ASCEND_HOME_PATH`；未配置会直接失败。

### 构建

```bash
# 默认构建 ge-compiler + ge-executor + dflow-executor
bash build.sh

# 仅构建单个子包
bash build.sh --ge_compiler
bash build.sh --ge_executor
bash build.sh --dflow

# Debug/ASAN/覆盖率构建
bash build.sh --build-type=Debug
bash build.sh --asan
bash build.sh --cov

# 查看所有构建参数
bash build.sh -h
```

### 测试（UT/ST）

```bash
# 全量 UT / ST
bash tests/run_test.sh --ut
bash tests/run_test.sh --st

# 运行单个测试域（推荐）
bash tests/run_test.sh --ut=ge_common
bash tests/run_test.sh --ut=parser
bash tests/run_test.sh --ut=dflow
bash tests/run_test.sh --st=ge
bash tests/run_test.sh --st=parser

# 生成覆盖率（输出到 cov/）
bash tests/run_test.sh -c --ut=ge

# 查看测试参数和可选 target
bash tests/run_test.sh -h
```

### 代码格式检查与格式化

```bash
# 检查格式（全量/改动/上一次提交）
bash scripts/format_source_code.sh -a
bash scripts/format_source_code.sh -c
bash scripts/format_source_code.sh -l

# 执行 clang-format（全量/改动/上一次提交）
bash scripts/check_clang_format.sh -a
bash scripts/check_clang_format.sh -c
bash scripts/check_clang_format.sh -l
```

### 最小开发闭环（Quick Start）

```bash
# 1. 环境检查
bash scripts/check_env.sh && source /usr/local/Ascend/cann/set_env.sh

# 2. 构建单模块（以 ge_compiler 为例）
bash build.sh --ge_compiler

# 3. 运行单域 UT（以 ge_common 为例）
bash tests/run_test.sh --ut=ge_common
```

## 架构与目录（Big Picture）

从 CMake 顶层与架构文档看，GE 的主干模块是：

- `compiler/`：GE Compiler 核心，负责图优化、融合、调度与编译产物生成。
- `runtime/`：GE Executor 执行侧能力，负责模型加载、执行控制、同步与运行时协同。
- `parser/`：前端模型/IR 解析入口（如 ONNX/PB 等）并转为 AscendIR。
- `graph_metadef/`：图元数据与相关定义（Graph/Node/Tensor 等基础结构支撑）。
- `api/`：对外 API 与接口封装层。
- `dflow/`：DataFlow 执行相关能力（异构/串接执行场景）。
- `tests/`：UT/ST 入口与测试构建脚本（统一通过 `tests/run_test.sh` 驱动）。

顶层 `CMakeLists.txt` 会统一编排 `base/api/runtime/compiler/parser/dflow`，并按开关选择 UT/ST 或分组件构建路径。

## 开发时应优先遵循的事实

- 构建与测试脚本是事实来源：优先查看 `build.sh -h` 与 `tests/run_test.sh -h`。
- 文档与脚本联动：`docs/build.md` 明确要求环境检查与依赖版本，`scripts/check_env.sh` 与其约束保持同步。
- 如存在 `.cursor/rules/`、`.cursorrules`、`.github/copilot-instructions.md` 等 AI 辅助配置文件，以其为准；否则默认以仓库文档和脚本为准。
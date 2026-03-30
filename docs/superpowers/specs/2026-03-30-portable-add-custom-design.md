# Portable Add Custom Demo Design

## 1. 背景与目标

在 `feature/custom-op-serializable-support` 基础上新增 demo：`examples/custom_op/portable_add_custom/`，用于演示“支持自定义算子离线编译”的最小闭环。

本次仅覆盖 IR 构图路径（C++），先跑通流程；PyTorch 构图导出 `.air` 作为后续增强项。

### 目标闭环
1. 编译自定义算子，生成 `libcust_opapi.so` 与 kernel bin 相关产物。
2. 通过 C++ IR 构图生成包含自定义算子的 `.air` 文件。
3. 使用 `atc` 将 `.air` 转换为 `.om` 文件（默认 `Ascend910B1`）。

## 2. 范围与非目标

### 范围
- 新增目录与脚本，构成一键式 3 阶段流水线。
- 复用 Add 类最小算子语义，降低调试复杂度。
- 明确每阶段输入/输出文件契约。

### 非目标
- 不在本次提供 PyTorch 导出 `.air` 路径。
- 不扩展复杂网络结构（仅最小单算子图）。
- 不以运行时性能/数值对齐为验收重点（本次验收聚焦离线工艺链路产物完整性）。

## 3. 目录设计

目标目录：`examples/custom_op/portable_add_custom/`

```text
portable_add_custom/
├── README.md
├── run.sh
├── kernel/
│   ├── CMakeLists.txt
│   ├── add_custom.asc
│   ├── custom_op.cpp
│   └── build_kernel.sh
├── ir/
│   ├── CMakeLists.txt
│   ├── main.cpp
│   └── build_air.sh
└── atc/
    └── build_om.sh
```

说明：
- `kernel/` 负责编译自定义算子入图库与 kernel 相关产物。
- `ir/` 负责 C++ IR 最小图构建并导出 `portable_add.air`。
- `atc/` 负责 `.air -> .om` 转换。
- `run.sh` 负责串行执行与统一报错出口。

## 4. 三阶段流程设计

### 4.1 Step1：自定义算子编译
执行 `kernel/build_kernel.sh`：
- 使用 CMake + CANN 工具链编译 `custom_op.cpp` 与 `add_custom.asc`。
- 生成 `libcust_opapi.so`。
- 由工具链生成 kernel bin 及配套元数据（文件名不做固定假设）。

### 4.2 Step2：C++ IR 构图导出 `.air`
执行 `ir/build_air.sh`：
- 编译 `ir/main.cpp`。
- 构建最小图：`Input(x), Input(y) -> AddCustom -> Output(z)`。
- 固定最小规格（例如 fp16 + 简单 shape）并导出 `portable_add.air`。

### 4.3 Step3：ATC 转 `.om`
执行 `atc/build_om.sh`：
- 读取 Step2 的 `.air`。
- 使用 `atc` 进行离线转换。
- 默认参数：`--soc_version=Ascend910B1`。
- 传入 custom op 相关路径（指向 Step1 产物目录）。

## 5. 文件契约（I/O）

统一输出根目录：`portable_add_custom/build_out/`

- Step1 输出：
  - `build_out/op/libcust_opapi.so`
  - `build_out/op/kernel/`（目录，包含 kernel bin 相关产物）
- Step2 输出：
  - `build_out/model/portable_add.air`
- Step3 输出：
  - `build_out/model/portable_add.om`

约束：
- Step2 依赖 Step1。
- Step3 依赖 Step1 与 Step2。

## 6. 错误处理与可诊断性

`run.sh` 采用：
- `set -euo pipefail`
- 三阶段 banner 输出：`[1/3] ...` / `[2/3] ...` / `[3/3] ...`

阶段失败提示：
- Step1：提示检查 CANN 环境与编译依赖。
- Step2：提示检查 custom op 路径导出（如 `ASCEND_CUSTOM_OPP_PATH`）与 IR 构图依赖。
- Step3：提示检查 `atc` 可用性、`--soc_version` 与 custom op 相关参数。

## 7. 验收标准（DoD）

判定本 demo 完成的最小条件：
1. `build_out/op/libcust_opapi.so` 存在。
2. `build_out/op/kernel/` 存在且非空（目录级判定 kernel bin 产物已生成）。
3. `build_out/model/portable_add.air` 与 `build_out/model/portable_add.om` 均存在。

## 8. 用户运行路径（README 核心指引）

1. 准备环境（source CANN 环境）。
2. 进入 `portable_add_custom/`。
3. 执行 `bash run.sh`。
4. 检查 `build_out/` 产物并看到成功提示。

## 9. 后续演进（本次不实现）

- 增加 PyTorch 构图并导出 `.air` 的并行方案。
- 增加更丰富算子规格（shape/dtype）与可配置参数。
- 增加 CI 样例回归入口。

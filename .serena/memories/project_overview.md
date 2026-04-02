# GE 项目概览

## 项目目的
GE（Graph Engine）是 CANN 生态中面向昇腾 AI 处理器的图编译器与图执行器，核心目标是：
- 将前端框架/模型文件统一转换为 AscendIR
- 对图进行编译优化（图优化、融合、流规划、内存规划）
- 生成并执行可部署的模型产物（OM）

支持两类典型场景：
- 在线场景：作为 PyTorch / TensorFlow 后端（通过适配层）
- 离线场景：通过 atc 对 ONNX/PB 等模型进行编译

## 技术栈
- 主要语言：C++（核心编译器/执行器）、C（部分 runtime/API）、Python（工具与绑定）
- 构建系统：CMake + Bash 脚本（根目录 `build.sh`）
- 测试框架：UT/ST 脚本化执行（`tests/run_test.sh`），含 coverage 支持
- 依赖与环境：CANN Toolkit（必需），CANN ops（样例运行可选），Python 依赖见 `requirements.txt`

## 代码仓主要结构
- `api/`：ACL/ATC/session/Python 等公共接口
- `base/`：基础组件与通用能力
- `compiler/`：GE Compiler（图编译与优化）
- `runtime/`：GE Executor（图执行）
- `parser/`：ONNX/PB/Caffe/MindSpore 等前端模型解析
- `graph_metadef/`：图元数据与相关定义
- `dflow/`：DataFlow 执行器与相关能力
- `tests/`：UT/ST/benchmark 等测试
- `examples/`：ACL、ES、自定义算子、融合 pass 等样例
- `docs/`：构建、架构、开发与参考文档
- `scripts/`：开发工具链脚本（env/update/format/build/test/cov/docs/clean）

## 关键事实
- 代码规范以 Google 开源规范为基准（见 `CONTRIBUTING.md`）。
- 根目录存在 `.clang-format`，可用于统一代码格式。
- 算子定义不在本仓维护，GE 主要承担图编译与执行职责。
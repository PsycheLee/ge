# GE Pass Python化 V1 方案（用户易用版）

## 概要

- 不强制用户先把 pass 打成 whl，也不把 `entry_points` 作为唯一路径。
- V1 改为双轨模式：开发态支持“路径/模块直传”，发布态支持“pip 包 + entry_points”。
- Python pass 仍复用现有 GE pass 执行框架与 `ge.es` 构图能力，不新增第二套运行机制。
- 当前仓直接产出 `ge_py` 主 wheel 和 `cp39-cp312` 多版本 pybind 子 wheel；无匹配版本时走 fallback codegen。
- `examples/fusion_pass` 下现有 9 个示例全部提供 Python 对照版。

## 关键实现

- 新增通用 Python bridge `.so`，继续走 GE 现有 `custom_fusion_passes` 的 `dlopen` 链路。
- bridge 进入 Python 后统一调用 `ge.pass.bootstrap.load_pass_plugins()`，再把 Python pass 动态注册进现有 `PassRegistry`。
- `ge.pass.bootstrap` 的发现优先级固定为：
- 1. 显式传入的路径列表 `py_pass_path`
- 2. 显式传入的模块列表 `py_pass_module`
- 3. 已安装插件包的 `entry_points(group="ge.pass.plugins")`
- 4. 环境变量 `ASCEND_GE_PY_PASS_PATH` 兜底
- 用户开发态只需要写普通 `.py` 文件或普通 Python package，然后通过路径或模块名告诉 GE/ATC；不需要先做 whl。
- 用户发布态如果希望团队分发、环境固化、自动发现，再选择把 pass 做成独立 pip 包并声明 `entry_points`。
- `entry_points` 继续保留，但从“强制要求”降为“产品化分发能力”。

## 公共接口与用户接入

- 新增 Python 包 `ge.pass`，提供：
- `FusionBasePass`
- `PatternFusionPass`
- `DecomposePass`
- `register_fusion_pass`
- `register_decompose_pass`
- `PassStage`
- `PassContext`
- `MatchResult`
- 方法接口默认采用 Python 风格，同时兼容 C++ sample 风格别名：
- `run` / `Run`
- `patterns` / `Patterns`
- `meet_requirements` / `MeetRequirements`
- `replacement` / `Replacement`
- 新增统一发现入口：
- `ge.pass.bootstrap.load_pass_plugins(py_pass_path=None, py_pass_module=None)`
- `ge.pass.bootstrap.get_registered_passes()`
- 为后续 Python ATC 入口预留统一参数名：
- CLI：`--py_pass_path`、`--py_pass_module`
- C++/GE option：`ge.py_pass_path`、`ge.py_pass_module`
- Python API：对应 `pass_paths`、`pass_modules` 参数
- 用户包如果走发布态，entry point group 固定为 `ge.pass.plugins`；模块 import 后通过装饰器完成注册。

## `ge.graph` / `ge.es` 补齐

- 不新做 Python ES，直接复用已有 `ge.es.GraphBuilder`。
- 补齐 Python pass 编写所需 wrapper：
- `Graph` borrowed/non-owning 句柄模式
- `Node.get_input_desc`
- `Node.update_input_desc`
- `Node.update_output_desc`
- `Node.get_input_const_tensor` 或等价接口
- `TensorDesc`
- `Shape`
- `MatchResult` 的命中节点和 captured tensor 访问
- 为覆盖 decompose sample，一并补齐：
- `GeUtils.InferShape`
- `GeUtils.CheckNodeSupportOnAicore`

## 测试与验收

- 9 个 sample 的 Python 对照版全部跑通。
- 开发态路径直传模式可用，不要求用户先打包。
- 模块名直传模式可用。
- `entry_points` 自动发现模式可用。
- 环境变量兜底模式可用。
- `cp39-cp312` 子 wheel 选择正确。
- 无匹配版本时 fallback codegen 可用；失败时只禁用 Python pass，不影响 C++ pass。
- 单个 Python pass 的导入异常、注册异常、执行异常都能隔离。
- 后续 Python ATC 入口能直接复用 `bootstrap`，无需再做第二套发现逻辑。

## 代码量预估

- GE bridge 与动态注册：`1000-1400` 行 C++
- pybind/native trampoline：`1100-1600` 行 C++
- `ge.pass` 包、bootstrap、双轨发现逻辑：`1000-1500` 行 Python
- `ge.graph`/`ge.es` wrapper 补齐：`1000-1500` 行
- 构建、打包、版本选择、fallback：`500-800` 行
- 9 个 sample、测试、文档：`1800-2600` 行

- 核心实现代码：`4200-6200` 行
- 含 sample、测试、文档、打包：`6500-9400` 行

## 默认约束

- 正式开发仓：`/home/gengc/code/open_source/tmp`
- 当前仓直接构建主 wheel 与多版本子 wheel
- V1 不强制用户打包 whl
- V1 默认推荐用户开发态通过 `--py_pass_path` / `--py_pass_module` 接入
- `entry_points` 作为发布态和团队共享的推荐方式保留
- 未来 Python ATC 入口与当前 C++ GE 入口复用同一套 `ge.pass.bootstrap` 协议


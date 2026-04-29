# Python 样例使用指导（MoveReluBeforeConcat）

本目录提供 `graph_base_pass/2_move_relu_before_concat_pass` 的 **纯 Python** 版本示例，逻辑与 C++ 版本一致：

- 扫描 `ConcatV2 -> Relu` 结构
- 构造 replacement 子图（将 Relu 前移到 Concat 的每个输入上）
- 使用 `SubgraphBoundary` + `SubgraphRewriter.replace()` 做子图替换

## 前置条件

- 已 source CANN 环境（`source ${ASCEND_PATH}/set_env.sh`）
- Python 环境可导入 ES API（通常来自 run 包/ops 包）：
  - `ge.es.math.ConcatV2`
  - `ge.es.nn.Relu`（若环境中没有该符号，请确认 ES Python API 安装完整）
- 已构建并安装/可导入 GE Python 包（包含 `ge.passes._ge_pass_native` 新增的 GraphRewriter 绑定）

## 使用方式

1. 通过环境变量让 GE 在编译期加载该 Python pass：

```bash
export ASCEND_GE_PY_PASS_PATH=$PWD/python/src/python_move_relu_before_concat_pass.py
```

2. 按上层 README 的方式运行 ATC 或在线推理脚本（本 pass 注册在 `BeforeInferShape` 阶段）。\n

## 预期现象

日志中会出现类似打印：

```text
PythonMoveReluBeforeConcatPass
Replacement of PythonMoveReluBeforeConcatPass succeeded
```


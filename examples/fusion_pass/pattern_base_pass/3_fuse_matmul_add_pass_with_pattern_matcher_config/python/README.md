# Python Pass[v1]

## 功能描述

本目录提供 [src/python_fuse_matmul_add_pass.py](./src/python_fuse_matmul_add_pass.py)，
演示如何使用纯 Python 编写 `PatternFusionPass`，并复现 C++ `MatmulAddFusionPass` 的匹配配置行为：

- 在构造函数中启用：
  - `PatternMatcherConfigBuilder().enable_const_value_match()`
  - `PatternMatcherConfigBuilder().enable_ir_attr_match()`
- `Patterns` 定义 `MatMul(x, y, transpose_x1=False, transpose_x2=False) + Add(Const)` 拓扑。
- `Replacement` 定义 `GEMM(x, y, Const, alpha=1, beta=1)`。
- 注册阶段为 `PassStage.BEFORE_INFER_SHAPE`。

该 sample 对应 [C++ 版本样例](../cpp/src/fuse_matmul_add_pass.cpp)，
使用方式是：

- Python pass 文件通过 `ASCEND_GE_PY_PASS_PATH` 被 GE 编译流程发现
- 数据准备、ATC 离线编译、在线推理步骤继续复用 [C++ 版本 README](../cpp/README.md) 中已有流程

## 环境要求

- 临时要求：**run 包编译时使用的 Python 版本，需要与执行 sample 的 Python 版本保持一致**
- CANN 软件包安装请参考 [环境准备](../../../../../docs/build.md#1-环境准备)
- 环境变量设置请参考 [C++ 版本 README 的程序编译](../cpp/README.md#section6645633456813)
- 已安装图编译流程相关 Python 依赖：`attrs`、`decorator`、`sympy`、`numpy`、`psutil`、`scipy`

run 包已包含 GE Python 运行时所需的 `ge_py` wheel，本节不需要再单独安装 `ge_py-*.whl`。

## 使用方式

1. 设置 Python pass 插件路径：

```bash
export ASCEND_GE_PY_PASS_PATH=$PWD/python/src/python_fuse_matmul_add_pass.py
```

2. 复用 [README](../cpp/README.md) 中的模型生成、ATC 或在线推理步骤执行编译。

3. 说明：

- 该 sample 不是独立执行脚本，直接运行 `python python/src/python_fuse_matmul_add_pass.py` 不会触发 pass 执行
- 预期输出会在 GE 编译流程真正加载该 Python pass 后打印

## 预期日志

在匹配与替换发生时，日志中会出现类似输出：

```text
Define pattern for MatmulAddFusionPass in matcher config sample
Define replacement for MatmulAddFusionPass in matcher config sample
```

对于 `es_forward_2.py` 与 `es_forward_3.py` 这类故意构造的未命中场景，通常仅看到 pattern 定义日志而不会进入 replacement。

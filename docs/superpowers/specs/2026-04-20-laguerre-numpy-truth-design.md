# Laguerre Numpy Truth Design

## Goal

提供一个独立的 Python 脚本，用 `numpy` 生成 `laguerre_polynomial_l` 的高精度真值，并支持和 PyTorch 输出、AscendC 输出做逐元素误差对比，用于定位当前精度问题。

## Scope

本设计只覆盖离线真值与对比脚本，不改 GE/AscendC 算法实现，不接入现有 C++ UT，也不依赖 `scipy`。

## Approach

脚本拆成两个层次：

1. `laguerre_polynomial_l_numpy(x, n, compute_dtype=np.float64, output_dtype=None)`
   - 输入 `numpy.ndarray` 或可转成数组的输入
   - 使用 Laguerre 递推生成真值
   - 默认内部用 `float64` 计算，必要时可切到 `float32`
   - 返回与输入形状一致的结果

2. `compare_laguerre_truth.py`
   - 命令行接收 `n` 和 `x`
   - 支持直接通过命令行传入一组 `x`
   - 支持从 `.npy`、文本文件读取 `x`
   - 可选读取 PyTorch 结果文件和 AscendC 结果文件
   - 输出 numpy 真值、各实现与真值的 `abs err` / `rel err`，以及最大误差位置

## Numerical Rules

真值函数遵循当前实现语义：

- `n < 0` 返回全 0
- `n == 0` 返回全 1
- `n == 1` 返回 `1 - x`
- `n > 1` 使用递推：

`L_0(x) = 1`

`L_1(x) = 1 - x`

`L_{k+1}(x) = ((2k + 1 - x) * L_k(x) - k * L_{k-1}(x)) / (k + 1)`

内部递推默认使用 `numpy.float64`，目标是提供比当前 `float32` AscendC 路径更稳定的参考值。为了观察数值漂移，脚本允许输出 `float32` 结果做并排比较。

## Input And Output

### Inputs

- `--n`：Laguerre 阶数，整数
- `--x`：命令行直接给出的标量或向量输入
- `--x-file`：从文件读取输入，支持 `.npy` 或纯文本
- `--torch-file`：可选，读取 PyTorch 结果
- `--ascendc-file`：可选，读取 AscendC 结果
- `--dtype`：输入解析类型，默认 `float32`
- `--compute-dtype`：真值内部计算类型，默认 `float64`

### Outputs

- 打印输入 `x`
- 打印 numpy 真值
- 如果提供对比文件，打印：
  - 对比数组
  - 每个元素的绝对误差
  - 每个元素的相对误差
  - 最大误差值及其索引

## Error Handling

- 缺少 `--n` 或 `x` 输入时直接报错退出
- 文件路径不存在或格式不支持时明确报错
- 对比数组元素个数与 `x` 不一致时直接报错
- 相对误差分母使用 `max(abs(truth), eps)`，避免除零导致的误导

## File Placement

脚本放在仓库内独立目录，避免和现有 C++ UT 混在一起。默认放在：

`tests/autofuse/v35/tools/compare_laguerre_truth.py`

如果后续需要，也可以再抽成公共数值排查工具，但本轮不做额外抽象。

## Verification

脚本实现后至少验证以下场景：

1. `n = -1` 常量零分支
2. `n = 0` 常量一分支
3. `n = 1` 线性分支
4. `n = 4` 与现有 UT 输入对齐
5. 同一组输入下比较 `float64` 真值与 `float32` 真值差异
6. 使用一份模拟 PyTorch / AscendC 输出，确认误差统计打印正确

## Non-Goals

- 不把真值逻辑嵌回 C++ UT
- 不引入 `scipy`、`boost` 等额外 Python 运行时依赖
- 不自动调用真实 PyTorch/AscendC 推理流程；本轮只负责真值与结果对比

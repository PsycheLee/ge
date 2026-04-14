# 自定义算子入图样例

本目录提供自定义算子入图相关样例，覆盖不同构图入口、算子编成语言和模型下沉链路。

## 样例总览

| 样例 | 场景 | 构图入口 | 算子编成语言 | 编译方式 | 模型下沉能力 | 链接 |
| --- | --- | --- | --- | --- | --- | --- |
| `ascendc_add_custom` | Ascend C 算子通过 GE 入图 | PyTorch + TorchAir | Ascend C | 预编译/直接调用 | 不涉及 | [README](./ascendc_add_custom/README.md) |
| `compilable_add_custom` | Ascend C 算子通过 GE 入图并生成 om离线模型 | GE构图 + ATC离线编译 | Ascend C | 即时编译 | 支持模型下沉到 om离线模型 | [README](./compilable_add_custom/README.md) |
| `triton_add_custom` | Triton 算子通过 GE 入图 | TensorFlow         | Triton | 预编译为 `npubin` | 不涉及 | [README](./triton_add_custom/README.md) |

## 如何选择样例

- 想看 `PyTorch/TorchAir + Ascend C` 的入图方式，参考 `ascendc_add_custom`
- 想看 `GE构图 + ATC离线编译 + om离线模型` 链路中的 Ascend C 自定义算子，参考 `compilable_add_custom`
- 想看 `TensorFlow + Triton` 的入图方式，参考 `triton_add_custom`

## 推荐阅读顺序

1. 先根据样例总览确定最接近当前需求的 sample。
2. 优先阅读 sample README 中的样例概述、前置依赖、快速运行、结果校验。
3. 再阅读关键文件说明和附录，理解实现细节和调测方法。

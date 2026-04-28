# Python 样例使用指导（ModifyConvDataFormat）

本目录提供 `graph_base_pass/3_modify_conv_data_format_pass` 的 **纯 Python** 版本示例，逻辑与 C++ 版本一致：

- 找到 `data_format == \"NCHW\"` 的 `Conv2D/Conv2DV2`（示例按 C++ 逻辑可扩展）\n
- 将其 `data_format` 修改为 `NHWC`\n
- 在该 Conv 后做 BFS，尝试删除一对 `Transpose`（perm 分别为 `[0,2,3,1]` 与 `[0,3,1,2]`）并重连边\n

## 前置条件

- 已 source CANN 环境（`source ${ASCEND_PATH}/set_env.sh`）\n
- 已构建并安装/可导入 GE Python 包\n

## 使用方式

```bash
export ASCEND_GE_PY_PASS_PATH=$PWD/python/src/python_modify_conv_data_format_pass.py
```

然后按上层 README 的方式运行 ATC 或在线推理脚本（本 pass 注册在 `BeforeInferShape` 阶段）。\n


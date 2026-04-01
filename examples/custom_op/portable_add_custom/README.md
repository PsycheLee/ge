# portable_add_custom（离线编译最小 demo）

这是一个用于自定义算子离线编译链路的最小 demo，覆盖：

1. 生成自定义算子交付件（`libcust_opapi.so`）
2. 生成 kernel 编译产物并记录清单（`output/kernel/kernel_artifacts.txt`）
3. C++ IR 导出 `.air`
4. `atc` 将 `.air` 转 `.om`
5. 加载 `.om` 并通过 ACL 执行，校验输出结果

## 目录结构

```text
portable_add_custom
├── CMakeLists.txt
├── README.md
├── run.sh
├── build_atc.sh
├── src
│   ├── custom_op.cpp
│   ├── sample_portable_add_custom_om.cpp
│   └── acl.json
├── add_custom_kernel
│   └── add_custom_kernel.py
└── ir
    └── demo.cc
```

## 前置依赖

- 已正确安装并配置 CANN 环境（`source .../set_env.sh`）
- `cmake`、`g++`、`python3` 可用
- `atc` 命令可用
- Python 环境具备 `torch`、`torch_npu`、`triton-ascend`

## 一键执行

```bash
bash run.sh
```

执行顺序：

1. CMake 编译 `libcust_opapi.so` 与 IR 导出程序
2. 执行 Triton 编译链路，生成 `output/kernel/` 下真实产物
3. 生成 AIR（`output/single_add.air`）
4. 调用 ATC（固定 `soc_version=Ascend910B1`）生成 `output/single_add.om`
5. 执行 `portable_add_demo_om`，加载 `single_add.om` 并校验输出（期望 `output = input + input`）

## 按步骤执行（参数化）

`run.sh` 支持按需执行某些步骤；可单独执行，也可组合执行（按固定顺序：编译算子 -> 生成 AIR -> 转换 OM -> 推理）。

```bash
# 只运行自定义算子编译（cust_opapi + kernel）
bash run.sh --compile-custom-op

# 只运行 AIR 生成
bash run.sh --gen-air

# 只运行 OM 转换
bash run.sh --convert-om

# 只编译 OM 运行 demo 二进制（不执行推理）
bash run.sh --build-om-demo

# 只运行 OM 推理（可指定模型与 acl.json）
bash run.sh --run-om --model output/single_add.om --acl-config src/acl.json

# 组合执行：编译算子 + 生成 AIR + 转换 OM（不做推理）
bash run.sh --compile-custom-op --gen-air --convert-om

# 跳过 kernel 重新编译，复用 output/kernel 下已有产物
bash run.sh --compile-custom-op --skip-kernel-build
```

查看完整参数说明：

```bash
bash run.sh --help
```

## 手动分步命令

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
python3 add_custom_kernel/add_custom_kernel.py
( cd output && ../build/portable_add_demo_ir )
bash build_atc.sh
( cd build && ./portable_add_demo_om ../output/single_add.om ../src/acl.json )
```

## kernel 产物说明

- `add_custom_kernel.py` 不再生成占位文件；会实际调用 Triton 编译。
- 产物文件名不做硬编码，最终以 `output/kernel/kernel_artifacts.txt` 为准。
- 若环境缺失（如 `torch_npu`/`triton-ascend` 不可用），脚本会直接失败并给出提示。

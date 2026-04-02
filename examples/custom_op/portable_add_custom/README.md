# portable_add_custom（cross 适配版）

该 demo 展示了离线编译场景下的双产物流程：

1. host 侧注册库：`libcust_opapi.so`
2. target 侧打包库：`custom_opp/op_proto/lib/<host_env_os>/<host_env_cpu>/libPortableAddCustomOp_target.so`

其中 `PortableAddCustomOp` 为 demo 专用自定义算子类型，AIR 图中显式使用该类型。

## 目录结构

```text
portable_add_custom
├── CMakeLists.txt
├── README.md
├── run.sh
├── build_atc.sh
├── scripts
│   └── package_custom_opp.sh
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

- 已正确安装并配置 CANN（`source .../set_env.sh`）
- `cmake`、`g++`、`python3`、`atc`
- Python 环境具备 `torch`、`torch_npu`、`triton-ascend`

## Docker 约束

本 demo 的编译与运行应在 Docker 容器中执行（参考 `build-ge-in-docker` 约束），不要在宿主机直接构建。

示例（在仓库根目录执行）：

```bash
docker run --rm \
  -v /path/to/ge:/workspace/ge \
  -v ge-cann-9-0-0-aarch64:/usr/local/Ascend \
  -w /workspace/ge/examples/custom_op/portable_add_custom \
  ge-dev:ubuntu22.04 \
  bash -lc 'source /usr/local/Ascend/cann/set_env.sh && PORTABLE_ADD_SKIP_KERNEL_BUILD=1 bash run.sh --compile-custom-op --gen-air --convert-om'
```

## 关键产物

执行 `bash run.sh --compile-custom-op` 后会生成：

- `output/libcust_opapi.so`
- `output/custom_opp/libcust_opapi.so`
- `output/custom_opp/op_proto/lib/<os>/<cpu>/libPortableAddCustomOp_target.so`

## 使用方式

### 1) same-arch 快速流程

```bash
bash run.sh --compile-custom-op --gen-air --convert-om
```

默认会使用：

- `PORTABLE_ADD_HOST_ENV_OS=linux`
- `PORTABLE_ADD_HOST_ENV_CPU=x86_64`
- `PORTABLE_ADD_TARGET_SO=output/libcust_opapi.so`

### 2) cross 流程（指定 target so）

```bash
PORTABLE_ADD_HOST_ENV_OS=linux \
PORTABLE_ADD_HOST_ENV_CPU=aarch64 \
PORTABLE_ADD_TARGET_SO=/abs/path/to/aarch64/libcust_opapi.so \
bash run.sh --compile-custom-op --gen-air --convert-om
```

上述命令会把 `PORTABLE_ADD_TARGET_SO` 打包到：
`output/custom_opp/op_proto/lib/linux/aarch64/libPortableAddCustomOp_target.so`。

### 3) 运行 OM（可选）

```bash
bash run.sh --build-om-demo --run-om
```

## 常用参数

- `PORTABLE_ADD_HOST_ENV_OS`：传给 `atc --host_env_os`
- `PORTABLE_ADD_HOST_ENV_CPU`：传给 `atc --host_env_cpu`
- `PORTABLE_ADD_TARGET_SO`：target 架构 so 路径
- `PORTABLE_ADD_SKIP_KERNEL_BUILD=1`：跳过 kernel 重编译

`run.sh --help` 可查看完整步骤参数。

## 排障

1. so 架构检查：
```bash
file /abs/path/to/libcust_opapi.so
readelf -h /abs/path/to/libcust_opapi.so | grep Machine
```
2. 检查 ATC 是否收到目标环境参数：
```bash
rg -n "ge.host_env_(os|cpu)" output/atc_conversion.log
```
3. 检查 `custom_opp` 打包路径是否命中：
```bash
find output/custom_opp -maxdepth 6 -type f | sort
```
4. `ASCEND_CUSTOM_OPP_PATH` 应指向 `output/custom_opp`，而不是 `output/`。
5. 同目录下若存在多个包含同一 op_type 的 so 文件，GE 会按歧义处理并报错，请保持唯一命名。
6. 若 ATC 日志出现 `ModuleNotFoundError`（常见为 `decorator/sympy/scipy/attr`，错误码 `EC0010`），说明容器 Python 依赖不完整。可在容器内先补齐后重试：
```bash
python3 -m pip install --user decorator sympy scipy attrs cloudpickle psutil pyyaml networkx
```

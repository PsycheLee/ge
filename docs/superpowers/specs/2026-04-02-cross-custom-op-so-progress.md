# Cross Custom Op SO 适配进展（2026-04-02）

## 1. 背景

目标：修复交叉编译场景中 custom op so 误选编译机架构的问题，并将 `portable_add_custom` demo 适配为 host/target 双产物打包流程。

硬性约束：所有编译与运行操作在 Docker 内完成（已按 `build-ge-in-docker` 执行）。

## 2. 已完成提交

1. `dce207a8` test: add red cases for cross-compile custom op so selection
2. `abc2d70c` feat: enforce target-env custom op so selection in cross compile
3. `79d29e8a` test: cover same-arch compatibility for custom op so selection
4. `476bd900` feat: adapt portable_add_custom for cross-target custom opp packaging
5. `5b1238eb` docs: update python dependency troubleshooting for atc in docker

## 3. 业务代码侧改动摘要

- 文件：`base/common/model/ge_root_model.h/.cc`
- 关键点：
  - 增加 target host env 解析与 cross 判定逻辑。
  - cross 模式下禁用 `dladdr` 快路径，强制走 `FindCustomOpSoFromEnvPath`。
  - `FindCustomOpSoFromEnvPath` 从“首命中”改为“唯一命中”，多命中报错。
  - 新增 so ELF 架构校验（`x86_64` / `aarch64`）。
  - `CheckAndSetCustomOpSo` 统一通过 `ResolvePortableOpSoPath`。

## 4. demo 侧改动摘要

- 目录：`examples/custom_op/portable_add_custom`
- 关键点：
  - `custom_op.cpp`：注册类名改为 `PortableAddCustomOp`。
  - `ir/demo.cc`：图中显式使用 `Operator("custom_add", "PortableAddCustomOp")`。
  - 新增 `scripts/package_custom_opp.sh`：按 target os/cpu 打包到 `custom_opp/op_proto/lib/<os>/<cpu>/`。
  - `run.sh`：`--compile-custom-op` 后执行打包；支持 `PORTABLE_ADD_HOST_ENV_OS/CPU` 与 `PORTABLE_ADD_TARGET_SO`。
  - `build_atc.sh`：`ASCEND_CUSTOM_OPP_PATH` 指向 `output/custom_opp`；显式传 `--host_env_os/--host_env_cpu`。
  - `README.md`：补充 cross 用法、Docker 约束、ATC 依赖排障。

## 5. Docker 验证结论

### 5.1 UT 构建路径（现状阻塞）

命令（Docker）：

```bash
cmake --build build_ut --target ut_libge_distinct_load_utest -j8
```

结果：失败，首个错误为环境版本不匹配：

- `graph_metadef/register/op_tiling/op_tiling_py.cc:515`
- `OpImplFunctionsV2` 缺少 `IsNullableOutput`

证据日志：`ut_libge_distinct_load_utest.build.log`

### 5.2 demo 转 OM（已打通）

cross 参数验证命令（Docker）：

```bash
PORTABLE_ADD_HOST_ENV_OS=linux \
PORTABLE_ADD_HOST_ENV_CPU=aarch64 \
PORTABLE_ADD_TARGET_SO=output/libcust_opapi.so \
PORTABLE_ADD_SKIP_KERNEL_BUILD=1 \
bash run.sh --compile-custom-op --gen-air --convert-om
```

为通过 ATC Python 依赖初始化，容器内安装：

```bash
python3 -m pip install --user decorator sympy scipy attrs cloudpickle psutil pyyaml networkx
```

结果：

- `output/single_add.om` 生成成功。
- 日志确认 `ge.host_env_cpu=aarch64` 与 `ge.host_env_os=linux` 生效。
- `custom_opp/op_proto/lib/linux/aarch64/libPortableAddCustomOp_target.so` 存在。

## 6. 当前风险/限制

- UT 仍受当前容器 CANN/头文件版本组合影响，未完成目标 UT 二进制构建。
- demo 链路已验证通过到 `OM` 生成。

## 7. 建议的 PR 说明重点

- 本 PR 解决 cross compile custom op so 选择错误风险，并保持 same-arch 行为兼容。
- demo 更新提供可复现的 target so 打包路径与 host env 参数透传。
- Docker 下验证已覆盖：
  - target path 命中
  - host env 参数生效
  - OM 生成成功
- 现存 UT 阻塞为环境版本问题，与本 PR 逻辑改动无直接耦合。

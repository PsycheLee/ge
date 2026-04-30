# pyatc CLI 设计文档

## 1. 背景

ATC 是 GE 离线模型编译工具，现有入口为 `api/atc/atc` shell wrapper。该方式在新进程中启动 ATC，TBE 与自定义 Python pass 使用的 Python 解释器由 ATC 进程自行解析，与用户在终端中选择的 `python` 可能不一致。

本设计在随 CANN 分发的 `ge-py` 中增加 `ge.pyatc`，使用与 ATC 相同的命令行参数，在**当前进程**中进入原有 `ge::main_impl()` 主流程，使 TBE / Python pass 与用户选择的解释器一致。

## 2. 目标与范围

### 2.1 目标

- 提供等价 CLI 入口：`python -m ge.pyatc` 与 `pyatc`（console script）。
- ATC 参数、help、stdout / stderr、退出码与原生 ATC 行为一致；不在 Python 层做参数校验或独自维护 help 文案。
- 复用 `ge::main_impl()` 与 `atc_static`，不新增第二套 ATC 主流程。
- OM / OM2 / exeom 产物格式不变。

### 2.2 非目标

- 不在 Python 层重做 ATC 参数解析与编译逻辑。
- 不承诺单进程多次可重入调用、线程安全或并发调用。
- 不将 `main()` 作为稳定对外 Python API。
- 本阶段仅面向 Linux CANN 环境。

## 3. 用户体验

使用 CANN 环境前执行 `source <cann_install>/set_env.sh`（一般会配置 `PYTHONPATH`、`LD_LIBRARY_PATH` 等，使 `ge` 包与 `libpyatc_wrapper.so` 可被当前解释器加载）。之后：

```bash
python -m ge.pyatc <与 atc 相同的参数>
pyatc <与 atc 相同的参数>
```

- 命令行参数原样交给 ATC。
- `pyatc --help` 与 `atc --help` 输出一致。

## 4. 总体架构

- **薄入口**：Python 侧只做参数转发与调用约定适配；ATC 业务逻辑仍在 `main_impl` 与各既有模块中。
- **独立 `libpyatc_wrapper.so`**：链接 `atc_static`，经薄 C 封装进入 `ge::main_impl`；与 `libgraph_wrapper.so` 分离，避免 ATC 全局状态影响其他 ge-py 用法。

## 5. 兼容性

- 原 `atc` / `atc.bin` 与既有 ge-py API 行为不变。
- 旧版本 OM 在新版本下执行不受影响；`pyatc` 为新增入口，依赖新版本 ge-py wheel 中的 `libpyatc_wrapper.so` 与模块代码。

## 6. 验收标准

1. `python -m ge.pyatc --help` 与 `atc --help` 输出等价。
2. `pyatc --help`（随 wheel 安装的 console script）行为与模块入口一致。
3. 典型模型编译参数可透传并产出与 `atc` 一致的 OM。
4. 失败时进程退出码与 ATC 主流程一致。
5. TBE / 自定义 Python pass 路径优先使用当前进程解释器。

## 7. 设计文档检查结果

- 跨特性交叉影响：仅改变 ATC 启动入口，不修改 GE 在线执行、图拆分及其他与离线编译无关的路径。
- 关键特性约束：遵循既有 ATC 离线编译边界与模型产物约定。

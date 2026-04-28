# pyatc 解释器选择评审

## 评审问题

是否新增 `ge.pyatc` 模块，以及 `python -m ge.pyatc` 内部应该：

1. 用 `subprocess` 拉起 `atc.bin`
2. 用 `ctypes` / C API 在当前 Python 进程内调用 ATC/GE 编译入口

核心判断标准：用户是否能**显式控制 Python 版本**，避免通过 `PATH`、`python3-config`、`LD_LIBRARY_PATH` 等环境变量隐式影响 TBE 和 Python pass bridge 的解释器选择。

## 背景约束

- `Py_IsInitialized()` 只表示**当前进程**里的 Python 解释器状态。
- `subprocess + execve` 不会继承父 Python 进程的解释器状态，只继承环境变量等进程属性。
- 同一进程只允许存在一套 CPython minor version。
- 如果当前进程已有解释器，TBE 和 Python pass bridge 都必须复用它。
- `libge_python_pass_bridge.so` 与 `_ge_pass_native.so` 必须匹配当前进程内 Python minor version。

## 方案一：subprocess 拉起 atc.bin

```text
用户
  -> python -m ge.pyatc
      -> subprocess.Popen(["atc.bin", ...])
          -> execve("atc.bin", ...)

atc.bin 子进程
  -> 不继承父 Python 解释器状态
  -> TBE 先初始化 Python
      -> python3 -V / python -V
      -> python3-config --prefix
      -> dlopen(libpythonX.Y.so.1.0)
      -> Py_Initialize
  -> Python pass bridge 加载
      -> Py_IsInitialized() == 1
      -> 复用 TBE 解释器
```

特点：

- 外层 `python -m ge.pyatc` 的 Python 版本不等于 `atc.bin` 内部 Python 版本。
- `atc.bin` 内 Python 版本仍主要由 `PATH`、`python3-config`、`LD_LIBRARY_PATH` 等隐式环境决定。
- 适合作为兼容或隔离模式，但不适合作为“用户显式选择 Python 版本”的主方案。

## 方案二：ctypes / C API 同进程调用

```text
用户
  -> /path/to/python3.11 -m ge.pyatc
      -> 当前 Python 解释器已初始化
      -> ge.pyatc 读取 sys.version_info == 3.11
      -> 选择 cp311 bridge artifact set
      -> ctypes 加载 ATC/GE C API
      -> 调用编译入口

同一 Python 进程
  -> TBE 初始化
      -> dlsym(RTLD_DEFAULT, "Py_Initialize")
      -> Py_IsInitialized() == 1
      -> 复用当前 Python 解释器

同一 Python 进程
  -> Python pass bridge 加载
      -> Py_IsInitialized() == 1
      -> 复用当前 Python 解释器
      -> import ge.passes._bridge / _ge_pass_native
```

特点：

- 用户选择哪个 Python 运行 `ge.pyatc`，就显式选择了 TBE 和 Python pass bridge 使用的 Python 版本。
- 不依赖 `PATH` 中的 `python3` 去推导版本。
- TBE 和 Python pass bridge 都是解释器使用方，不负责 `Py_Finalize()`。
- 更适合后续 prebuilt / fallback codegen 的版本选择逻辑。

## 方案对比

| 对比项 | subprocess 拉起 atc.bin | ctypes / C API 同进程调用 |
|--------|--------------------------|----------------------------|
| Python 版本控制 | 隐式，受 `PATH` / `python3-config` / `LD_LIBRARY_PATH` 影响 | 显式，由运行 `ge.pyatc` 的 Python 决定 |
| 是否继承父 Python 解释器 | 否，`execve` 后不继承 | 是，本来就在同一 Python 进程 |
| TBE 行为 | 通常由 TBE 先找 libpython 并初始化 | 复用当前 Python 解释器 |
| Python pass bridge 行为 | 复用 TBE 初始化的解释器 | 复用当前 Python 解释器 |
| fallback 版本选择 | 不能使用 launcher 的 `sys.version_info`；需要在 `atc.bin` 进程内解释器确定后读取 `Py_GetVersion()` / `sys.version_info`，或在启动前模拟 `PATH` 选择逻辑（不推荐） | 直接使用当前进程 `sys.version_info` |
| 用户体验 | 用户以为选了 Python，但实际可能被 `PATH` 改写 | 用户选择明确，行为可解释 |
| 隔离性 | 好，子进程结束资源释放彻底 | 较弱，需要明确进程内生命周期 |
| 推荐用途 | 兼容/隔离/诊断后备 | 默认主方案 |

## 推荐结论

建议新增 `ge.pyatc` 模块，并默认采用 **ctypes / C API 同进程调用**。

推荐理由：

- 用户可以通过 `/path/to/python -m ge.pyatc` 显式选择 Python 版本。
- prebuilt / fallback artifact 选择可以直接基于当前进程 `sys.version_info`。
- TBE 和 Python pass bridge 都复用当前解释器，避免通过 `PATH` 隐式选择 libpython。
- 行为更容易解释，也更适合后续多 Python 版本 fallback/codegen 设计。

保留建议：

- 可保留 `subprocess` 后备模式，用于兼容现有 `atc.bin` 行为、问题定位或进程隔离。
- 但 `subprocess` 不应作为 `ge.pyatc` 的默认实现，也不应作为 Python 版本显式选择方案。

## 待评审确认

1. ATC/GE 是否可以提供稳定 C API 供 `ctypes` 调用。
2. `ge.pyatc.run()` 是否支持同一 Python 进程内多次串行调用。
3. `subprocess` 后备模式是否作为用户可见参数暴露。
4. `ctypes` 调用长耗时编译时是否需要释放 GIL。
5. TBE 侧是否需要补充日志，明确已有解释器时复用当前解释器，不进入 `PATH/python3-config` 推导。

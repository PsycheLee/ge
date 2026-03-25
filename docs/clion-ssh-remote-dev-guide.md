# CLion + SSH 远程开发 CANN GE 项目快速配置指南

本文档用于指导开发者在 **CLion + SSH 远程工具链** 场景下，快速完成 GE（Graph Engine）工程配置，并支持 `Debug` 与 `GCOV` 两类 CMake Profile。

## 1. 适用场景

- 本地使用 CLion（macOS/Linux/Windows）
- 编译在远端 Linux 机器执行（SSH Toolchain）
- CANN 安装在远端（例如 `/home/<USER>/Ascend/cann-9.0.0`）

---

## 2. 前置条件（远端）

请先在远端确认以下条件：

```bash
# CANN 核心路径（按实际安装路径）
ls -ld /home/<USER>/Ascend/cann-9.0.0
ls -ld /home/<USER>/Ascend/cann-9.0.0/third_party

# pybind11 所在 Python 环境检查
/home/<USER>/cann/bin/python3 -m pybind11 --cmakedir
```

若 `pybind11 --cmakedir` 失败，请先安装：

```bash
/home/<USER>/cann/bin/python3 -m pip install --user pybind11
```

如果 GCOV 模式提示找不到 GTest，可安装：

```bash
sudo apt-get update
sudo apt-get install -y libgtest-dev
```

---

## 3. CLion 远程 Toolchain 配置

在 CLion 中：

`Settings -> Build, Execution, Deployment -> Toolchains`

新增 SSH Toolchain，配置：

- **Host**: 远端机器
- **CMake**: `/usr/bin/cmake`
- **C Compiler**: `/usr/bin/cc`
- **C++ Compiler**: `/usr/bin/c++`
- **Debugger**: 按团队默认（如 `/usr/bin/gdb`）

> 建议先通过 Toolchain 页面自检，确保远端编译器和 CMake 可被 CLion 识别。

---

## 4. CMake Profile 推荐配置

在 CLion：

`Settings -> Build, Execution, Deployment -> CMake`

建议至少建立两个 Profile：`Debug`（日常开发）和 `GCOV`（覆盖率/测试模式）。

### 4.1 Debug Profile（推荐日常使用）

**CMake options**：

```cmake
-DCMAKE_BUILD_TYPE=Debug
-DBUILD_OPEN_PROJECT=True
-DENABLE_OPEN_SRC=True
-DASCEND_INSTALL_PATH=/home/<USER>/Ascend/cann-9.0.0
-DASCEND_3RD_LIB_PATH=/home/<USER>/Ascend/cann-9.0.0/third_party
-DHI_PYTHON=/home/<USER>/cann/bin/python3
-Dpybind11_DIR=/home/<USER>/cann/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
-DCMAKE_INSTALL_PREFIX=/tmp/<WORKDIR>/ge/output
```

### 4.2 GCOV Profile（保留覆盖率模式）

**CMake options**：

```cmake
-DCMAKE_BUILD_TYPE=GCOV
-DBUILD_OPEN_PROJECT=True
-DENABLE_OPEN_SRC=True
-DASCEND_INSTALL_PATH=/home/<USER>/Ascend/cann-9.0.0
-DASCEND_3RD_LIB_PATH=/home/<USER>/Ascend/cann-9.0.0/third_party
-DGTest_DIR=/usr/lib/x86_64-linux-gnu/cmake/GTest
-DHI_PYTHON=/home/<USER>/cann/bin/python3
-Dpybind11_DIR=/home/<USER>/cann/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
-DCMAKE_INSTALL_PREFIX=/tmp/<WORKDIR>/ge/output
```

> 说明：
> - `BUILD_OPEN_PROJECT/ENABLE_OPEN_SRC` 必须显式开启，否则部分 `TARGET_SYSTEM_NAME` 相关分支不会进入。
> - `GCOV` 模式会触发 `find_package(GTest CONFIG REQUIRED)`，建议显式传 `GTest_DIR`。
> - `HI_PYTHON` 必须指向安装了 `pybind11` 的解释器。

---

## 5. 首次配置建议流程

1. 新建 Profile 后，先清理旧构建目录（如 `cmake-build-debug` / `cmake-build-gcov`）
2. 点击 `Reload CMake Project`
3. 若失败，按“第 6 节常见问题”定位

---

## 6. 常见报错与处理

### 6.1 `Environment setup incomplete`

**现象**：顶层 `CMakeLists.txt` 报环境不完整。
**原因**：未传 `ASCEND_INSTALL_PATH` / `ASCEND_3RD_LIB_PATH`。
**处理**：在 CMake options 中显式加：

```cmake
-DASCEND_INSTALL_PATH=...
-DASCEND_3RD_LIB_PATH=...
```

### 6.2 `Unknown arguments specified`（`if(${TARGET_SYSTEM_NAME} STREQUAL ...)`）

**原因**：`TARGET_SYSTEM_NAME` 未被设置。
**处理**：确保开启：

```cmake
-DBUILD_OPEN_PROJECT=True
-DENABLE_OPEN_SRC=True
```

### 6.3 `Could NOT find protoc_grpc (missing: GRPC_CPP_PLUGIN_PROGRAM)`

**原因**：缺 `grpc_cpp_plugin`。
**处理**：
- 优先补齐 third_party：
  ```bash
  bash build_third_party.sh /home/<USER>/Ascend/cann-9.0.0/third_party 8 ""
  ```
- 或显式传：
  ```cmake
  -DGRPC_CPP_PLUGIN_PROGRAM=/path/to/grpc_cpp_plugin
  ```

### 6.4 `Could not find GTestConfig.cmake`（GCOV 常见）

**处理**：安装 `libgtest-dev` 并传 `GTest_DIR`。

### 6.5 `No module named pybind11` 或 `Could not find pybind11Config.cmake`

**处理**：
- 用目标解释器安装 pybind11
- 传 `HI_PYTHON` + `pybind11_DIR`

### 6.6 `Could NOT find c_base (missing: libc_base.a libc_json.a)`

**原因**：`CMAKE_INSTALL_PREFIX` 未指向有效输出目录，导致 `lib64/c` 下库不可见。
**处理**：显式设置：

```cmake
-DCMAKE_INSTALL_PREFIX=/tmp/<WORKDIR>/ge/output
```

---

## 7. 实操建议（团队推荐）

- 日常开发使用 `Debug` Profile
- 覆盖率/UT 相关用 `GCOV` Profile
- 不要在同一个 Profile 里频繁改 `CMAKE_BUILD_TYPE`
- 每次大幅改参数后，删除对应 build 目录再 Reload
- 同一参数不要重复传（例如重复 `-DCMAKE_BUILD_TYPE=...`）

---

## 8. 参考命令（远端）

```bash
# 检查关键路径
ls -ld /home/<USER>/Ascend/cann-9.0.0
ls -ld /home/<USER>/Ascend/cann-9.0.0/third_party

# 检查 pybind11 cmake 路径
/home/<USER>/cann/bin/python3 -m pybind11 --cmakedir

# 检查 grpc plugin
ls -l /home/<USER>/Ascend/cann-9.0.0/third_party/protoc_grpc/grpc_cpp_plugin
```

---

## 9. 一句话总结

CLion 远程开发 GE 的关键是：**把 `build.sh` 隐式依赖的环境变量与 CMake 开关，在 CLion Profile 里显式传全。**
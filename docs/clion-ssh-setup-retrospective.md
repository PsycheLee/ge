# CANN GE（CLion + SSH）远程开发环境搭建踩坑复盘

本文复盘一次完整的 CLion + SSH 远程开发环境搭建过程，重点记录：**报错现象 -> 日志分析 -> 根因定位 -> 修复动作 -> 再验证**，并通过多轮迭代最终完成环境打通。

## 1. 背景

目标是在本地 CLion 通过 SSH 远程工具链开发 GE（Graph Engine）项目，并保留：

- `Debug` 日常开发模式
- `GCOV` 覆盖率/测试模式

远端 CANN 安装路径示例：`/home/<USER>/Ascend/cann-9.0.0`

---

## 2. 开始前的依赖检查（本次实践第一步）

在进入 CLion 配置前，首先在远端执行了仓库提供的环境检查脚本：

```bash
bash scripts/check_env.sh
```

根据脚本输出对缺失项和版本不满足项逐一补齐，安装了 GE 所需依赖后再进入 IDE 配置阶段。这样做的收益是：

- 避免把“基础依赖缺失”误判为 CMake 参数问题
- 缩小后续报错范围，让日志分析更聚焦
- 提高后续 Configure 成功率

---

## 3. 迭代式排障方法

本次过程采用同一闭环反复收敛：

1. 读取首个关键报错
2. 对照仓库 CMake/脚本定位检查点
3. 做最小参数修复（优先不改源码）
4. 重新 Configure 验证
5. 进入下一层问题，继续循环

---

## 3. 踩坑明细

### 3.0 坑零：Ubuntu 24.04 下系统 Python 受限，引出“环境检查通过”与“IDE构建失败”的断层

**现象**

- Ubuntu 24.04 对系统 Python 的包安装存在限制策略（PEP 668 / externally-managed-environment）
- 直接在系统 Python 中安装 GE 所需依赖受阻

**过程与影响**

- 为了先通过 `bash scripts/check_env.sh` 的依赖检查，创建了独立 Python 虚拟环境并在其中安装依赖
- 这样环境检查可以通过，但 CLion 的 CMake 构建默认并不知道该虚拟环境
- 结果是在 IDE 中继续出现 Python 模块找不到的问题（典型如 `pybind11`）

**根因**

- “环境检查”与“IDE/CMake 构建”使用的 Python 环境不一致

**修复**

- 保留虚拟环境作为 Python 依赖安装位置
- 在 CLion CMake Profile 中显式绑定虚拟环境解释器与模块 CMake 路径：

```cmake
-DHI_PYTHON=/home/<USER>/cann/bin/python3
-Dpybind11_DIR=/home/<USER>/cann/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
```

---

### 3.1 坑一：环境变量不完整，入口直接失败

**报错**

- `Environment setup incomplete`

**日志分析**

- 顶层 CMake 要求 `ASCEND_INSTALL_PATH`、`ASCEND_3RD_LIB_PATH`
- 远端环境实际只有 `ASCEND_HOME_PATH` 等变量

**根因**

- 变量名不匹配：IDE 调用 cmake 时缺 GE 必需变量

**修复**

在 CLion CMake options 显式添加：

```cmake
-DASCEND_INSTALL_PATH=/home/<USER>/Ascend/cann-9.0.0
-DASCEND_3RD_LIB_PATH=/home/<USER>/Ascend/cann-9.0.0/third_party
```

---

### 3.2 坑二：`TARGET_SYSTEM_NAME` 为空导致 if 语法错误

**报错**

- `if given arguments: "STREQUAL" "LiteOS" Unknown arguments specified`

**日志分析**

- 子目录 CMake 使用 `if(${TARGET_SYSTEM_NAME} STREQUAL ...)`
- 该变量只在 `BUILD_OPEN_PROJECT/ENABLE_OPEN_SRC` 分支中设置

**根因**

- 未开启 opensource 路径开关，导致 `TARGET_SYSTEM_NAME` 未赋值

**修复**

```cmake
-DBUILD_OPEN_PROJECT=True
-DENABLE_OPEN_SRC=True
```

---

### 3.3 坑三：缺 `grpc_cpp_plugin`

**报错**

- `Could NOT find protoc_grpc (missing: GRPC_CPP_PLUGIN_PROGRAM)`

**日志分析**

- `Findprotoc_grpc.cmake` 依赖 `grpc_cpp_plugin`

**根因**

- 远端 third_party 中缺少该工具

**修复**

- 全量构建 third_party，补齐 `protoc_grpc` 产物

```bash
cd /tmp/<WORKDIR>/ge
bash build_third_party.sh /home/<USER>/Ascend/cann-9.0.0/third_party 8 ""
```

- 构建后可用以下命令快速验证关键产物：

```bash
ls -l /home/<USER>/Ascend/cann-9.0.0/third_party/protoc_grpc/grpc_cpp_plugin
```

---

### 3.4 坑四：GCOV 模式触发 GTest 依赖

**报错**

- `Could not find GTestConfig.cmake`

**日志分析**

- `GCOV` 下顶层会执行 `find_package(GTest CONFIG REQUIRED)`

**根因**

- 系统未提供 GTest config，或未被 CMake 找到

**修复**

- 安装 `libgtest-dev`
- 显式传递：

```cmake
-DGTest_DIR=/usr/lib/x86_64-linux-gnu/cmake/GTest
```

---

### 3.5 坑五：pybind11 找不到（Python解释器错位）

**报错**

- `No module named pybind11`
- `Could not find pybind11Config.cmake`

**日志分析**

- CMake 调用的 Python 与已安装 pybind11 的环境不一致

**根因**

- IDE 未固定到正确 Python 解释器

**修复**

```cmake
-DHI_PYTHON=/home/<USER>/cann/bin/python3
-Dpybind11_DIR=/home/<USER>/cann/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
```

---

## 4. 最终可用配置（结论）

### 4.1 GCOV Profile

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

---

## 5. 经验沉淀（对新同学）

1. CLion 远程模式下，不要依赖 shell 自动继承环境；关键变量必须显式传递。
2. GE 工程更贴近脚本驱动，IDE 配置应尽量对齐 `build.sh` 的关键参数。 。
3. 每次改关键参数后，清理对应 build 目录再 Reload，减少缓存干扰。
4. 排障要分层推进：入口变量 -> 开关分支 -> 三方工具 -> 测试依赖 -> Python依赖 -> 本仓库产物路径。

---

## 6. 一句话总结

这次环境搭建成功的关键，不是“某一条神奇命令”，而是通过日志驱动的多轮闭环：**每次只解决一个可验证根因，持续收敛到可用配置**。
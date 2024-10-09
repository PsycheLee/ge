# Graph Engine

## 概述

本仓中源码对应的是CANN平台的图引擎（Graph Engine，简称GE）。GE是计算图编译和运行的控制中心，提供图编译、图优化以及图执行控制等功能。GE通过统一的图开发接口支持多种AI框架的接入，并支持自定义图结构，帮助开发者在昇腾硬件上快速部署神经网络业务。

GE是CANN平台的图模式实现，所谓图模式，是一种神经网络模型的运行模式，在图模式下，用户首先将模型的计算过程构造成一张图，然后通过GE将图下发到昇腾硬件执行。相对于单个算子依次下发的方式，图模式下，GE可以通过计算图优化、多流并行、内存复用和模型下沉等技术手段，加速模型执行效率，减少模型内存占用。

基于GE图引擎能力，CANN支持如下几种图模式使用场景：PyTorch/TensorFlow框架使能图模式、onnx/pb模型基于图模式执行、基于GE提供的Ascend Graph接口全新构图、自定义算子入图等，关于这些场景的详细说明可参见[昇腾社区文档-图模式使用介绍](https://hiascend.com/document/redirect/CannCommunityGraphguide)。

## 目录结构说明

本源码仓目录结构如下：

```angular2html
├── base                              # 基础的方法定义
├── cmake                             # cmake公共脚本
├── compiler                          # 编译时相关目录
├── inc                               # 头文件
├── parser                            # 业界前端框架IR转AIR实现，当前支持tensorflow/onnx/caffe/mindspore
├── python                            # python实现和API，当前llm-datalist提供python API
├── runner                            # 编译与执行的在线模式入口
├── runtime                           # 运行时相关目录
├── tests                             # 开发者测试目录
```

## 环境准备

GE支持源码编译，在源码编译前，请确保环境满足如下要求：

- 已安装CANN开发套件包（Ascend-cann-toolkit_\<cann_version>\_linux\_\<arch>）。

  CANN开发套件软件包请从[Link](https://www.hiascend.com/developer/download/community/result?module=cann)获取，支持的安装方式及操作系统请参见配套版本的[用户手册](https://hiascend.com/document/redirect/CannCommunityInstSoftware)。

  **CANN开发套件包安装命令示例：**

    - 使用默认路径安装
      ```shell
      ./Ascend-cann-toolkit_<cann_version>_linux_<arch>.run --install
      ```

      - 若使用root用户安装，安装完成后相关软件存储在`/usr/local/Ascend/ascend-toolkit/latest`路径下。
      - 若使用非root用户安装，安装完成后相关软件存储在`$HOME/Ascend/ascend-toolkit/latest`路径下。

    - 指定路径安装

      ```bash
      # CANN开发套件包安装命令示例：
      ./Ascend-cann-toolkit_<cann_version>_linux-<arch>.run --install --install-path=${install_path}
      ```

     安装完成后，相关软件存储在`${install_path}`指定路径下。

- 已安装以下依赖：

    - GCC >= 7.3.0

    - CMake >= 3.14.0  (建议使用3.20.0版本)

    - ccache

      compile cache，编译器缓存优化工具，加快二次编译速度。

      ```shell
      # 安装命令示例：
      sudo apt-get install ccache
      ```
    - bash >= 5.1.16

      由于测试用例开启了地址消毒，代码中执行system函数会触发低版本的bash被地址消毒检查出内存泄露。建议版本不低于5.1.16。

    - graph-easy (可选)

      用于绘制简易的ASCII流程图，在日志中输出直观的图结构。

      ```shell
      # 安装命令示例：
      sudo apt-get install libgraph-easy-perl
      ```
    - Python3 >= 3.7.5

      如果需要开发python相关代码，或者运行全部的测试用例，则需要安装Python3, 并安装相关的python依赖包，并将Python3的bin路径添加到PATH环境变量中

      ```shell
      pip3 install coverage
      # 修改下面的PYTHON3_HOME为实际的PYTHON安装目录
      export PATH=$PATH:$PYTHON3_HOME/bin
      ```

## 源码下载

  ```bash
  git clone https://gitee.com/ascend/cann-graph-engine.git
  cd cann-graph-engine
  git submodule init && git submodule update
  ```

## 配置环境变量<a name="env_set"></a>

配置`ASCEND_INSTALL_PATH`环境变量，指定`Ascend-cann-toolkit`安装后相关软件存储路径。

- `Ascend-cann-toolkit`使用root用户、默认路径安装场景，配置示例：

  ```shell
  export ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
  ```
- `Ascend-cann-toolkit`使用非root用户、默认路径安装场景，配置示例：

  ```shell
  export ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
  ```

- `Ascend-cann-toolkit`指定路径安装场景，若安装路径为${install_path}，配置示例：

  ```shell
  export ASCEND_INSTALL_PATH=${install_path}/ascend-toolkit/latest
  ```

**说明：**

若开发者使用IDE CLion进行后续的源码编译与测试用例执行，编译执行前需要进行CLion的CMake配置，详细请参见[CLion配置](#clion_set)。

## 编译第三方库

`cann-graph-engine`仓依赖一些第三方库, 在正式编译之前，需要先完成三方库的编译操作，其命令为：

  ```bash
  bash build_third_party.sh --output_path=${THIRD_LIB_PATH}
  ```

此命令下载所有依赖的第三方库源码包，然后执行编译操作，并将编译结果复制到输出目录。

  - `third_party_pkg_path`参数

    如果指定了此参数，则脚本会从其指定的目录下取第三方库源码包，否则就会在线下载。

  - `enable_github`参数

    在线下载的第三方库源码包有两个来源，分别是`gitee`和`github`。当没有指定`third_party_pkg_path`参数时，脚本就会在线下载第三方库源码包，此时如果指定了`enable_github`参数，就会从`github`下载，否则从`gitee`下载。

  - `output_path`参数

    编译结果目录由此参数指定，其默认值为`./output/third_party`。编译第三方库的输出结果目录可以长期保存，不需要每次重新编译，除非所依赖的第三方库有变更。

您可以通过`bash build_third_party.sh -h`命令查看脚本选项的详细描述。

当指定的源码目录为本地目录时，要求其目录结构为：

  ```angular2html
  some-path-name
  └── libs
      ├── abseil-cpp
      │   └── abseil-cpp-20220623.1.tar.gz
      ├── benchmark
      │   └── v1.5.5.tar.gz
      ├── boost
      │   └── boost_1_82_0.tar.gz
      ├── cares
      │   └── c-ares-cares-1_18_1.tar.gz
      ├── ge_gtest
      │   └── release-1.11.0.tar.gz
      ├── ge_nlohmann_json
      │   └── v3.11.2
      │       └── include.zip
      ├── grpc
      │   └── grpc-v1.41.1.tar.gz
      ├── libjpeg-turbo
      │   └── 2.1.1.tar.gz
      ├── openssl
      │   └── openssl-3.0.9.tar.gz
      ├── protobuf
      │   └── v3.13.0.tar.gz
      ├── pybind11
      │   └── v2.10.3.tar.gz
      ├── re2
      │   └── re2-2021-11-01.tar.gz
      ├── symengine
      │   └── v0.10.1.zip
      └── zlib
          └── zlib-v1.2.13.tar.gz
  ```

## 编译

`GE`提供一键式编译能力，可通过如下命令进行编译：

```shell
  bash build.sh --ascend_install_path=${ASCEND_INSTALL_PATH} --ascend_3rd_lib_path=${THIRD_LIB_PATH}
```

`--ascend_install_path`选项的默认值为`/usr/local/Ascend/ascend-toolkit/latest`，编译完成后会在`output/package`目录下生成`CANN-graph-engine-linux.{x86_64/aarch64}.run`软件包。

`build.sh`脚本默认从`./output/third_party`下查找三方库，若在执行`build_third_party.sh`时，指定了其他生成三方库的目录，可以通过`build.sh --ascend_3rd_lib_path=<指定的三方库路径>`选项做配置。

更多编译参数可以通过`bash build.sh -h`查看。

## 本地验证（UT/ST）

**说明：`UT/ST`测试用例不支持使用`root`用户执行，请使用非`root`用户执行以下命令。**

编译完成后，用户可进行开发测试（DT：Development Testing ）。

- 编译执行所有的`UT/ST`测试用例：

  ```shell
  bash tests/run_test.sh --ascend_install_path=${ASCEND_INSTALL_PATH} --ascend_3rd_lib_path=${THIRD_LIB_PATH}
  ````

- 编译执行所有的`UT`测试用例：

  ```shell
  bash tests/run_test.sh --ut --ascend_install_path=${ASCEND_INSTALL_PATH} --ascend_3rd_lib_path=${THIRD_LIB_PATH}
  ````

- 编译执行所有的`ST`测试用例：
  ```shell
  bash tests/run_test.sh --st --ascend_install_path=${ASCEND_INSTALL_PATH} --ascend_3rd_lib_path=${THIRD_LIB_PATH}
  ```

`UT/ST`测试用例编译输出目录分别为`build_ut`、`build_st`，如果想清除历史编译记录，可以如下操作：

  ```bash
  rm -rf build_ut/ build_st/ output/ build/
  ```

注：`tests/run_test.sh`脚本支持的详细命令参数可以执行`bash tests/run_test.sh -h`查看。

## 安装

本地验证完成后，可执行如下命令安装编译生成的`Graph Engine`软件包。

  ```shell
  ./CANN-graph-engine-linux.{x86_64/aarch64}.run --full --install-path=${install_path}/ascend-toolkit
  ```

## 回滚

若您想回退安装的自定义`Graph Engine`软件包，恢复到安装`Ascend-cann-toolkit`后的状态，可执行如下命令。

  ```shell
  ./CANN-graph-engine-linux.{x86_64/aarch64}.run --rollback --install-path=${install_path}/ascend-toolkit
  ```

## GE关键技术介绍

GE提供了计算图优化、多流并行、内存复用和模型下沉等技术手段，使模型获得最优执行性能。关于GE关键技术的详细介绍，开发者可访问如下链接获取：

- [计算图优化](https://www.hiascend.com/zh/developer/techArticles/20240621-1)
- [多流并行](https://www.hiascend.com/zh/developer/techArticles/20240701-1)
- [内存复用](https://www.hiascend.com/zh/developer/techArticles/202407005-1)
- [模型下沉](https://www.hiascend.com/zh/developer/techArticles/20240715-1)
- [小shape算子计算优化技术](https://www.hiascend.com/zh/developer/techArticles/20240726-1)

## 贡献指南

`cann-graph-engine`仓欢迎广大开发者体验并参与贡献，在参与社区贡献前，请参见[cann-community](https://gitee.com/ascend/cann-community/blob/master/README.md)了解行为准则，进行CLA协议签署，了解参与贡献的详细流程。

针对`cann-graph-engine`仓，开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 请输出满足Google编程规范的代码，详细可参见[Google 开源项目风格指南 ](https://zh-google-styleguide.readthedocs.io/en/latest/)。
2. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
3. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。

## 附录
### CLion配置<a name="clion_set"></a>
若开发者使用IDE CLion编译源码并执行测试用例，编译执行前需要进行如配置：
1. 在菜单栏选择“File -> Settings”，进入“Settings”配置页面。
2. 在“Settings”窗口左侧选择“Build,Execution,Deployment -> CMake”，进入“CMake”配置界面。
3. 在“CMake”配置界面进行如下配置。
    - Build type，设置为“GCOV”。
    - CMake options，设置为如下值：
      ```bash
      -DENABLE_OPEN_SRC=True
      -DENABLE_GE_UT=ON
      -DENABLE_GE_ST=ON
      -DENABLE_TEST=True
      -DENABLE_GITEE=True
      -DASCEND_INSTALL_PATH=${ASCEND_INSTALL_PATH}
      -DASCEND_3RD_LIB_PATH=${THIRD_LIB_PATH}
      ```
      关于`ASCEND_INSTALL_PATH`的取值说明请参见[配置环境变量](#env_set)。

# Graph Engine

## 概述

本仓中源码对应的是CANN平台的图优化引擎（Graph Engine，简称GE）。GE是计算图编译和运行的控制中心，提供图优化、图编译管理以及图执行控制等功能。Graph Engine通过统一的图开发接口提供对多种AI框架的支持，帮助开发者在昇腾硬件上快速部署神经网络业务。

GE是CANN平台的图模式实现，所谓图模式，是一种神经网络模型的运行模式，在图模式下，用户首先将模型的计算过程构造成一张图，然后通过GE模块，将图下发到昇腾硬件执行。相对于单个算子依次下发的方式，图模式下，GE可以对图做融合、并行、下沉、内存复用等优化，加速模型的执行效率、减少模型的内存占用。

GE提供了Ascend Graph构图接口，开发者可通过构图接口全新构造直接在昇腾硬件上运行的图，也可以将原始框架模式转换成昇腾图，构图接口的详细描述可参见[昇腾文档中心-构图接口](https://hiascend.com/document/redirect/CannCommunityAscendGraphApi)，构图的整体开发流程可参见[昇腾文档中心-Ascend Graph开发指南](https://hiascend.com/document/redirect/CannCommunityAscendGraph)。例如：PyTorch、TensorFlow等框架网络都可以通过GE的构图接口将原始图转换成昇腾图，并通过图模式的方式在昇腾硬件上加速运行。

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

  CANN开发套件软件包请从[Link](https://www.hiascend.com/developer/download/community/result?module=cann)获取。支持的操作系统、安装依赖及安装步骤详细可参见对应版本[用户手册](https://hiascend.com/document/redirect/CannCommunityInstSoftware)的“CANN软件包支持的操作系统”与“安装开发环境”章节。

  **CANN开发套件包安装命令示例：**

    - 使用默认路径安装
      ```shell
      ./Ascend-cann-toolkit_<cann_version>_linux_<arch>.run --install
      ```

    - 指定路径安装
      ```shell
      ./Ascend-cann-toolkit_<cann_version>_linux_<arch>.run --install --install-path=${install_path}
      ```



- 已安装以下依赖：

    - GCC >= 7.3.0

    - CMake >= 3.14.0  (建议使用3.20.0版本)

    - ccache

      compile cache，编译器缓存优化工具，加快二次编译速度。

      ```shell
      sudo apt-get install ccache
      ```
    - bash >= 5.1.16

      由于测试用例开启了地址消毒，代码中执行system函数会触发低版本的bash被地址消毒检查出内存泄露。建议版本不低于5.1.16。

    - graph-easy (可选)

      用于绘制简易的ASCII流程图，在日志中输出直观的图结构。

      ```shell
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

配置ASCEND_INSTALL_PATH环境变量，指定`Ascend-cann-toolkit`安装后相关软件存储路径。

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

`cann-graph-engine`仓依赖一些第三方库, 在正式编译`cann-graph-engine`之前，需要首先完成依赖的三方库编译：

  ```bash
  bash build_third_party.sh --output_path=${3RD_LIB_PATH}
  ```

此命令下载所有依赖的第三方库源码，并完成编译，编译生成的三方库结果会输出到${3RD_LIB_PATH}目录。如果不指定任何选项，上述脚本从`gitee`下载三方库源代码，完成编译后，二进制生成到`./output/third_party`目录。

您可以通过`-h`查看脚本选项，选择期望的下载方式和生成路径。该脚本仅需在编译`cann-graph-engine`前调用一次，生成的二进制目录不会被其他脚本删除。

当指定源代码目录为本地目录时，本地目录的组织形式为：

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

GE提供一键式编译能力，可通过如下命令进行编译：

```shell
  bash build.sh --ascend_install_path=${CANN_INSTALL_PATH} --ascend_3rd_lib_path=${3RD_LIB_PATH}
```

`--ascend_install_path`选项的默认值为`/usr/local/Ascend/ascend-toolkit/latest`，编译完成后会在`output/package`目录下生成`CANN-graph-engine-linux.{x86_64/aarch64}.run`软件包。

`build.sh`脚本默认从`./output/third_party`下查找三方库，若在执行`build_third_party.sh`时，指定了其他生成三方库的目录，可以通过`build.sh --ascend_3rd_lib_path=<指定的三方库路径>`选项做配置。

更多编译参数可以通过`bash build.sh -h`查看。

## 本地验证（UT/ST）

**说明：UT/ST测试用例不支持使用root用户执行，请使用非root用户执行以下命令。**

编译完成后，用户可进行开发测试（DT：Development Testing ）。

- 编译执行所有的UT/ST测试用例：

  ```shell
  bash tests/run_test.sh --ascend_install_path=${CANN_INSTALL_PATH} --ascend_3rd_lib_path=${3RD_LIB_PATH}
  ````

- 编译执行所有的UT测试用例：
  ```shell
  bash tests/run_test.sh --ut --ascend_install_path=${CANN_INSTALL_PATH} --ascend_3rd_lib_path=${3RD_LIB_PATH}
  ````

- 编译执行所有的ST测试用例：
  ```shell
  bash tests/run_test.sh --st --ascend_install_path=${CANN_INSTALL_PATH} --ascend_3rd_lib_path=${3RD_LIB_PATH}
  ```

UT、ST测试用例编译输出目录分别为build_ut、build_st，如果想清除历史编译记录，可以如下操作：

```bash
rm -rf build_ut/ build_st/ output/ build/
```

注：run_test.sh脚本支持的详细命令参数可以执行`bash tests/run_test.sh -h`查看。

## 安装

本地验证完成后，可执行如下命令安装编译生成的Graph Engine软件包。

```shell
./CANN-graph-engine-linux.{x86_64/aarch64}.run --full
```

## 回滚

若您想回退安装的自定义Graph Engine软件包，恢复到安装`Ascend-cann-toolkit`后的状态，可执行如下命令。

```shell
./CANN-graph-engine-linux.{x86_64/aarch64}.run --rollback
```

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
      ```
      -DENABLE_OPEN_SRC=True
      -DENABLE_GE_UT=ON
      -DENABLE_GE_ST=ON
      -DENABLE_TEST=True
      -DENABLE_GITEE=True
      -DASCEND_INSTALL_PATH=${CANN_INSTALL_PATH}
      -DASCEND_3RD_LIB_PATH=${3RD_LIB_PATH}
      ```
      关于ASCEND_INSTALL_PATH的取值说明请参见[配置环境变量](#env_set)。

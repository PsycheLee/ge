# Graph Engine

## 概述

本仓中源码对应的是CANN平台的图引擎（Graph Engine，简称GE）。GE是计算图编译和运行的控制中心，提供图编译、图优化以及图执行控制等功能。GE通过统一的图开发接口支持多种AI框架的接入，并支持自定义图结构，帮助开发者在昇腾硬件上快速部署神经网络业务。

GE是CANN平台的图模式实现，所谓图模式，是一种神经网络模型的运行模式，在图模式下，用户首先将模型的计算过程构造成一张图，然后通过GE将图下发到昇腾硬件执行。相对于单个算子依次下发的方式，图模式下，GE可以通过计算图优化、多流并行、内存复用和模型下沉等技术手段，加速模型执行效率，减少模型内存占用。

基于GE图引擎能力，CANN支持如下几种图模式使用场景：PyTorch/TensorFlow框架使能图模式、onnx/pb模型基于图模式执行、基于GE提供的Ascend Graph接口构图、自定义算子入图等，关于这些场景的详细说明可参见[昇腾社区文档-图模式使用介绍](https://hiascend.com/document/redirect/CannCommunityGraphguide)。

## 版本配套说明
- 本源码仓会适配CANN软件版本创建相应的标签并发行，关于CANN软件版本与本源码仓中标签的配套关系可参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"。**需要注意，为确保您的源码定制开发顺利进行，请选择配套的CANN版本与Gitee标签源码，使用master分支可能存在版本不匹配的风险。**

- 本源码仓支持的固件驱动版本与配套CANN软件支持的固件驱动版本相同，开发者可通过“[昇腾社区-固件与驱动](https://www.hiascend.com/hardware/firmware-drivers/community?product=2&model=28)”页面根据产品型号与CANN软件版本获取配套的固件与驱动。

## 目录结构说明

本源码仓的关键目录结构如下所示：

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

GE支持源码编译，在源码编译前，请根据如下步骤完成相关环境准备。

> 注意：容器部署场景下，创建Docker容器时请添加`SYS_PTRACE`权限，以支持[本地验证](#本地验证utst)时的内存泄漏检测功能。 
>
> 命令示例：`docker run --cap-add SYS_PTRACE`

1. 获取CANN开发套件包。
   
   请参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"获取对应的CANN开发套件包`Ascend-cann-toolkit_<cann_version>_linux-<arch>.run`，CANN开发套件包支持的安装方式及操作系统请参见配套版本的[用户手册](https://hiascend.com/document/redirect/CannCommunityInstSoftware)。
   
2. 安装依赖。

   以下所列为GE源码编译用到的依赖，其中GCC、Python的安装方法请参见配套版本的[用户手册](https://hiascend.com/document/redirect/CannCommunityInstSoftware)，选择安装场景后，参见“安装CANN > 安装依赖”章节进行相关依赖的安装。

   - GCC >= 7.5.0

   - Python3 >= 3.7.5

     除了CANN开发套件包需要的Python依赖外，还需要额外安装coverage，并将Python3的bin路径添加到PATH环境变量中，命令示例如下：
     
     ```shell
     pip3 install coverage
     # 修改下面的PYTHON3_HOME为实际的PYTHON安装目录
     export PATH=$PATH:$PYTHON3_HOME/bin
     ```
     
   - CMake >= 3.14.0  (建议使用3.20.0版本)

     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install cmake
     ```
     
   - ccache
     
     compile cache为编译器缓存优化工具，用于加快二次编译速度。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install ccache
     ```
     
   - bash >= 5.1.16
     
     由于测试用例开启了地址消毒，代码中执行system函数会触发低版本的bash被地址消毒检查出内存泄露。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install bash
     ```
     
   - graph-easy（可选）
     
     用于绘制简易的ASCII流程图，在日志中输出直观的图结构。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install libgraph-easy-perl
     ```

3. 安装CANN开发套件包。

   执行安装命令时，请确保安装用户对软件包具有可执行权限。

   - 使用默认路径安装
     ```shell
     ./Ascend-cann-toolkit_<cann_version>_linux-<arch>.run --install
     ```
     若使用root用户安装，安装完成后相关软件存储在`/usr/local/Ascend/ascend-toolkit/latest`路径下。
   若使用非root用户安装，安装完成后相关软件存储在`$HOME/Ascend/ascend-toolkit/latest`路径下。

   - 指定路径安装
     ```bash
     ./Ascend-cann-toolkit_<cann_version>_linux-<arch>.run --install --install-path=${install_path}
     ```
     安装完成后，相关软件存储在`${install_path}`指定路径下。

## 源码下载
开发者可通过如下命令下载本仓源码：
```bash
git clone -b ${tag_version} https://gitee.com/ascend/cann-graph-engine-dev.git
cd cann-graph-engine-dev
git submodule update --init --recursive
```
- ${tag_version}请替换为具体的标签名称，本源码仓与CANN版本的配套关系可参见"[开放项目与CANN版本配套表](https://gitee.com/ascend/cann-community/blob/master/README.md#cannversionmap)"。
- GE源码编译依赖[ascgen-dev](https://gitee.com/ascend/ascgen-dev)和[metadef](https://gitee.com/ascend/metadef)开放仓中源码，`git submodule update --init --recursive`命令会将ascgen-dev仓中的源码自动下载到base/ascgen-dev目录下，同时也会下载metadef仓中的源码到base/ascgen-dev/base/metadef目录下。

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

`cann-graph-engine`仓依赖一些第三方库，依赖的第三方库列表可参见[第三方库依赖](#Third_lib)，在正式编译之前，需要先完成第三方库的编译操作，其命令为：

```bash
bash build_third_party.sh --output_path=${THIRD_LIB_PATH}
```

此命令会在线下载所有依赖的第三方库源码包并执行编译，最终编译结果会复制到`THIRD_LIB_PATH`指定的目录。`THIRD_LIB_PATH`为用户自定义的第三方库编译结果输出目录，建议此目录设置不同于GE源码仓存储目录，便于长期保存、后续编译直接使用。

若不指定`--output_path`，编译结果默认存储到`./output/third_party`目录。

更多`build_third_party.sh`脚本的编译参数可参见[build_third_party.sh编译参数](#Thirdlib_build)。

## 编译

`GE`提供一键式编译能力，可通过如下命令进行编译：

```shell
bash build.sh --ascend_install_path=${ASCEND_INSTALL_PATH} --ascend_3rd_lib_path=${THIRD_LIB_PATH}
```

- `--ascend_install_path`为开发套件包`Ascend-cann-toolkit`安装后相关软件存储路径，默认值为`/usr/local/Ascend/ascend-toolkit/latest`。

- `--ascend_3rd_lib_path`为第三方库的编译结果存储目录，默认值为`./output/third_party`。

​       更多编译参数可以通过`bash build.sh -h`查看。

编译完成后会在`output/package`目录下生成`CANN-graph-engine-linux.<arch>.run`软件包。

\<arch>表示操作系统架构，取值包括x86_64与aarch64。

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

`UT/ST`测试用例编译输出目录分别为`build_ut`、`build_st`，如果想清除历史编译记录，可执行如下操作：

```bash
rm -rf build_ut/ build_st/ output/ build/
```

注：`tests/run_test.sh`脚本支持的详细命令参数可通过`bash tests/run_test.sh -h`查看。

## 安装

本地验证完成后，可执行如下命令安装编译生成的`GE`软件包。

```shell
./CANN-graph-engine-linux.<arch>.run --full --install-path=${install_path}/ascend-toolkit
```
请注意：编译时需要将上述命令中的软件包名称替换为实际编译生成的软件包名称。
安装完成后，用户编译生成的`GE`软件包会替换已安装CANN开发套件包中的`GE`相关软件。

## 回滚

若您想回退安装的`CANN-graph-engine-linux.<arch>.run`软件包，可执行如下命令。

  ```shell
./CANN-graph-engine-linux.<arch>.run --rollback --install-path=${install_path}/ascend-toolkit
  ```

说明：

1. 执行时需要将上述命令中的软件包名称替换为实际的自定义`CANN-graph-engine`软件包名称。

2. 若连续多次安装了自定义`CANN-graph-engine`软件包，回退命令仅支持回退到前一次安装`CANN-graph-engine`软件包的状态，例如：

   安装`CANN开发套件包Ascend-cann-toolkit` -> 安装`CANN-graph-engine自定义软件包1` -> 安装`CANN-graph-engine自定义软件包2`，然后执行回退命令，则仅支持回退到安装`CANN-graph-engine自定义软件包1`的状态。

## GE关键技术介绍

`GE`提供了计算图优化、多流并行、内存复用和模型下沉等技术手段，使模型获得最优执行性能。关于`GE`关键技术的详细介绍，开发者可访问如下链接获取：

- [计算图优化](https://www.hiascend.com/zh/developer/techArticles/20240621-1)
- [多流并行](https://www.hiascend.com/zh/developer/techArticles/20240701-1)
- [内存复用](https://www.hiascend.com/zh/developer/techArticles/202407005-1)
- [模型下沉](https://www.hiascend.com/zh/developer/techArticles/20240715-1)
- [小shape算子计算优化技术](https://www.hiascend.com/zh/developer/techArticles/20240726-1)

## 贡献指南

`cann-graph-engine`仓欢迎广大开发者体验并参与贡献，在参与社区贡献前，请参见[cann-community](https://gitee.com/ascend/cann-community/blob/master/README.md)了解行为准则，进行CLA协议签署，了解参与贡献的详细流程。

针对`cann-graph-engine`仓，开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 请输出满足Google编程规范的代码，详细可参见[Google 项目风格指南 ](https://zh-google-styleguide.readthedocs.io/en/latest/)。
2. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
3. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。

## 许可证

[CANN Open Software License Agreement Version 1.0](LICENSE)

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

### build_third_party.sh编译参数<a name="Thirdlib_build"></a>
build_third_party.sh脚本支持的编译参数如下所示：

- `third_party_pkg_path`：第三方库源码包获取目录。如果指定了此参数，则脚本会从其指定的目录下取第三方库源码包，否则就会在线下载。

- `enable_github`：是否从github下载第三方库源码包。在线下载的第三方库源码包有两个来源，分别是`gitee`和`github`。在线下载第三方库源码包的场景下，如果指定了`enable_github`参数，就会从`github`下载，否则从`gitee`下载。

- `output_path`：编译结果存储目录。第三方库的编译输出结果可以长期保存，不需要每次重新编译，除非所依赖的第三方库有变更。默认值为`./output/third_party`。

您也可以通过`bash build_third_party.sh -h`命令查看脚本选项的详细描述。      


### 依赖第三方库<a name="Third_lib"></a>

GE源码编译依赖如下第三方库：

| 依赖库        | 下载地址                                                                                                                                                                                                                      |
| ------------- |----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| abseil-cpp    | [Gitee](https://gitee.com/mirrors/abseil-cpp/repository/archive/20220623.1.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/abseil/abseil-cpp/archive/refs/tags/20220623.1.tar.gz)                     |
| benchmark     | [Gitee](https://gitee.com/mirrors/benchmark/repository/archive/v1.5.5.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/google/benchmark/archive/v1.5.5.tar.gz)                                         |
| cares         | [Gitee](https://gitee.com/mirrors/c-ares/repository/archive/cares-1_18_1.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/c-ares/c-ares/archive/refs/tags/cares-1_18_1.tar.gz)                         |
| nlohman json  | [Gitee](https://gitee.com/mirrors/JSON-for-Modern-CPP/repository/archive/v3.11.2.zip)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/nlohmann/json/archive/refs/tags/v3.11.2.zip)                            |
| gtest         | [Gitee](https://gitee.com/mirrors/googletest/repository/archive/release-1.11.0.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/google/googletest/archive/release-1.11.0.tar.gz)                       |
| grpc          | [Gitee](https://gitee.com/mirrors/grpc/repository/archive/v1.41.1.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/grpc/grpc/archive/refs/tags/v1.41.1.tar.gz)                                         |
| libjpeg-turbo | [Gitee](https://gitee.com/mirrors/libjpeg-turbo/repository/archive/2.1.1.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/libjpeg-turbo/libjpeg-turbo/archive/2.1.1.tar.gz)                            |
| openssl       | [Gitee](https://gitee.com/mirrors/openssl/repository/archive/refs/tags/openssl-3.0.9.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/openssl/openssl/archive/refs/tags/openssl-3.0.9.tar.gz)          |
| protobuf      | [Gitee](https://gitee.com/mirrors/protobuf_source/repository/archive/v3.14.0.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/protocolbuffers/protobuf/archive/v3.14.0.tar.gz)                         |
| pybind11      | [Gitee](https://gitee.com/mirrors/pybind11/repository/archive/v2.10.3.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/pybind/pybind11/archive/refs/tags/v2.10.3.tar.gz)                               |
| re2           | [Gitee](https://gitee.com/mirrors/re2/repository/archive/2021-11-01.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/google/re2/archive/refs/tags/2021-11-01.tar.gz)                                   |
| zlib          | [Gitee](https://gitee.com/mirrors/zlib/repository/archive/v1.2.13.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/madler/zlib/archive/refs/tags/v1.2.13.tar.gz)                                       |
| symengine     | [Gitee](https://gitcode.com/cann-src-third-party/symengine/releases/download/v0.12.0/symengine-0.12.0.zip)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://github.com/symengine/symengine/archive/refs/tags/v0.12.0.zip) |
| boost         | [Gitee](https://gitcode.com/cann-src-third-party/boost/releases/download/v1.87.0/boost_1_87_0.tar.gz)&nbsp; &nbsp; &nbsp; &nbsp; &nbsp;[Github](https://codeload.github.com/boostorg/boost/tar.gz/refs/tags/boost-1.87.0)  |

第三方库下载到本地后，请按照如下目录结构存放，压缩包也请按照如下所示命名：

  ```angular2html
 ${User-Defined-Path}
  └── libs
      ├── abseil-cpp
      │   └── abseil-cpp-20220623.1.tar.gz
      ├── benchmark
      │   └── v1.5.5.tar.gz
      ├── cares
      │   └── c-ares-cares-1_18_1.tar.gz
      ├── ge_gtest
      │   └── release-1.11.0.tar.gz
      ├── ge_nlohmann_json
      │   └── v3.11.2.zip
      ├── grpc
      │   └── grpc-v1.41.1.tar.gz
      ├── libjpeg-turbo
      │   └── 2.1.1.tar.gz
      ├── openssl
      │   └── openssl-3.0.9.tar.gz
      ├── protobuf
      │   └── v3.14.0.tar.gz
      ├── pybind11
      │   └── v2.10.3.tar.gz
      ├── re2
      │   └── re2-2021-11-01.tar.gz
      ├── zlib
      │   └── zlib-v1.2.13.tar.gz
      ├── symengine
      │   └── symengine-0.12.0.zip
      └── boost
          └── boost_1_87_0.tar.gz
  ```


# Graph Engine

## 概述

本仓中源码对应的是CANN平台的图引擎（Graph Engine，简称GE）。GE是计算图编译和运行的控制中心，提供图编译、图优化以及图执行控制等功能。GE通过统一的图开发接口支持多种AI框架的接入，并支持自定义图结构，帮助开发者在昇腾硬件上快速部署神经网络业务。

GE是CANN平台的图模式实现，所谓图模式，是一种神经网络模型的运行模式，在图模式下，用户首先将模型的计算过程构造成一张图，然后通过GE将图下发到昇腾硬件执行。相对于单个算子依次下发的方式，图模式下，GE可以通过计算图优化、多流并行、内存复用和模型下沉等技术手段，加速模型执行效率，减少模型内存占用。

基于GE图引擎能力，CANN支持如下几种图模式使用场景：PyTorch/TensorFlow框架使能图模式、onnx/pb模型基于图模式执行、基于GE提供的Ascend Graph接口构图、自定义算子入图等，关于这些场景的详细说明可参见[昇腾社区文档-图模式使用介绍](https://hiascend.com/document/redirect/CannCommunityGraphguide)。

## 目录结构说明

本源码仓的关键目录结构如下所示：

```angular2html
├── api                               # api接口实现
├── base                              # 基础的方法定义
├── cmake                             # cmake公共脚本
├── compiler                          # 编译时相关目录
├── dflow                             # DataFlow执行器，提供模型和用户自定义函数串接执行能力
├── docs                              # 关联文档目录
├── examples                          # 使用样例目录
├── graph_metadef                     # 图相关数据结构定义
├── inc                               # 头文件
├── parser                            # 业界前端框架IR转AIR实现，当前支持tensorflow/onnx/caffe/mindspore
├── runtime                           # 运行时相关目录
├── scripts                           # 打包脚本文件目录
├── tests                             # 开发者测试目录
```

## 环境准备

GE支持源码编译，在源码编译前，请根据如下步骤完成相关环境准备。

> 注意：容器部署场景下，创建Docker容器时请添加`SYS_PTRACE`权限，以支持[本地验证](#本地验证utst)时的内存泄漏检测功能。 
>
> 命令示例：`docker run --cap-add SYS_PTRACE`

1. 安装依赖。

   以下所列为GE源码编译用到的依赖：

   - GCC >= 7.5.0, 最高不超过gcc10 (建议7.5.0)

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
     sudo apt install cmake
     ```
     
   - ccache
     
     compile cache为编译器缓存优化工具，用于加快二次编译速度。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt install ccache
     ```
     
   - bash >= 5.1.16
     
     由于测试用例开启了地址消毒，代码中执行system函数会触发低版本的bash被地址消毒检查出内存泄露。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt install bash
     ```
  
   - pybind11 >= 2.13.6
     
     ```shell
     # 如果本地存在多个python版本，请保证安装到编译使用的python中
     pip3 install "pybind11==2.13.6"
     ```
   - graph-easy（可选）
     
     用于绘制简易的ASCII流程图，在日志中输出直观的图结构。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt install libgraph-easy-perl
     ```
   - autoconf/automake/libtool/gperf
   
     安装编译三方库时依赖的构建工具链。
     
     ```shell
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt install autoconf automake libtool gperf
     ```
2. 安装CANN开发套件包。

   根据实际环境，下载对应`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`包，下载链接为[toolkit x86_64包](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0/x86_64/Ascend-cann-toolkit_8.5.0_linux-x86_64.run)、[toolkit aarch64包](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0/aarch64/Ascend-cann-toolkit_8.5.0_linux-aarch64.run)。

    ```bash
    # 确保安装包具有可执行权限
    chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run
    # 安装命令
    ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --full --force --install-path=${install_path}
    ```
    - \$\{cann\_version\}：表示CANN包版本号。
    - \$\{arch\}：表示CPU架构，如aarch64、x86_64。
    - \$\{install\_path\}：表示指定安装路径，可选，不指定则默认安装在`/usr/local/Ascend`（root用户）或`${HOME}/Ascend`（非root用户）目录。

## 源码下载
开发者可通过如下命令下载本仓源码：
```bash
git clone https://gitcode.com/cann/ge-dev.git
cd ge-dev
```

**配置环境变量**<a name="env_set"></a>

根据实际场景，选择合适的命令。

```bash
# 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
source /usr/local/Ascend/cann/set_env.sh
# 指定路径安装
source ${install_path}/cann/set_env.sh
```

## 编译

- `GE`提供一键式编译能力，可通过如下命令进行编译：

  ```shell
  bash build.sh --pkg --<pkg_type> --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ```
    - --pkg：表示编译子包。
    - --pkg_type（可选）：表示子包类型，取值包括`ge_compiler`、`ge_executor`与`dflow`，不同编译参数编译不同子包，不设置则同时编译三种子包。
    - --cann_3rd_lib_path（可选）：`build.sh`脚本默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。

更多编译参数可以通过`bash build.sh -h`查看。

编译完成后会在`output/package`目录下生成`cann-<component>_<version>_<arch>.run`软件包。

\<component>表示子包名称，取值包括ge-compiler、ge-executor与dflow-executor。
\<version>表示版本号。
\<arch>表示操作系统架构，取值包括x86_64与aarch64。

## 本地验证（UT/ST）

编译完成后，用户可进行开发测试（DT：Development Testing ）。

- 编译执行`UT`测试用例：

  ```shell
  #编译执行所有的UT测试用例
  bash tests/run_test.sh --ut --cann_3rd_lib_path=${THIRD_LIB_PATH}
  #编译执行特定的UT测试用例
  bash tests/run_test.sh --ut=${TARGET} --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ````
    - --cann_3rd_lib_path（可选）：`build.sh`脚本默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。
    - --ut（必选）：可选指定`${TARGET}`编译特定对象的ut测试用例，取值可通过`bash tests/run_test.sh -h`查看。

- 编译执行`ST`测试用例：

  ```shell
  #编译执行所有的ST测试用例
  bash tests/run_test.sh --st --cann_3rd_lib_path=${THIRD_LIB_PATH}
  #编译执行特定的ST测试用例
  bash tests/run_test.sh --st=${TARGET} --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ````
    - --cann_3rd_lib_path（可选）：`build.sh`脚本默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。
    - --st（必选）：可选指定`${TARGET}`编译特定对象的ut测试用例，取值可通过`bash tests/run_test.sh -h`查看。

`UT/ST`测试用例编译输出目录为`build_ut`和`build_st`，如果想清除历史编译记录，可执行如下操作：

```bash
rm -rf build_ut/ build_st/ output/ build/
```

注：`tests/run_test.sh`脚本支持的详细命令参数可通过`bash tests/run_test.sh -h`查看。

## 安装

本地验证完成后，可执行如下命令安装编译生成的`GE`软件包，执行安装命令时，请确保安装用户对软件包具有可执行权限。

- 使用默认路径安装

```shell
./cann-<component>_<version>_<arch>.run --full
```

若使用root用户安装，安装完成后相关软件存储在`/usr/local/Ascend/cann`路径下。

若使用非root用户安装，安装完成后相关软件存储在`$HOME/Ascend/cann`路径下。

- 指定路径安装

```shell
./cann-<component>_<version>_<arch>.run --full --install-path=${install_path}
```

安装完成后，相关软件存储在`${install-path}`路径下。

请注意：编译时需要将上述命令中的软件包名称替换为实际编译生成的软件包名称。
安装完成后，用户编译生成的`GE`软件包会替换已安装CANN开发套件包中的`GE`相关软件。

## 回滚

若您想回退安装的`cann-<component>_<version>_<arch>.run`软件包，可执行如下命令。

  ```shell
./cann-<component>_<version>_<arch>.run --rollback --install-path=${install_path}
  ```

说明：

1. 执行时需要将上述命令中的软件包名称替换为实际的自定义`cann-<component>_<version>`软件包名称。

2. 若连续多次安装了自定义`cann-<component>_<version>`软件包，回退命令仅支持回退到前一次安装`cann-<component>_<version>`软件包的状态，例如：

   安装`CANN开发套件包Ascend-cann-toolkit` -> 安装`cann-<component>_<version>自定义软件包1` -> 安装`cann-<component>_<version>自定义软件包2`，然后执行回退命令，则仅支持回退到安装`cann-<component>_<version>自定义软件包1`的状态。

## GE关键技术介绍

`GE`提供了计算图优化、多流并行、内存复用和模型下沉等技术手段，使模型获得最优执行性能。关于`GE`关键技术的详细介绍，开发者可访问如下链接获取：

- [计算图优化](https://www.hiascend.com/zh/developer/techArticles/20240621-1)
- [多流并行](https://www.hiascend.com/zh/developer/techArticles/20240701-1)
- [内存复用](https://www.hiascend.com/zh/developer/techArticles/202407005-1)
- [模型下沉](https://www.hiascend.com/zh/developer/techArticles/20240715-1)
- [动态shape图调度加速](https://www.hiascend.com/zh/developer/techArticles/20250911-1)

## 贡献指南

`ge-dev`仓欢迎广大开发者体验并参与贡献，在参与社区贡献前，请参见[cann-community](https://gitee.com/ascend/cann-community/blob/master/README.md)了解行为准则，进行CLA协议签署，了解参与贡献的详细流程。

针对`ge-dev`仓，开发者准备本地代码与提交PR时需要重点关注如下几点：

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
      -DASCEND_INSTALL_PATH=${ASCEND_HOME_PATH}
      -DASCEND_3RD_LIB_PATH=${THIRD_LIB_PATH}
      ```
      `ASCEND_HOME_PATH`为[配置环境变量](#env_set)后存在的变量，表示CANN开发套件包安装后的文件存储路径。

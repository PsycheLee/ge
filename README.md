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

- `GE`提供一键式编译能力，进入代码仓根目录，可通过如下命令进行编译：

  ```shell
  bash build.sh --pkg --<pkg_type> --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ```
    - --pkg：表示编译子包。
    - --pkg_type（可选）：表示子包类型，取值包括`ge_compiler`、`ge_executor`与`dflow`，不同编译参数编译不同子包，不设置则同时编译三种子包。
    - --cann_3rd_lib_path（可选）：`build.sh`脚本默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置，如果目录下不存在对应的三方库，首次编译时会下载并编译到该目录，后续编译指定该目录时可以和节省三方库下载和编译时间。

更多编译参数可以通过`bash build.sh -h`查看。

编译完成后会在`output/package`目录下生成`cann-<component>_<version>_<arch>.run`软件包。

\<component>表示子包名称，取值包括ge-compiler、ge-executor与dflow-executor。
\<version>表示版本号。
\<arch>表示操作系统架构，取值包括x86_64与aarch64。

## 本地验证（UT/ST）

编译完成后，用户可进行开发者测试。

- 编译执行`UT`测试用例：

  ```shell
  #编译执行所有的UT测试用例
  bash tests/run_test.sh --ut --cann_3rd_lib_path=${THIRD_LIB_PATH}
  #编译执行特定的UT测试用例
  bash tests/run_test.sh --ut=${TARGET} --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ````
    - --cann_3rd_lib_path（可选）：默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。
    - --ut（必选）：可选指定`${TARGET}`编译特定对象的ut测试用例，取值可通过`bash tests/run_test.sh -h`查看。

- 编译执行`ST`测试用例：

  ```shell
  #编译执行所有的ST测试用例
  bash tests/run_test.sh --st --cann_3rd_lib_path=${THIRD_LIB_PATH}
  #编译执行特定的ST测试用例
  bash tests/run_test.sh --st=${TARGET} --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ````
    - --cann_3rd_lib_path（可选）：默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。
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

## 卸载

若您想卸载安装的`cann-<component>_<version>_<arch>.run`软件包，可执行如下命令。

  ```shell
  ./cann-<component>_<version>_<arch>.run --uninstall --install-path=${install_path}
  ```

说明：

1. 执行时需要将上述命令中的软件包名称替换为实际的自定义`cann-<component>_<version>`软件包名称。

## 样例运行

**安装完成后可以尝试运行样例**：
| 样例        | 样例链接                                                                                                                                                                                                                      |
| ------------- |----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 自定义ES API                | [README](examples/custom_es_api/README.md)                                      |
| Dflow 样例                  | [README](examples/dflow/README.md)                                                   |
| es构图控制边C++样例         | [README](examples/es/control_edge/cpp/README.md)                                      |
| es构图控制边Python样例      | [README](examples/es/control_edge/python/README.md)                                   |
| es构图控制算子C++样例       | [README](examples/es/control_op/cpp/README.md)                                        |
| es构图控制算子Python样例    | [README](examples/es/control_op/python/README.md)                                     |
| es构图动态输入C++样例       | [README](examples/es/dynamic_input/cpp/README.md)                                     |
| es构图动态输入Python样例    | [README](examples/es/dynamic_input/python/README.md)                                  |
| es构图动态输出C++样例       | [README](examples/es/dynamic_output/cpp/README.md)                                    |
| es构图动态输出Python样例    | [README](examples/es/dynamic_output/python/README.md)                                 |
| es构图普通属性C++样例       | [README](examples/es/normal_attributes/cpp/README.md)                                 |
| es构图普通属性Python样例    | [README](examples/es/normal_attributes/python/README.md)                              |
| es构图普通输入C++样例       | [README](examples/es/normal_input/cpp/README.md)                                      |
| es构图普通输入Python样例    | [README](examples/es/normal_input/python/README.md)                                   |
| es构图操作符重载C++样例     | [README](examples/es/operator_overload/cpp/README.md)                                 |
| es构图操作符重载Python样例  | [README](examples/es/operator_overload/python/README.md)                              |
| es构图可选输入C++样例       | [README](examples/es/optional_input/cpp/README.md)                                    |
| es构图可选输入Python样例    | [README](examples/es/optional_input/python/README.md)                                 |
| es构图私有属性C++样例       | [README](examples/es/private_attributes/cpp/README.md)                                |
| es构图私有属性Python样例    | [README](examples/es/private_attributes/python/README.md)                             |
| es构图transformer C++样例   | [README](examples/es/transformer/cpp/README.md)                                       |
| es构图transformer Python样例| [README](examples/es/transformer/python/README.md)                                    |
| MatMul+Add融合为GEMM自定义pass样例  | [README](examples/fuison_pass/1_fuse_matmul_add_pass/readme.md)                |
| 删除加零操作的自定义pass样例         | [README](examples/fuison_pass/2_add_zero_pass/readme.md)                      |
| 拆分分组卷积的自定义pass样例         | [README](examples/fuison_pass/3_decompose_grouped_conv_to_splited_pass/readme.md)              |
| 推荐网络高性能推理样例        | [README](examples/recommendation/readme.md)                                           |
| 基于Onnx ResNet-50网络（单输入、单Batch）实现图片分类样例| [README](examples/acl/1_sample_resnet50_imagenet_classification/readme.md)  |

## GE关键技术介绍

`GE`提供了计算图优化、多流并行、内存复用和模型下沉等技术手段，使模型获得最优执行性能。关于`GE`关键技术的详细介绍，开发者可访问如下链接获取：

- [计算图优化](https://www.hiascend.com/zh/developer/techArticles/20240621-1)
- [多流并行](https://www.hiascend.com/zh/developer/techArticles/20240701-1)
- [内存复用](https://www.hiascend.com/zh/developer/techArticles/202407005-1)
- [模型下沉](https://www.hiascend.com/zh/developer/techArticles/20240715-1)
- [动态shape图调度加速](https://www.hiascend.com/zh/developer/techArticles/20250911-1)

## 贡献指南

本项目欢迎广大开发者体验并参与贡献，在参与社区贡献之前。请参见[cann-community](https://gitcode.com/cann/community)了解行为准则，进行CLA协议签署，了解源码仓的贡献流程，该仓详细介绍了如何参与CANN开源项目的贡献的前置条件，包括但不限于：
1. 如何提交PR
2. gitcode工作流
3. 流水线触发命令
4. 代码检视
5. 其他注意事项
详情可以参考[cann-community](https://gitcode.com/cann/community)。

除此之外，开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
2. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为“简单的bug修复”，亦可通过提交Issue进行方案讨论。
3. 提交pr时，请确保您的代码符合项目的代码规范，具体参考google的[开源代码规范](https://google.github.io/styleguide/)，包括但不限于：
   - 代码格式化
   - 注释规范
   - 变量命名规范
   - 函数命名规范
   - 类命名规范
   - 接口命名规范
   - 配置参数命名规范
   - 代码流程规范
4. 提交pr时，如果存在多个无效commit，建议您在提交pr前先进行rebase操作，合并多个commit为一个，以保持代码的简洁性和可读性，具体参考[git rebase](https://git-scm.com/docs/git-rebase)，同时，commit message也需要符合项目的代码规范，能够清晰地描述本次变更的意图和内容，格式为：<类型>: <简短描述>。 例如:

|类型|说明|示例|
|--|--|--|
|feat|新功能|feat: 添加用户注册功能|
|fix|修复 bug|fix: 修复登录态过期问题|
|docs|文档更新|docs: 更新 API 使用说明|
|style|代码格式调整（不影响逻辑）|style: 调整代码缩进|
|refactor|重构（非功能新增/修复）|refactor: 优化用户服务类结构|
|perf|性能优化|perf: 减少数据库查询次数|
|test|测试相关|test: 添加登录功能单元测试|
|chore|构建/工具链变更|chore: 更新 webpack 配置|
|ci|CI 配置相关|ci: 添加自动化测试流程|

开发者贡献场景主要包括：

- Bug修复

  如果您在本项目中发现了某些Bug，希望对其进行修复，欢迎您新建Issue进行反馈和跟踪处理。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Bug-Report|缺陷反馈` 类Issue对Bug进行描述，然后在评论框中输入“/assign”或“/assign @yourself”，将该Issue分配给您进行处理。


- 贡献新功能

  如果您在本项目中发现了某些功能缺失，希望对其进行新增，欢迎您新建Issue进行反馈和跟踪处理。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Requirement|需求建议` 类Issue对新增功能进行说明，并提供您的设计方案，
  然后在评论框中输入“/assign”或“/assign @yourself”，将该Issue分配给您进行跟踪实现。


- 文档纠错

  如果您在本项目中发现某些文档描述错误，欢迎您新建Issue进行反馈和修复。

  您可以按照[提交Issue/处理Issue任务](https://gitcode.com/cann/community#提交Issue处理Issue任务)指引新建 `Documentation|文档反馈` 类Issue指出对应文档的问题，然后在评论框中输入“/assign”或“/assign @yourself”，将该Issue分配给您纠正对应文档描述。
  
- 帮助解决他人Issue

  如果社区中他人遇到的问题您有合适的解决方法，欢迎您在Issue中发表评论交流，帮助他人解决问题和痛点，共同优化易用性。

  如果对应Issue需要进行代码修改，您可以在Issue评论框中输入“/assign”或“/assign @yourself”，将该Issue分配给您，跟踪协助解决问题。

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
      -DENABLE_PKG=ON
      -DASCEND_INSTALL_PATH=${ASCEND_HOME_PATH}
      -DASCEND_3RD_LIB_PATH=${THIRD_LIB_PATH}
      ```
      `ASCEND_HOME_PATH`为[配置环境变量](#env_set)后存在的变量，表示CANN开发套件包安装后的文件存储路径。

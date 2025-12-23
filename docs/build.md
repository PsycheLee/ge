# 源码构建

## 环境准备

GE支持源码编译，在源码编译前，请根据如下步骤完成相关环境准备。

> 注意：容器部署场景下，创建Docker容器时请添加`SYS_PTRACE`权限，以支持[本地验证](#本地验证utst)时的内存泄漏检测功能。 
>
> 命令示例：`docker run --cap-add SYS_PTRACE`

1. **安装依赖**

   以下所列为GE源码编译用到的依赖，请注意版本要求。

   - GCC >= 7.5.0，最高不超过gcc10 （建议7.5.0）

   - Python3 >= 3.9.x

     除了CANN开发套件包需要的Python依赖外，还需要额外安装coverage，并将Python3的bin路径添加到PATH环境变量中，命令示例如下：

     ```bash
     pip3 install coverage
     # 修改下面的PYTHON3_HOME为实际的PYTHON安装目录
     export PATH=$PATH:$PYTHON3_HOME/bin
     ```

   - CMake >= 3.16.0 (建议使用3.20.0版本)

     ```bash
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install cmake
     ```

   - ccache

     compile cache为编译器缓存优化工具，用于加快二次编译速度。

     ```bash
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install ccache
     ```

   - bash >= 5.1.16

     由于测试用例开启了地址消毒，代码中执行system函数会触发低版本的bash被地址消毒检查出内存泄露。

     ```bash
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install bash
     ```

   - asan：编译asan版本软件包或编译ut/st时使用，用于内存错误检测。

     ```
      # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
      # 以gcc 7.5.0版本为例，其他版本请安装对应版本asan，如gcc 9.5.0需要修改为libasan6
      sudo apt-get install libasan4
     ```

   - pybind11 >= 2.13.6

     ```bash
     # 如果本地存在多个python版本，请保证安装到编译使用的python中
     pip3 install "pybind11==2.13.6"
     ```

   - graph-easy（可选）

     用于绘制简易的ASCII流程图，在日志中输出直观的图结构。

     ```bash
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt-get install libgraph-easy-perl
     ```
   - autoconf/automake/libtool/gperf

     安装编译三方库时依赖的构建工具链。
     
     ```bash
     # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
     sudo apt install autoconf automake libtool gperf
     ```
   - setuptools/wheel

     ```bash
     # python代码生成wheel包依赖
     pip3 install setuptools wheel
     ```

2. **安装社区版CANN Toolkit包**

   根据实际环境，下载对应`Ascend-cann-toolkit_${cann_version}_linux-${arch}.run`包，下载链接为[toolkit x86_64包](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/x86_64/Ascend-cann-toolkit_8.5.0-beta.1_linux-x86_64.run)、[toolkit aarch64包](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/aarch64/Ascend-cann-toolkit_8.5.0-beta.1_linux-aarch64.run)。

   ```bash
   # 确保安装包具有可执行权限
   chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run 
   # 安装命令(其中--install-path为可选)
   ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --full --force --install-path=${install_path}
   ```

   -   $\{cann\_version\}：表示CANN包版本号。
   -   $\{arch\}：表示CPU架构，如aarch64、x86\_64。
   -   $\{install\_path\}：表示指定安装路径，可选，默认安装在/usr/local/Ascend目录，指定路径安装时，指定的路径权限需设置为755。

3. **配置环境变量**

   根据实际场景，选择合适的命令：

   ```bash
   # 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}） 
   source /usr/local/Ascend/cann/set_env.sh
   # 指定路径安装# 
   source ${install_path}/cann/set_env.sh
   ```

4. **下载源码**

   开发者可通过如下命令下载本仓源码：

   ```bash
   # 下载项目源码，以master分支为例 
   git clone https://gitcode.com/cann/ge.git
   cd ge
   ```

## 编译

`GE`提供一键式编译能力，进入代码仓根目录，可通过如下命令进行编译：

```bash
bash build.sh --pkg --<pkg_type> --cann_3rd_lib_path=${THIRD_LIB_PATH}
```
  - --pkg（必选）：表示编译子包。
  - --pkg_type（可选）：表示子包类型，取值包括`ge_compiler`、`ge_executor`与`dflow`，不同编译参数编译不同子包，不设置则同时编译三种子包。
  - --cann_3rd_lib_path（可选）：`build.sh`脚本默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置；如果目录下不存在对应的三方库，首次编译时会下载并编译到该目录，后续编译指定该目录时可以节省三方库的下载和编译时间。

更多编译参数可以通过`bash build.sh -h`查看；编译成功后，会在`build_out`目录下生成`cann-<component>_<version>_<arch>.run`软件包。

- \<component>表示子包名称，取值包括ge-compiler、ge-executor与dflow-executor。
- \<version>表示版本号。
- \<arch>表示操作系统架构，取值包括x86_64与aarch64。

## 本地验证（UT/ST）

编译完成后，用户可以进行开发者测试。

- 编译执行`UT`测试用例：

  ```bash
  #编译执行所有的UT测试用例
  bash tests/run_test.sh --ut --cann_3rd_lib_path=${THIRD_LIB_PATH}
  #编译执行特定的UT测试用例
  bash tests/run_test.sh --ut=${TARGET} --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ```

    - --cann_3rd_lib_path（可选）：默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。
    - --ut（必选）：可以指定`${TARGET}`编译特定对象的ut测试用例，取值可通过`bash tests/run_test.sh -h`查看。

- 编译执行`ST`测试用例：

  ```shell
  #编译执行所有的ST测试用例
  bash tests/run_test.sh --st --cann_3rd_lib_path=${THIRD_LIB_PATH}
  #编译执行特定的ST测试用例
  bash tests/run_test.sh --st=${TARGET} --cann_3rd_lib_path=${THIRD_LIB_PATH}
  ```

    - --cann_3rd_lib_path（可选）：默认从`./output/third_party`下查找三方库，若指定了其他生成三方库的目录，可以通过`--cann_3rd_lib_path=<指定的三方库路径>`选项做配置。
    - --st（必选）：可以指定`${TARGET}`编译特定对象的ut测试用例，取值可通过`bash tests/run_test.sh -h`查看。

`UT/ST`测试用例编译输出目录为`build_ut`和`build_st`，如果想清除历史编译记录，可执行如下操作：

```bash
rm -rf build_ut/ build_st/ output/ build/ build_out/
```

注：`tests/run_test.sh`脚本支持的详细命令参数可通过`bash tests/run_test.sh -h`查看。


## 安装与卸载

- 安装

  本地验证完成后，可执行如下命令安装编译生成的`GE`软件包，执行安装命令时，请确保安装用户对软件包具有可执行权限。

  ```shell
  ./cann-<component>_<version>_<arch>.run --full
  ```

  请注意：此处的安装路径（无论默认还是指定）需与前面安装toolkit包时的路径保持一致。安装完成后，用户编译生成的`GE`软件包会替换已安装CANN开发套件包中的`GE`相关软件。

- 卸载

  若您想卸载安装的`cann-<component>_<version>_<arch>.run`软件包，可执行如下命令。

  ```shell
  ./cann-<component>_<version>_<arch>.run --uninstall --install-path=${install_path}
  ```

  执行时需要将上述命令中的软件包名称替换为实际的自定义`cann-<component>_<version>`软件包名称。

安装完成后，可以参考[样例执行](../examples/README.md)运行样例。


## 附录

### CLion配置

若开发者使用IDE CLion编译源码并执行测试用例，编译执行前需要进行如配置：
1. 在菜单栏选择“File -> Settings”，进入“Settings”配置页面。
2. 在“Settings”窗口左侧选择“Build,Execution,Deployment -> CMake”，进入“CMake”配置界面。
3. 在“CMake”配置界面进行如下配置。
    - Build type，设置为“GCOV”。
    - CMake options，设置为如下值：
      ```bash
      -DENABLE_OPEN_SRC=True
      -DENABLE_METADEF_UT=True
      -DENABLE_PKG=ON
      -DASCEND_INSTALL_PATH=<CANN开发套件包安装目录>
      -DASCEND_3RD_LIB_PATH=<指定的三方库路径>
      ```
      关于`CANN开发套件包安装目录`的取值说明请参见[环境准备](#环境准备)。
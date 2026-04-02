# 源码构建

## 1. 环境准备

本项目支持源码编译，在源码编译前，需要确保已经安装CANN软件（Ascend-cann-toolkit和Ascend-cann-ops（可选）），若运行样例，还需要安装NPU驱动和固件。

软件安装方式请根据如下描述进行选择：

| 安装方式       | 说明                                                         | 使用场景                                                     |
| :------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| 使用WebIDE安装 | WebIDE可提供在线直接运行的昇腾环境，当前可提供单机算力，默认安装最新商发版CANN软件包（目前是CANN 8.5.0）和固件/驱动包。 | 适用于没有昇腾设备的开发者。                                 |
|  Docker  | Docker镜像是一种高效部署方式，一键部署CANN包和必备依赖。<br>当前OS仅支持Ubuntu操作系统。 |适用于快速搭建编译构建环境的开发者。<br>**暂不支持docker容器作为运行环境使用。**|
| 手动安装软件包 | -                                                            | 适用有昇腾设备，想体验手动安装CANN包或体验最新master分支能力的开发者。 |

### 方式一：使用WebIDE安装

对于无环境的用户，可直接使用WebIDE开发平台，即“**算子一站式开发平台**”，该平台为您提供在线可直接运行的昇腾环境，环境中已安装必备的软件包，无需手动安装。更多关于开发平台的介绍请参考[LINK](https://gitcode.com/org/cann/discussions/54)。

1. 进入开源项目，单击“`云开发`”按钮，使用已认证过的华为云账号登录。若未注册或认证，请根据页面提示进行注册和认证。

   <img src="./figures/cloudIDE.png" alt="云平台"  width="750px" height="90px">

2. 根据页面提示创建并启动云开发环境，单击“`连接 > WebIDE`”进入算子一站式开发平台，开源项目的资源默认在`/mnt/workspace`目录下。

   <img src="./figures/webIDE.png" alt="云平台"  width="1000px" height="150px">

### 方式2：Docker部署

对于不依赖昇腾设备的开发者，若您想快速搭建编译构建环境，可使用Docker镜像部署。

> **说明**：<br>· 镜像文件比较大，下载需要一定时间，请您耐心等待。关于docker命令的选项介绍可通过`docker --help`查询。<br>· 暂不支持docker容器作为运行环境使用。

1.**下载镜像**

- 步骤1：以root用户登录宿主机。确保宿主机已安装Docker引擎（版本1.11.2及以上）。
- 步骤2：从[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)拉取已预集成CANN软件包及开发所需依赖的镜像。命令如下，根据实际架构选择：

    ```bash
    # 示例：拉取ARM架构的CANN开发镜像
    docker pull --platform=arm64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops
    # 示例：拉取X86架构的CANN开发镜像
    docker pull --platform=amd64 swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops
    ```

2.**运行Docker**
拉取镜像后，需要以特定参数启动容器，以便容器内能访问宿主设备。

```bash
docker run --name image_env -it -u root --privileged=true -v /home/image/:/home/image swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops /bin/bash
```
| 参数 | <div style="width:350px">说明</div> | 注意事项 |
| :--- | :--- | :--- |
| `--name image_env` | 为容器指定名称，便于管理。 | 可选（取值可自定义）。 |
| `-it` | `-i`（交互式）和 `-t`（分配伪终端）的组合参数。 | 必选 |
| `-u root` | 以 root（管理员）身份进入容器。 | 建议 |
| `--privileged=true` | 开启容器最高特权模式。 | 建议 |
| `-v /home/image/:/home/image` | 目录挂载（最常用功能）<br>左边 /home/image/：本机（宿主机）的文件夹<br>右边 /home/image：容器里面的文件夹。 | 建议（地址修改为自定义地址） |
| `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.10-ops` | 指定要运行的Docker镜像。 | 必选，请确保此镜像名和标签（tag）与你通过`docker pull`拉取的镜像完全一致。 |
| `/bin/bash` | 容器启动后立即执行的命令。 | 必选 |

3.**初始化环境**
进入容器后，执行以下命令初始化环境：

```bash
git clone https://gitcode.com/cann/ge.git && cp ge/scripts/init_env.sh ./ && rm -rf ge && bash init_env.sh
```

### 方式三：手动安装软件包

1. **安装驱动与固件（可选，仅运行[样例](../examples/README.md)依赖）**

    驱动与固件的下载和安装操作请参考《[CANN软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstWizard)》中“准备软件包”和“安装NPU驱动和固件”章节。驱动与固件是运行样例依赖，若仅编译环境，可以不安装。

2. **安装CANN包**    

   **场景1：体验master版本能力或基于master版本进行开发**

     请单击[下载链接](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master)获取最新时间版本，并根据产品型号和环境架构下载对应包。安装命令如下，更多指导请参考[CANN软件安装指南](https://www.hiascend.com/document/redirect/CannCommunityInstWizard)。

     1. 安装CANN Toolkit开发套件包。

        ```bash
        # 确保安装包具有可执行权限
        chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run
        # 安装命令
        /Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install    --install-path=${install_path}
        ```

        - `${cann_version}`：表示CANN包版本号。
        - `${arch}`：表示CPU架构，如`aarch64`、`x86_64`。
        - `${install_path}`：表示指定安装路径，需要与Toolkit包安装在相同路径，root用户默认安装在`/usr/local/Ascend`目录。
    
     2. 安装CANN ops算子包（可选，仅运行[样例](../examples/README.md)依赖）。

        ```bash
        # 确保安装包具有可执行权限
        chmod +x Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run
        # 安装命令
        ./Ascend-cann-${soc_name}-ops_${cann_version}_linux-${arch}.run     --install --install-path=${install_path}
        ```

        其中`${soc_name}`表示NPU型号名称。

   **场景2：体验已发布版本能力或基于已发布版本进行开发**

    如果您想体验**官网正式发布的CANN包**能力，请访问[CANN官网下载中心](https://www.hiascend.com/cann/download)，选择对应版本CANN软件包（仅支持CANN 8.5.0及后续版本）进行安装。   


## 2. 环境验证

安装完CANN包后，需验证环境是否正常。

```bash
# 查看CANN Toolkit的version字段提供的版本信息（默认路径安装），<arch>表示CPU架构（aarch64或x86_64）。WebIDE场景下，请将/usr/local替换为/home/developer。
cat /usr/local/Ascend/cann/<arch>-linux/ascend_toolkit_install.info
# 查看CANN ops的version字段提供的版本信息（默认路径安装），<opsname>表示待查询的ops子包的名称，请用户根据实际安装路径替换。WebIDE场景下，请将/usr/local替换为/home/developer。
cat /usr/local/Ascend/cann/<arch>-linux/ascend_ops_install.info
```

## 3. 环境变量配置

根据实际场景，选择合适的命令：

  ```bash
  # 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}） 
  source /usr/local/Ascend/cann/set_env.sh
  # 指定路径安装
  source ${install_path}/cann/set_env.sh
  ```

## 4. 源码编译

### 4.1 下载源码

开发者可通过如下命令下载本仓源码：

  ```bash
  # 下载项目源码，以master分支为例 
  git clone https://gitcode.com/cann/ge.git
  ```

### 4.2 安装依赖

#### 安装依赖

   以下所列为GE源码编译用到的依赖，请注意版本要求。

- GCC >= 7.3.x

- Python3 >= 3.9.x

  除了CANN开发套件包需要的Python依赖外，还需要额外安装coverage，并将Python3的bin路径添加到PATH环境变量中，命令示例如下：

  ```bash
  pip3 install coverage
  # 修改下面的PYTHON3_HOME为实际的PYTHON安装目录
  export PATH=$PATH:$PYTHON3_HOME/bin
  ```

- CMake >= 3.16.0 （建议使用3.20.0版本）

- bash >= 5.1.16 

- ccache/asan/autoconf/automake/libtool/gperf/lcov/libasan/patch/graph-easy(其中graph-easy可选)

  ```bash
  # Ubuntu/Debian操作系统安装命令示例如下，其他操作系统请自行安装
  # asan以gcc 7.5.0版本为例安装的是libasan4，其他版本请安装对应版本asan
  sudo apt-get install cmake ccache bash lcov libasan4 autoconf automake libtool gperf libgraph-easy-perl patch
  ```

- 安装Python其他依赖

  ```bash
  ## 进入项目源码根目录，执行安装命令
  cd ge
  pip3 install -r requirements.txt
  ```

#### 检查编译环境

安装完成后，建议执行环境检查脚本，确认当前环境是否满足编译要求。

```bash
bash scripts/check_env.sh
```

检查结果说明如下：

| 状态          | 含义                         | 处理建议                 |
| ------------- | ---------------------------- | ------------------------ |
| **[PASS]**    | 检查通过                     | 无需处理                 |
| **[WARNING]** | 非关键依赖缺失或版本存在偏差 | 建议修复，不影响核心编译 |
| **[ERROR]**   | 关键依赖缺失或版本不兼容     | 必须修复，否则无法编译   |

> [!NOTE] 注意
> 环境检查脚本中所有的检查项和版本约束严格来源于 docs/build.md 和 requirements.txt，如文档和依赖更新，请同步修改[脚本](../scripts/check_env.sh)。

### 4.3 编译

> [!NOTE] 注意
> 若您的编译环境无法访问网络，由于无法通过`git`指令下载代码，须在联网环境中下载源码及三方库依赖后，手动上传至目标环境，参见[离线编译指导](offline_compile.md)。 
> 若您的编译环境可以访问网络，通过`git`指令下载代码后，编译过程中将自动下载开源第三方软件。

若您的编译环境可以访问网络，或已经完成[离线编译指导](offline_compile.md)，`GE`提供一键式编译能力，进入代码仓根目录，可通过如下命令进行编译：

  ```bash
  bash build.sh --<pkg_type>
  ```

--\<pkg_type>（可选）：表示子包类型，取值包括`ge_compiler`、`ge_executor`与`dflow`，不同编译参数编译不同子包，不设置则同时编译三种子包。

更多编译参数可以通过`bash build.sh -h`查看；编译成功后，会在`build_out`目录下生成`cann-<component>_<version>_<arch>.run`软件包。

- `<component>`表示子包名称，取值包括ge-compiler、ge-executor与dflow-executor。
- `<version>`表示版本号。
- `<arch>`表示操作系统架构，取值包括x86_64与aarch64。

### 4.4 本地验证（UT/ST）

> [!NOTE] 注意
> 若您的编译环境无法访问网络，请确保已经完成了[4.3 编译](#4.3-编译)章节中的[离线编译指导](offline_compile.md)。

编译完成后，用户可以进行开发者测试。 

- 编译执行`UT`测试用例：

  ```bash
  #编译执行所有的UT测试用例
  bash tests/run_test.sh --ut
  #编译执行特定的UT测试用例（推荐）
  bash tests/run_test.sh --ut=${TARGET}
  ```

  --ut（必选）：可以指定`${TARGET}`编译特定对象的ut测试用例，取值可通过`bash tests/run_test.sh -h`查看。

- 编译执行`ST`测试用例：

  ```bash
  #编译执行所有的ST测试用例
  bash tests/run_test.sh --st
  #编译执行特定的ST测试用例（推荐）
  bash tests/run_test.sh --st=${TARGET}
  ```

  --st（必选）：可以指定`${TARGET}`编译特定对象的st测试用例，取值可通过`bash tests/run_test.sh -h`查看。

- 统计代码覆盖率:

  使用 `tests/run_test.sh` 脚本的 `-c` 参数可以在测试用例运行过程中生成代码覆盖率统计文件。

  **前置条件**：
  - 确保 `lcov` 工具已正确安装
  - 编译运行环境上的 `gcc` 和 `gcov` 必须是配套版本

  **使用方法**：

  ```bash
  bash tests/run_test.sh -c [其他参数]
  ```

  **输出位置**：生成的覆盖率文件位于代码根目录下的 `cov/` 目录中。

- 清理产物：

  `UT/ST`测试用例编译输出目录为`build_ut`和`build_st`，如果想清除历史编译记录，可执行如下操作：

  ```bash
  rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/
  ```

> [!NOTE]说明
> `tests/run_test.sh`脚本支持的详细命令参数可通过`bash tests/run_test.sh -h`查看。

### 4.5 安装与卸载

- 安装

  本地验证完成后，可执行如下命令安装编译生成的`GE`软件包，执行安装命令时，请确保安装用户对软件包具有可执行权限。

  ```shell
  ./cann-<component>_<version>_<arch>.run --full --install-path=${install_path}
  ```

  > [!CAUTION]注意
  > * 此处的安装路径（无论默认还是指定）需与前面安装toolkit包时的路径保持一致。安装完成后，用户编译生成的`GE`软件包会替换已安装CANN开发套件包中的`GE`相关软件。
  > * `cann-dflow-executor_<version>_<arch>.run`软件包仅在使用[dflow特性](https://hiascend.com/document/redirect/CannCommunityDataflow)时需要，若仅使用GE图编译和执行功能，可选择不安装。该包中含有`cann-udf-compat.tar.gz`(UDF兼容升级包)，会在业务启动时加载至Device侧，加载过程中驱动默认会进行安全验签，以确保包的可信性。开发者通过本仓源码自行编译产生的`cann-udf-compat.tar.gz`不含签名头，因此必须关闭驱动的安全验签机制才能使用。  
      关闭验签方式：  
      关闭验签功能依赖Ascend NPU驱动软件包（Ascend HDK 25.5.T2.B001及以上版本），可以通过该Ascend HDK配套的npu-smi工具查询版本和关闭验签，详见[查询基本信息](https://support.huawei.com/enterprise/zh/doc/EDOC1100540362/4a8adb57?idPath=23710424|251366513|254884019|261408772|252764743)，[设置自定义验签能力使能状态](https://support.huawei.com/enterprise/zh/doc/EDOC1100540362/3152813c?idPath=23710424|251366513|254884019|261408772|252764743)，[设置验签模式](https://support.huawei.com/enterprise/zh/doc/EDOC1100540362/a484ba7b?idPath=23710424|251366513|254884019|261408772|252764743)命令文档，需要以root用户在物理机上执行（由于权限问题，WebIDE暂不支持）。  
      以device 0为例 （其中 -i 后面的参数是device id）：  
      npu-smi info     # 查询基本信息，包含驱动版本  
      npu-smi set -t custom-op-secverify-enable -i ***0*** -d 1     # 使能自定义验签  
      npu-smi set -t custom-op-secverify-mode -i ***0*** -d 0      # 设置成"关闭验签模式"

- 卸载

  若您想卸载安装的`cann-<component>_<version>_<arch>.run`软件包，可执行如下命令。

  ```shell
  ./cann-<component>_<version>_<arch>.run --uninstall --install-path=${install_path}
  ```

  执行时需要将上述命令中的软件包名称替换为实际的自定义`cann-<component>_<version>`软件包名称。

安装完成后，可以参考[样例执行](../examples/README.md)运行样例。

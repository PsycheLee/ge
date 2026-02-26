# 样例使用指导

## 功能描述

该样例用于指导如何根据AIR格式的Qwen3离线网络，实现LLM模型的加载、执行和获取执行结果等。

在该样例中：
1.  使用atc工具将AIR格式的Qwen3模型转换为om格式的离线模型。
2.  加载离线模型om文件，输入指定的问题，执行模型并获取结果。

## 目录结构

```
├── model
│   ├── qwen.om                         // AIR Qwen3网络的模型文件, 需要按指导获取atc转换后的om文件, 放到model目录下

├── scripts
│   ├── build.sh                        // sample编译脚本
│   ├── run.sh                          // sample运行脚本

├── src
│   ├── acl.json                        // 系统初始化的配置文件
│   ├── CMakeLists.txt                  // 编译配置脚本
│   ├── sample_qwen_llm.cpp             // 主函数，图片分类功能的实现文件

├── CMakeLists.txt                      // 编译脚本，调用src目录下的CMakeLists文件
```

## 环境要求

- 已完成[昇腾AI软件栈在开发环境上的部署](https://www.hiascend.com/document/redirect/CannCommunityInstSoftware)

## 实现步骤

1.  以运行用户登录开发环境。

2.  下载代码并上传至环境后，请先进入根目录下"examples/acl/2_sample_qwen_llm"样例目录。

    请注意，下文中的样例目录均指"examples/acl/2_sample_qwen_llm"目录。

3.  准备Qwen模型。
    1.  获取Qwen AIR格式模型。

        您可以从以下链接中获取Qwen网络的模型文件，并以运行用户将获取的文件上传至开发环境的"样例目录/model"目录下。如果目录不存在，需要自行创建。

        -   Qwen网络的模型文件（\*.air）：单击[Link](https://xxx)下载该文件。

    2.  将Qwen原始模型转换为适配昇腾AI处理器的离线模型（\*.om文件）。

        切换到样例目录，执行如下命令(以Atlas A2系列产品为例)：

        ```
        atc xxx
        ```

        -   --model：原始模型文件路径。
        -   --framework：原始框架类型。0：表示Caffe；1：表示MindSpore；3：表示TensorFlow；5：表示ONNX。
        -   --soc\_version：昇腾AI处理器的版本。版本获取可参考[Link](https://hiascend.com/document/redirect/CannCommunityAtcSocVersion)。
        -   --output\_type：指定输出的数据类型为float32。
        -   --output：生成的qwen.om文件存放在“样例目录/model“目录下。建议使用命令中的默认设置，否则在编译代码前，您还需要修改sample\_qwen\_llm.cpp 中的omModelPath参数值。

            ```
            ret = sampleQwen.PrepareModel("../model/qwen.om");
            ```

## 构建验证

1.  以运行用户登录开发环境。

2.  请先进入根目录下"examples/acl/2_sample_qwen_llm"样例目录。

    请注意，下文中的样例目录均指"examples/acl/2_sample_qwen_llm"目录。

3. 设置环境变量，配置程序编译依赖的头文件与库文件路径。

    设置以下环境变量后，编译脚本会根据"{DDK_PATH}环境变量值/include/"目录查找编译依赖的头文件，根据{NPU_HOST_LIB}环境变量指向的目录查找编译依赖的库文件。

    **注意**，在配置{NPU_HOST_LIB}环境变量时，需使用的"devlib"目录下*.so库，确保在编译基于AscendCL接口的应用程序时，不依赖其它组件（例如Driver）的*.so库，编译成功后，运行应用程序时，系统会根据LD_LIBRARY_PATH环境变量查找“Ascend-cann-toolkit安装目录/lib64”目录下的*.so库，同时会自动链接到所依赖的其它组件的*.so库。

    -   配置示例如下所示：

        ```
        # toolkit默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
        export DDK_PATH=/usr/local/Ascend/cann
        export NPU_HOST_LIB=$DDK_PATH/devlib
        # toolkit指定路径安装，${install_path}为toolkit的安装目录。
        export DDK_PATH=${install_path}/cann
        export NPU_HOST_LIB=$DDK_PATH/devlib
        ```

4.  切换到"样例目录/scripts",编译程序。

    ```
    bash build.sh
    ```

5.  运行程序
    ```
    bash run.sh
    ```

6.  执行结果

执行成功后，在屏幕上的关键提示信息示例如下：


**说明：**

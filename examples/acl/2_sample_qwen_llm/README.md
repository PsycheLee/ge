# 样例使用指导

## 功能描述

该样例用于指导如何根据air格式的Qwen3离线网络，实现LLM模型的加载、执行和获取执行结果等。

在该样例中：
1.  使用atc工具将AIR格式的Qwen3模型转换为om格式的离线模型。
2.  加载离线模型om文件，输入指定的问题，执行模型并获取结果。
3.  注意本样例不涉及如何获得air格式的离线网络，如何导出离线网络可以参见：[torchair Dynamo导图功能](https://gitcode.com/Ascend/torchair/blob/master/docs/zh/context/Dynamo%E5%AF%BC%E5%9B%BE%E5%8A%9F%E8%83%BD.md)。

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
│   ├── sample_qwen_llm.cpp             // 主函数，LLM推理的实现文件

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

        -   Qwen网络的模型文件（llm_model.tar.gz）：单击[Link](https://xxx)下载该文件。
        -   解压模型到"样例目录/model/":
        ```
        cd "样例目录/model"
        tar -xzvf llm_model.tar.gz
        ```

    2.  将Qwen原始模型转换为适配昇腾AI处理器的离线模型（\*.om文件）。

        切换到"样例目录/model", 执行模型转换脚本：

        ```
        cd "样例目录/model"
        atc \
        --model=./llm_model/llm.air \
        --output=./qwen \
        --soc_version=Ascend910B4-1 \
        --framework=1 \
        --precision_mode=must_keep_origin_dtype \
        --op_select_implmode=high_precision \
        --external_weight=0 \
        --output_type=FP32 \
        --log=error
        ```

        -   --model：原始模型文件路径。
        -   --output：生成的qwen.om文件存放在"样例目录/model"目录下。建议使用命令中的默认设置，否则在编译代码前，您还需要修改sample\_qwen\_llm.cpp 中的omModelPath参数值。

            ```
            ret = sampleQwen.PrepareModel("../model/qwen.om");
            ```
        -   --soc\_version：昇腾AI处理器的版本。版本获取可参考[Link](https://hiascend.com/document/redirect/CannCommunityAtcSocVersion)。
        -   --framework：原始框架类型。0：表示Caffe；1：表示air离线模型；3：表示TensorFlow；5：表示ONNX。
        -   --precision_mode：设置模型精度转换策略，must_keep_origin_dtype表示强制保持原始数据类型。
        -   --op_select_implmode：指定算子实现模式，high_precision表示优先保证计算精度。
        -   --external_weight：是否将权重与模型分离存储，0表示权重内嵌在 .om 文件中
        -   --output_type：指定输出tensor的数据类型。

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

4.  切换到"样例目录/scripts", 编译程序。

    ```
    bash build.sh
    ```

5.  运行程序
    ```
    bash run.sh
    ```

6.  执行结果

执行成功后，在屏幕上的关键提示信息示例如下：
```
[root@localhost scripts]# bash run.sh
[INFO] The sample starts to run
[INFO]  SAMPLE start to execute.
[INFO]  acl init success
[INFO]  set device success
[INFO]  create context success
[INFO]  create stream success
[INFO]  load model ../model/qwen.om success.
[INFO]  Start to Process.
[INFO]  The first five inputs information:
[INFO]    Input[0], tensorName=arg0_1, size=30720 bytes, dtype=3, format=0, dims=3 1 2560
[INFO]    Input[1], tensorName=arg1_1, size=4784 bytes, dtype=3, format=0, dims=1196
[INFO]    Input[2], tensorName=arg2_1, size=20971520 bytes, dtype=0, format=0, dims=1 2560 2048
[INFO]    Input[3], tensorName=arg3_1, size=2560 bytes, dtype=12, format=0, dims=1 2560
[INFO]    Input[4], tensorName=arg16_1, size=4898816 bytes, dtype=27, format=0, dims=1196 2048
[INFO]  Start to execute model.
[INFO]  The first five outputs information:
[INFO]    Output[0], tensorName=output_0_Cast_134_0, size=8 bytes, dtype=9, format=2, dims=1 1
[INFO]    Output[1], tensorName=output_1_MatMul_196_to_v3_0, size=777912320 bytes, dtype=27, format=2, dims=1 2560 151936
[INFO]    Output[2], tensorName=output_2_RotaryMul_1_0, size=5242880 bytes, dtype=27, format=0, dims=1 8 2560 128
[INFO]    Output[3], tensorName=output_3_RotaryMul_3_0, size=5242880 bytes, dtype=27, format=0, dims=1 8 2560 128
[INFO]    Output[4], tensorName=output_4_RotaryMul_5_0, size=5242880 bytes, dtype=27, format=0, dims=1 8 2560 128
[INFO]  predicted_token_id: xxxx
[INFO]  SAMPLE PASSED.
```
# 样例使用指导

## 功能描述

本样例为删除加零操作的自定义pass样例，使用[atc工具](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha003/devaids/atctool/atlasatc_16_0005.html)
离线编译模型演示框架如何调用自定义算子完成图优化。
本样例使用eager style api和融合接口实现。

## 目录结构

```
├── src
│   ├──add_zero_pass.cpp         // pass实现文件 
├── CMakeLists.txt               // 编译脚本
├── data         
|   ├──torch_gen_onnx.py         // torch脚本用于导出onnx
|—— gen_es_api
|   |——temp                      // 临时目录，待头文件发布后删除
|   |    |——compliant_node_builder.h
|   |    |——es_c_graph_builder.h
|   |    |——es_c_tensor_holder.h
|   |——CMakeLists.txt            // 生成eager style api的编译脚本
```

## 环境要求

- 操作系统及架构：CentOS x86系统、CentOS aarch64系统、Euleros x86系统、Euleros aarch64系统
- 编译器：gcc7及以上
- 芯片：all
- 使用python及其依赖库版本：python>=3.8 、pytorch>=2.1
- 已完成[昇腾AI软件栈在开发环境上的部署](https://www.hiascend.com/cann)

## 实现步骤

1. 定义类`AddZeroPass`继承`PatternFusionPass`。
2. 重写基类`PatternFusionPass`中的3个函数：
   - `PatternGraphs`定义匹配模板，用于在整图中获取与该模板相同的拓扑。
   - `MeetRequirements`对模板匹配到的拓扑进行筛选。
   - `Replacement`定义替换部分。
3. 注册`AddZeroPass`为自定义融合pass，执行阶段为BeforeInferShape。


## 自定义pass动态库编译

假设ATC或FwkACLlib的安装目录为INSTALL_PATH, 例如`/home/HwHiAiUser/Ascend/ascend-toolkit/`

1. 根据实际情况修改**CMakeLists.txt**文件中的如下信息。

    - ASCEND_PATH：指定到ATC或FwkACLlib的安装目录，到latest一级，例如`${INSTALL_PATH}/latest`， `${INSTALL_PATH}`请替换相关软件包的实际安装路径。

    - target_include_directories：需要包含的头文件，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加头文件时，在示例下方直接增加行即可，注意不要删除原有项目。如果网络中有自定义算子，请增加自定义算子的原型定义头文件。

    - target_link_libraries：需要链接的库，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加链接库时，在示例下方直接增加行即可，注意不要删除原有项目。

      > 禁止链接软件包中的其他so，否则后续升级可能会导致兼容性问题。

2. 执行如下命令 生成eager style api

   依次执行:

   ```
   mkdir build && cd build
   cmake ..
   make generate_es_api
   ```
   执行后，在**build**目录下产生generated_ops目录，内含es构图api的头文件及源码

3. 执行如下命令生成es api对应的so，并拷贝到run包安装路径下
   注意：此为临时步骤，待run包中发布了es api so，该步骤可删除
   ```
   make esb_generated_shared
   ```
   编译完成后，在**build**/gen_es_api目录下生成libesb_generated_shared.so
   将so拷贝到ASCEND_PATH下lib64目录下
   ```
   cp gen_es_api/libesb_generated_shared.so ${ASCEND_PATH}/x86_64-linux/lib64
   ln -sf ${ASCEND_PATH}/x86_64-linux/lib64/libesb_generated_shared.so ${ASCEND_PATH}/compiler/lib64/libesb_generated_shared.so
   ```
   若为arm环境，目标路径调整为
   ```
   cp gen_es_api/libesb_generated_shared.so ${ASCEND_PATH}/aarch64-linux/lib64
   ln -sf ${ASCEND_PATH}/aarch64-linux/lib64/libesb_generated_shared.so ${ASCEND_PATH}/compiler/lib64/libesb_generated_shared.so
   ```
   
4. 执行如下命令编译自定义pass so，并将编译后的动态库文件libadd_zero_pass.so拷贝到自定义融合pass目录下，其中“xxx”为用户自定义目录。
   ```
   make && cp ./libadd_zero_pass.so ${ASCEND_PATH}/opp/vendors/xxx/custom_fusion_passes/libadd_zero_pass.so
   ```
   
## 验证

1. 配置环境变量。

    - 以运行环境上安装分包为例，如“CANN-compiler*.run”,“CANN-runtime*.run”包，环境变量设置如下：

      ```
      source ${ASCEND_PATH}/bin/setenv.bash
      ```

2. 使用ATC离线推理。

    - 设置环境变量，dump出编译过程中的模型图：
      ```
      export DUMP_GE_GRAPH=1
      ```
    - 进入data目录执行.py文件导出onnx：
      ```
      python torch_gen_onnx.py
      ```
    - 执行结束后，在data目录下生成.onnx格式的模型文件，名称为model.onnx。
    - 执行ATC工具命令，`soc_version`请根据实际环境修改：
      ```
      atc --model=./model.onnx --framework=5 --soc_version=xxx --output=./model
      ```
      > 更多有关ATC工具请点击[此处](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha003/devaids/atctool/atlasatc_16_0005.html)
    - 日志中出现如下打印：
      ```
      Define pattern for AddZeroPass
      Define MeetRequirements for AddZeroPass
      Define replacement for AddZeroPass
      ```

3. 在线推理
   - 设置环境变量，dump出编译过程中的模型图：
      ```
      export DUMP_GE_GRAPH=1
      ```
   - 进入data目录执行.py文件进行在线推理：
      ```
      python torch_forward.py
      ```  
   - 日志中出现如下打印：
     ```
     Define pattern for AddZeroPass
     Define MeetRequirements for AddZeroPass
     Define replacement for AddZeroPass
     ```

4. 查看运行结果

   - 执行完成后，目录下生成一系列.pdtxt文件。
      对比以下dump图：
     - `ge_onnx_xxxxx_PreRunBegin.pdtxt`执行前dump图
     - `ge_onnx_xxxxx_RunCustomPassBeforeInferShape.pdtxt`执行InferShape前的自定义pass dump图
     
   可以发现模型已按预期优化，即加零节点被删除。


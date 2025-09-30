# 样例使用指导<a name="ZH-CN_TOPIC_0345664697"></a>

## 功能描述<a name="section5991635456363"></a>

本样例为MatMul+Add融合为GEMM自定义pass样例，使用TF在线推理演示框架如何调用自定义pass完成图优化。
本样例使用eager style api和融合接口实现

## 目录结构<a name="section7668345634665"></a>

```
├── src
│   ├──fuse_matmul_add_pass.cpp  // pass实现文件 
├── CMakeLists.txt               // 编译脚本
├── data         
|   ├──tf_forward.py             // TF在线构出原图后进行自定义pass和其他框架内置pass优化，然后执行优化后的图得到结果
|—— gen_es_api
|   |——temp                      // 临时目录，待头文件发布后删除
|   |    |——compliant_node_builder.h
|   |    |——es_c_graph_builder.h
|   |    |——es_c_tensor_holder.h
|   |——CMakeLists.txt            // 生成eager style api的编译脚本
```

## 环境要求<a name="section383335652346"></a>

-   操作系统及架构：CentOS x86系统、CentOS aarch64系统、Euleros x86系统、Euleros aarch64系统
-   编译器：gcc7及以上
-   芯片：all
-   python及依赖的库：python3.7.5、tensorflow1.15.0
-   已完成昇腾AI软件栈在开发环境上的部署


## 程序编译<a name="section6645633456813"></a>

假设ATC或FwkACLlib的安装目录为INSTALL_PATH, 例如/home/HwHiAiUser/Ascend/ascend-toolkit/
1. 根据实际情况修改**CMakeLists.txt**文件中的如下信息。

   - ASCEND_PATH：指定到ATC或FwkACLlib的安装目录，到latest一级，例如${INSTALL_PATH}/latest

   - target_include_directories：需要包含的头文件，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加头文件时，在示例下方直接增加行即可，注意不要删除原有项目。如果网络中有自定义算子，请增加自定义算子的原型定义头文件。

   - target_link_libraries：需要链接的库，对于本示例，无需修改。如果是用户自行开发的代码，当需要添加链接库时，在示例下方直接增加行即可，注意不要删除原有项目。

     >禁止链接软件包中的其他so，否则后续升级可能会导致兼容性问题。

2. 执行如下命令 生成eager style api

   依次执行:

   ```
   mkdir build && cd build
   cmake ..
   make generate_es_api
   ```
   执行后，在**build**目录下产生generated_ops目录，内含es构图api的头文件及源码
3. 临时步骤，执行如下命令生成es api对应的so，并拷贝到run包安装路径下
   ```
   make esb_generated_shared
   ```
   编译完成后，在**build**/gen_es_api目录下生成libesb_generated_shared.so 
   将so拷贝到ASCEND_PATH下lib64目录下
   ```
   cp gen_es_api/libesb_generated_shared.so ${INSTALL_PATH}/x86_64-linux/lib64
   ln -sf ${INSTALL_PATH}/x86_64-linux/lib64/libesb_generated_shared.so ${INSTALL_PATH}/latest/compiler/lib64/libesb_generated_shared.so
   ```
   若为arm环境，目标路径调整为
   ```
   cp gen_es_api/libesb_generated_shared.so ${INSTALL_PATH}/latest/aarch64-linux/lib64
   ```
4. 执行如下命令编译自定义pass so
   ```
   make
   ```
   编译结束后，在**build**目录下生成动态库文件**libfuse_matmul_add_pass.so**。
   将**libfuse_matmul_add_pass.so**拷贝到$\{ASCEND\_PATH\}/opp/vendors/xxx/custom\_fusion\_passes/目录下。其中“xxx”为用户自定义目录。

## 程序运行<a name="section4524573456563512"></a>

1. 配置环境变量。

   - 若运行环境上安装的“Ascend-cann-toolkit”包，环境变量设置如下：

     ```
     source ${INSTALL_PATH}/toolkit/latest/bin/set_env.bash
     ```

     “${INSTALL_PATH}”请替换相关软件包的实际安装路径。
   - 若运行环境上安装的分包，如“CANN-compiler*.run”,“CANN-runtime*.run”包，环境变量设置如下：

     ```
     source ${INSTALL_PATH}/latest/bin/set_env.bash
     ```

     “${INSTALL_PATH}”请替换相关软件包的实际安装路径。

2. 使用TF在线推理。

   - 在线推理分别在目标文件夹下存放和不存放自定义pass so，执行如下命令：
     ```
     export DUMP_GE_GRAPH=2
     ```

     **python3.7.5 tf_forward.py**

     两次运行结果相同，结果展示：

     ```
     ---out---
      [[23. 29.]
      [50. 65.]]
     ```

   - 检查执行结果：

     - 自定义pass生效前后运行结果相同。

     - 自定义pass生效时对比npu编译过程中间dump图**ge_onnx_xxxxxxxx_graph_1_RunCustomPassBeforeInfershape.pbtxt**发现模型已按照预期被优化。

     - 日志中出现如下打印：

       ```
       Define pattern for FuseMatMulAndAddPass
       Define replacement for FuseMatMulAndAddPass
       ```

       
# 样例使用指导

## 功能描述

本样例为推荐网络高性能推理样例，使用acl接口解析模型为Graph，演示多实例、批量H2D、控核技术对推荐网络推理吞吐性能的优化，开发者可以根据需要开启所有特性或单个特性。
本样例使用GE api和acl api实现。

## 目录结构

```
├── src
│   ├──recomand_high_perf.cpp      // 开启多实例、批量H2D、控核特性时测试推荐网络吞吐性能文件
│   ├──recomand.cpp                // 基线（不使用加速技术）测试推荐网络吞吐性能文件 
├── CMakeLists.txt                 // 编译脚本
├── data         
|   ├──ID2480_DLRM.pb              // DLRM推荐网络模型文件
```

## 环境要求

- 操作系统及架构：CentOS x86系统、CentOS aarch64系统、Euleros x86系统、Euleros aarch64系统
- 编译器：gcc7及以上
- 已完成[昇腾AI软件栈在开发环境上的部署](https://www.hiascend.com/cann)

## 实现步骤

1. 调用aclgrphParseTensorFlow接口构建GE Graph。
2. 使用GE API Add、Complie、Load进行图编译，加载。
3. 根据模型输入输出结构构造模拟数据，使用ExecuteGraphWithStreamAsync接口异步执行图。
4. 通过多线程方式实现多实例推理，通过指定ge::Seesion接口options参数ge.inputBatchCpy和ge.aicoreNum分别实现批量H2D和AIcore控核。

## 构建验证

假设toolkit的安装目录为INSTALL_PATH, 例如`/home/HwHiAiUser/Ascend/ascend-toolkit/`

1. 配置环境变量。

    - 以运行环境上安装分包为例，环境变量设置如下：

      ```
      source ${INSTALL_PATH}/latest/bin/setenv.bash
      ```
2. 分别修改recomand.cpp文件125行，recomand_high_perf.cpp文件208行，指定[ge.socVersion型号](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/API/ascendgraphapi/atlasgeapi_07_0150.html)，替换"Ascend910B"为实际值。修改recomand_high_perf.cpp代码205行，[修改单算子可用AicoreNum](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/API/ascendgraphapi/atlasgeapi_07_0150.html)，替换"24|0"为有效值。

3. 执行如下命令，生成可执行文件
   ```
   mkdir build && cd build
   cmake ..
   make
   ```
   执行后，在**build**目录下产生recomand_base和recomand_with_multi_instance_H2D_AIcoreNum可执行文件

4. 执行如下命令，测试推荐网络推理吞吐性能。
   ```shell
   ./recomand_base
   ```
5. 执行如下命令，测试推荐网络开启多实例、批量H2D、控核特性时推理吞吐性能。
   ```shell
   ./recomand_with_multi_instance_H2D_AIcoreNum
   ```


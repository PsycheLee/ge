## 🚀概述

本仓中源码对应的是CANN平台的图引擎（Graph Engine，简称GE）。GE是计算图编译和运行的控制中心，提供图编译、图优化以及图执行控制等功能。GE通过统一的图开发接口支持多种AI框架的接入，并支持自定义图结构，帮助开发者在昇腾硬件上快速部署神经网络业务。

GE是CANN平台的图模式实现，所谓图模式，是一种神经网络模型的运行模式，在图模式下，用户首先将模型的计算过程构造成一张图，然后通过GE将图下发到昇腾硬件执行。相对于单个算子依次下发的方式，图模式下，GE可以通过计算图优化、多流并行、内存复用和模型下沉等技术手段，加速模型执行效率，减少模型内存占用。

基于GE图引擎能力，CANN支持如下几种图模式使用场景：PyTorch/TensorFlow框架使能图模式、onnx/pb模型基于图模式执行、基于GE提供的图引擎接口构图、自定义算子入图等，关于这些场景的详细说明可参见[昇腾社区文档-图模式使用介绍](https://hiascend.com/document/redirect/CannCommunityGraphguide)。

![](docs/figures/architecture.png)

## 🔍目录结构

本源码仓的关键目录结构如下所示：

```bash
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

## ⚡️快速入门

若您希望快速体验GE的工作流程以及开发过程，请访问如下文档获取简易教程：

-   [构建验证](docs/build.md)：介绍组件的完整构建、测试与样例运行流程。
-   [样例执行](examples/README.md)：介绍如何端到端执行样例代码。

## 📖学习教程

`GE`提供了图模式开发指南、DataFlow开发指南，技术文章，详情可参见[GE参考资料](docs/README.md)。

## 📝相关信息

-   [贡献指南](CONTRIBUTING.md)
-   [安全声明](SECURITY.md)
-   [许可证](LICENSE)


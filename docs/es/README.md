# ES (Eager Style)文档

## 概述

ES (Eager Style)是 GraphEngine 中用于构建计算图的函数式接口模块，提供了便捷的图构建功能。ES 模块支持多种编程语言（C、C++、Python），为用户提供了灵活且易用的图构建方式。

## 快速导航

### API 参考文档

- **[Python API](api/ge_python.md)** - GE-PY Python 模块类关系文档
  - Graph、Node、Tensor 等基础类的主要接口
  - Session 的图编译执行类的主要接口
  - ES 模块 GraphBuilder、TensorHolder 等基础类的主要接口

- **[C++/C API](api/es_cpp.md)** - Eager Style Graph Builder C++/C 接口文档
  - EsGraphBuilder、EsTensorHolder 等基础类的主要接口

### 设计文档

- **[所有权关系分析](design/ownership_analysis.md)** - ES模块Python 层和 C++ 层资源管理机制说明

### 工具文档

- **[gen_esb 代码生成工具](tools/gen_esb.md)** - ES 代码生成工具使用说明
  - 工具功能说明
  - 使用方法和参数说明

- **[generate_es_package.cmake](tools/generate_es_package_cmake_readme.md)** - ES 代码生成、构建、安装一键式 cmake 函数
  - 函数功能说明
  - 使用方法和参数说明


### RFC 文档

- **RFC 目录** - 设计提案文档
  - 新功能提案
  - 架构改进方案
  - API 变更建议

## 文档结构

```
docs/es/
├── README.md                    # 本文件，文档导航入口
├── api/                         # API 参考文档
├── design/                      # 设计和技术分析文档
├── tools/                       # 工具使用文档
└── rfc/                         # RFC 提案文档
```
## sample
- [使用es构图的多语言sample](../../examples/es)

- [自定义es的api构图的多语言sample](../../examples/custom_es_api)


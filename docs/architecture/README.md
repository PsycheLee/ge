# GE 架构文档

本文档集从不同维度介绍 GE (Graph Engine) 的架构设计，**面向希望为 GE 贡献代码的开发者**，帮助快速理解项目整体结构、核心设计决策和各模块的实现细节。

## 分层架构

```mermaid
flowchart TD
    subgraph Frontend["前端适配层"]
        PT[PyTorch/TorchAir]
        TF[TensorFlow/TF Adapter]
        ATC[atc 离线编译]
    end

    subgraph IR["IR 层"]
        AIR[AscendIR / AIR]
    end

    subgraph Compiler["GE Compiler"]
        PRE[预处理<br/>Shape 推理/规范化]
        OPT[图优化<br/>CSE/常量折叠/融合]
        PART[引擎分区<br/>多引擎子图划分]
        BUILD[构建<br/>流分配/内存规划/任务生成]
    end

    subgraph Runtime["GE Executor"]
        LOAD[模型加载<br/>Sink/Zero-Copy]
        EXEC[模型执行<br/>rtModelExecute]
    end

    subgraph HW["昇腾硬件"]
        AIC[AI Core]
        VC[Vector Core]
        DVPP[DVPP]
        HCCL[HCCL]
    end

    Frontend -->|"转换"| AIR
    AIR -->|"编译"| Compiler
    Compiler -->|"OM 产物"| Runtime
    Runtime -->|"下发"| HW

    PRE --> OPT --> PART --> BUILD
    LOAD --> EXEC
```

GE 支持在线模式（作为 PyTorch/TF 后端）和离线模式（atc 工具独立编译），详见 [architecture.md](../architecture.md)。

排除测试后约 **79 万行有效代码**，8千余个源文件：

| 模块 | 占比 | 职责 |
|------|------|------|
| compiler | 34% | 图编译（优化、分区、构建） |
| runtime | 20% | 图执行（加载、执行、Hybrid） |
| graph_metadef | 12% | IR 定义、算子注册 |
| dflow | 11% | 分布式流框架 |
| base | 7% | 基础设施 |
| inc | 6% | 公共头文件 |
| api | 4% | API 接口 |
| parser | 3% | 模型解析 |

## 文档导航

| 文档 | 说明 |
|------|------|
| [AscendIR](graph_metadef/ascend-ir.md) | AscendIR 图中间表示的详细设计 |
| [编译器](compiler/compiler.md) | GE Compiler 的编译流程、优化 Pass、引擎分区、构建阶段 |
| [运行时](runtime/runtime.md) | GE Executor 的模型加载、Sink 模式、Hybrid 执行、v2 架构 |

## 阅读建议

- **我要修改 compiler 目录**：重点阅读 [编译器](compiler/compiler.md) 和 [AscendIR](graph_metadef/ascend-ir.md)
- **我要修改 runtime 目录**：重点阅读 [运行时](runtime/runtime.md)

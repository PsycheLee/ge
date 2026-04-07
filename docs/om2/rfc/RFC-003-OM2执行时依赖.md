# OM2执行时依赖

## 摘要

本提案旨在规范 **OM2 模型在执行阶段所依赖的运行时能力与对外接口设计**，明确模型从离线归档到实际执行过程中，GE、Runtime、Codegen 产物及用户侧扩展之间的职责划分与协作边界。本提案聚焦 OM2 作为执行载体时对模型加载、初始化、执行上下文与资源管理的统一要求，在保持现有 OM 执行接口与性能目标不回退的前提下，为模型执行过程提供更高透明度与更短执行路径，并为后续调试工具集成及执行模式演进提供基础。

## 动机

### 背景现状

当前开发者需通过 AscendCL 提供的接口（如 `aclmdlLoadFromFile` / `aclmdlLoadFromMem`）将加载 OM 模型，并返回 modelId 作为后续执行的模型“句柄”。在同一 Context 下完成模型加载、输入输出准备、模型执行（例如通过 `aclmdlExecute` 接口）以及输出结果获取。执行完成后，还需显式卸载模型并释放相关资源以避免运行时泄露。同时，AscendCL 提供的 DFX 类接口，使得用户能够在 OM 模型执行期间，配置和启用 Profiling、Data Dump 等分析功能，支持分析模型执行性能、定位模型精度问题。

如下为 OM 模型执行时的组件依赖关系图，执行模型呈现 **“AscendCL API → 图执行 → Runtime” 的厚执行栈**。在当前执行框架下，模型在进入 Runtime 前，必须依次经过由 GE 执行时完成的多个处理步骤，包括 OM 反序列化、图结构恢复、算子 Task 解析等。这些流程不仅决定了最终下发至 Runtime 的任务形态和执行顺序，也引入了显著的**加载前置开销**，导致模型加载过程对 GE 执行时产生强烈依赖。据典型场景统计，上述 GE 相关处理在模型加载阶段耗时占比约 30%，成为制约模型加载性能与执行透明度的重要因素。

```mermaid
graph TD
    %% API Layer
    ACL[acl_mdl / aclmdl* API]

    %% ===== GE Execution Layer (Highlighted) =====
    subgraph GE_LAYER["GE Execution Layer"]
        GE_EXEC[ge_executor_shared<br/>静态 OM 执行]
        GERT[gert<br/>动态 shape 执行]
        GRAPH[graph / graph_base<br/>图语义与结构]
        GE_COMMON[ge_common_base<br/>GE 公共组件]
    end

    %% Runtime & DFX
    RT[runtime<br/>NPU Runtime]
    PROF[profapi_share / msprof<br/>Profiling]
    ERR[error_manager<br/>错误管理]

    %% Infra
    LOG[unified_dlog / slog<br/>日志]
    MMPA[mmpa<br/>OS 抽象]
    CSEC[c_sec<br/>安全函数库]

    %% Dependencies
    ACL --> GE_EXEC
    ACL --> GERT
    ACL --> MMPA
    ACL --> CSEC

    GE_EXEC --> GRAPH
    GE_EXEC --> GE_COMMON
    GERT --> GRAPH
    GERT --> GE_COMMON

    GE_EXEC --> RT
    GERT --> RT

    ACL --> PROF
    ACL --> ERR
    ACL --> LOG
```

### 目标

- **降低模型加载前置开销**：将 OM 反序列化、图恢复与 Task 解析等复杂逻辑前移至编译期，使执行期仅承担最小化的加载与初始化工作，显著缩短模型加载时间。
- **构建轻量、可控的执行时依赖闭包**：严格限制 OM2 执行时的组件依赖范围，避免引入完整 GE 图执行能力，形成体积受限、职责单一的轻量执行时。
- **明确执行语义，减少执行期动态决策**：模型执行行为应在编译期被充分确定，执行期不再依赖图结构恢复或算子语义重建，提升执行路径的确定性与可预测性。
- **提升执行透明度与可调试性**：建立从模型到 Runtime 接口的代码级映射，改善调试、Profiling 与问题定位体验。
- **复用并对齐现有 DFX 能力**：在新的执行模型下保持对 Profiling、Data Dump 等 DFX 能力的支持，避免 OM2 体验与当前 OM 的调试与分析能力割裂。
- **保持接口语义稳定并支持未来扩展**：在不破坏现有 AscendCL 使用范式的前提下，为原生代码执行、多模型组合及用户侧扩展预留清晰的 OM2 执行接口。

## 详细设计

### 执行时组件与职责划分

OM2 模型以 **“模型即代码（Model-as-Code）”** 的形式存在，其执行实体由编译阶段生成的 **`om2_model.so`** 承载。执行期不再将模型视为需解释的图结构或数据对象，而是通过 `dlopen` 动态加载模型原生代码完成模型实例创建，并在执行过程中由 `om2_model.so` 直接通过 `aclrt` 接口与 Runtime 执行时交互下发算子。在 OM2 执行时中，模型执行由 `om2_executor` 统一承载，`om2_executor` 仅负责模型装载、元数据解析及生命周期管理，模型卸载时通过对应的销毁接口与 `dlclose` 释放资源，从而以清晰的代码边界替代厚重的执行期图处理逻辑，显著简化模型执行路径。

下图是 OM2 执行时的组件依赖图，相较于现有 OM 执行路径，OM2 执行时不再依赖完整的 GE 图执行组件，其依赖集合被严格限制在 **minizip、json、Runtime 执行时及 DFX 组件**。OM2 在显著降低执行时体积与加载开销的同时，仍可复用既有 OM 的 DFX 能力以支撑调试与 Profiling 场景。

```mermaid
graph TD
    %% Entry Interfaces
    ACLIF[AscendCL API<br/>aclmdl* Interface]
    OM2IF[OM2 Interface]

    %% Model Artifact
    MODEL_SO[om2_model.so<br/>模型原生代码]

    %% ===== OM2 Executor Closure (Highlighted) =====
    subgraph OM2_EXEC_LAYER["OM2 Executor"]
        OM2EXEC[om2_executor<br/>OM2 执行时]
        ZIP[minizip / zlib<br/>归档解析]
        JSON[json<br/>元数据解析]
    end
    
        %% DFX
    DFX[OM DFX Capability<br/>Profiling / Dump]

    %% Runtime
    RT[runtime<br/>NPU Runtime]
    ACLRT[aclrt<br/>Runtime C API]

    %% Dependencies
    ACLIF --> OM2EXEC
    OM2IF --> MODEL_SO
		
		OM2EXEC -.-> OM2IF
    OM2EXEC --> ZIP
    OM2EXEC --> JSON
    OM2EXEC --> DFX

    MODEL_SO --> ACLRT
    MODEL_SO --> OM2EXEC
    ACLRT --> RT

```

### OM2 Interface

```cpp
aclError Om2ModelCreate(om2::Om2ModelHandle* model_handle, const char** bin_files, const void ** bin_data, size_t *bin_size, int bin_num, void *host_weight_mem_ptr);
aclError Om2ModelRunAsync(om2::Om2ModelHandle* model_handle, aclrtStream stream, int input_count, om2::GeTensorHandle *input_data, int output_count, om2::GeTensorHandle *output_data);
aclError Om2ModelRun(om2::Om2ModelHandle* model_handle, int input_count, om2::GeTensorHandle *input_data, int output_count, om2::GeTensorHandle *output_data);
aclError Om2ModelDestroy(om2::Om2ModelHandle* model_handle);
```

### 模型加载与初始化

```mermaid
sequenceDiagram
    participant App as 用户APP
    participant ACL as AscendCL API
    participant executor as OM2Executor
    participant om2_model as om2_model.so
    participant aclrt as Runtime C API

    App ->> ACL: aclmdlLoadFromFile
    ACL ->> executor: LoadOm2ExecutorFromData
    executor ->> executor: 读取OM2文件
    executor ->> executor: 解析OM2模型
    executor ->> om2_model: dlopen + dlsym 动态库
    executor ->> om2_model: Om2ModelCreate: 完成模型初始化及加载
    
    Note over om2_model, aclrt: 模型初始化阶段
    rect rgb(240, 248, 255)
        om2_model ->> aclrt: aclmdlRIBuildBegin: 创建aclmdlRI
        aclrt ->> om2_model: 
        om2_model ->> aclrt: aclmdlrtMalloc: 申请模型IOW使用的Device内存
        aclrt ->> om2_model: 
        om2_model ->> aclrt: aclmdlrtMemcpy: 下沉权重
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclrtCreateStreamWithConfig: 申请模型流
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclmdlRIBindStream: 绑定模型流到aclmdlRI
        aclrt ->> om2_model:
    end
    
    Note over om2_model, aclrt: 算子二进制注册阶段
    rect rgb(255, 245, 240)
        om2_model ->> aclrt: aclrtBinaryLoadFromData: 注册算子二进制
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclrtBinaryGetFunction: 获取句柄
        aclrt ->> om2_model:
    end
    
    Note over om2_model, aclrt: 算子Task下沉阶段
    rect rgb(240, 255, 240)
        om2_model ->> aclrt: aclrtLaunchKernelV2: 算子task下发到模型流
        aclrt ->> om2_model:
    end

    om2_model ->> executor: ret status
    executor ->> ACL: ret status
    ACL ->> App: ret status
    
    App ->> ACL: aclmdlGetDesc
    ACL ->> executor: GetModelDesc
    executor ->> executor: 获取模型ModelDesc信息，包含输入输出shape、dtype、format等
    executor ->> ACL: ret status
    ACL ->> App: ret status

    App ->> ACL: aclmdlExecuteAsync
    ACL ->> executor: RunAsync
    executor ->> om2_model: Om2ModelRunAsync
    
    Note over om2_model, aclrt: 模型执行阶段
    rect rgb(255, 240, 245)
        om2_model ->> aclrt: aclmdlRIExecuteAsync: 模型执行
        aclrt ->> om2_model:
    end

    om2_model ->> executor: ret status
    executor ->> ACL: ret status
    ACL ->> App: ret status
    
    App ->> ACL: aclmdlUnload
    ACL ->> executor: Executor析构
    executor ->> om2_model: Om2ModelDestroy: Om2Model析构
    
    Note over om2_model, aclrt: 模型析构阶段
    rect rgb(255, 250, 205)
        om2_model ->> aclrt: aclmdlRIUnbindStream: 模型流与模型解绑
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclrtDestroyStream: 模型流销毁
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclrtBinaryUnload: 算子二进制资源释放
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclmdlRIDestroy: aclmdlRI析构
        aclrt ->> om2_model:
        om2_model ->> aclrt: aclrtFree: IOW的Device内存释放
        aclrt ->> om2_model:
    end

    om2_model ->> executor: ret status
    executor ->> ACL: ret status
    ACL ->> App: ret status
```

## 扩展性与兼容性约束


# RFC-001：GE支持模型编译生成原生可执行代码

## 摘要

本 RFC 阐述了 GE（Graph Engine）将计算图编译为昇腾 NPU 原生可执行代码的整体设计，并探讨与现有 OM 模型架构的关联。

针对现有私有二进制 OM 格式在黑盒化、调试困难及扩展性不足等方面的局限，本 RFC 引入一种结构化模型归档格式 OM2。OM2 采用清晰的目录结构和可读的元数据，分别存储模型结构、运行时代码、算子二进制与权重数据，从而提升编译生成模型的可解释性。在保持与现有 OM 模型能力对等的前提下，OM2 模型的结构化归档格式还提供了进一步裁减模型的可能。

基于 OM2 格式，GE 编译器新增代码生成（Codegen）能力，支持计算图向 NPU 原生可执行代码的转换，使模型加载与执行的黑盒逻辑变为可理解的脚本代码。由此，本 RFC 引入了一套新的 OM2 执行器及加载执行接口，以简化模型的加载流程和执行时体积，同时提升模型的可调试性与开发透明度。

## 背景现状

OM 是华为昇腾 AI 处理器专用的离线模型格式，由图编译器对原始模型进行深度优化后生成，用于在 NPU 上执行高性能推理，或作为编译缓存以减少重复编译耗时。

当前 GE 使用的 OM 文件为私有二进制格式，模型结构、算子二进制与权重数据封装于单一文件，其内部组织与分区语义对开发者不可见。这降低了模型的可解释性，导致模型内容难以直接检查、分析或复用，也提高了第三方工具与工程集成的门槛。

在模型调试与性能分析方面，现有流程仍为“黑盒”状态。用户模型经编译优化后，最终模型执行与原始代码之间缺乏直观映射，调试需依赖日志、昇腾工具等间接手段。该模式增加了问题定位的难度，也限制了开发者在模型开发阶段对算子级行为与性能瓶颈的深入分析。

在 OM 模型的加载性能方面，模型结构反序列化、属性解压缩、算子 Task 定义解析三项操作占据了加载总耗时的近 30 %，是模型加载性能的主要瓶颈之一。这一瓶颈不仅影响了模型启动速度，也限制了边缘、端侧部署环境对实时性要求较高的应用场景。此外，这些前置处理步骤增加了 GE 执行时的体积，使得模型加载过程难以实现轻量化。

## 设计目标

本 RFC 在保持与现有 OM 模型能力对等的前提下，核心目标如下：

- **目标一：采用开放、可理解的模型归档格式**
  OM2 采用基于 ZIP 协议的开放打包格式，使模型归档文件在 Linux 和 Windows 环境下均可直接解压与重打包。模型内部将采用结构化方式，分离存放模型结构、权重、算子二进制、执行代码，提升模型内容的可读性与透明度，便于开发者直接查看、分析。
- **目标二：确保能力对等，并满足性能与体积约束**
  OM2 将完全继承现有 OM 模型的转换工具、执行接口，确保功能兼容。在此基础上，其加载性能预计将比现有 OM 提升 30%，推理性能则保持同等水平。同时，我们将严格控制模型文件的体积，允许同一源模型转换生成的 OM2 文件相比 OM 格式的体积增长不超过5%。
- **目标三：提供多层次的可裁剪能力**
  OM2 设计支持多层次裁剪能力，以满足不同场景的需求。OM2 与 OM 的执行时时独立的，OM2 所依赖的执行时体积将比 OM 更小，以实现 OM2 轻量化部署。同时，OM2 支持根据模型是动态 Shape 还是静态 Shape，选择性打包对应的执行时依赖和算子交付件，避免模型冗余。此外，OM2文件中的调试信息支持剥离并单独保存，在追求性能的部署场景中默认不打包调试信息，而在开发调试阶段则可选择包含完整调试信息的模型版本。

## 代价分析

本 RFC 也引入了一些新的技术挑战与成本：

- **引入交叉编译依赖**
  OM2 格式要求将模型算子预先编译为动态库，这一机制在跨平台部署场景下引入了对交叉编译工具链的依赖。具体而言，当前方案仅支持在 x86 开发平台上，通过交叉编译器生成面向 aarch64 部署环境的 OM2 模型。然而，反向路径（在 aarch64 平台上编译面向 x86 平台的模型）目前暂不支持，这在一定程度上限制了跨平台部署的能力，可能增加对 x86 编译环境的依赖。

- **模型编译耗时增长**
  由于 OM2 格式采用生成代码并编译动态库的方式，当模型结构复杂、算子数量众多时，生成的源代码行数可能达到万行级别。这一过程将引入额外的编译步骤，与原有 OM 格式的直接序列化相比，存在编译耗时显著增加的潜在风险。

## 用户界面

### 转换离线 OM2 模型

用户可通过 ATC（Ascend Tensor Compiler）工具进行模型转换，运行模式参数新增 `--mode=7`  参数值，用于指定模型转换格式为 OM2。执行如下命令可将 resnet50.onnx 模型转换为离线 resnet50_npu.om2 模型。相对于转换 OM 模型，仅需额外指定一个运行模式参数。

```bash
atc --mode=7 --model=./model/resnet50.onnx --framework=5 --output=./model/resnet50_npu --soc_version=<soc_version>  
```

### 加载与执行 OM2 模型

用户可通过 ACL Model 接口加载、执行 OM2 模型，在接口原型与调用流程上与 OM 模型保持一致。

```mermaid
graph LR
    %% 全局样式定义
    classDef default font-size:12px;
    classDef optional fill:#C1F7EC,stroke:#88D8C0;
    classDef mandatory fill:#D1E0FF,stroke:#A5C2FF;
    classDef decision fill:#FFE5CC,stroke:#F97316;

    Start([模型数据]) --> Type{内存管理?}

    %% 用户管理路径
    Type -- 用户 --> Query[根据模型文件获取模型运行的<br/>权值内存和工作内存大小<br/><b>aclmldQuerySize</b>]:::optional
    Query --> Malloc[申请权值内存、工作内存<br/><b>aclrtMalloc</b>]:::mandatory
    Malloc --> LoadType1{加载方式?}
    
    LoadType1 -- 文件 --> L1[从文件加载模型<br/><b>aclmldLoadFromFileWithMem</b>]:::mandatory
    LoadType1 -- 内存 --> L2[从内存中加载模型<br/><b>aclmldLoadFromMemWithMem</b>]:::mandatory

    %% 系统管理路径
    Type -- 系统 --> LoadType2{加载方式?}
    LoadType2 -- 文件 --> L3[从文件加载模型<br/><b>aclmldLoadFromFile</b>]:::mandatory
    LoadType2 -- 内存 --> L4[从内存中加载模型<br/><b>aclmldLoadFromMem</b>]:::mandatory

    %% 统一终点
    L1 & L2 & L3 & L4 --> End([返回模型ID])

    %% 节点类型应用
    class Type,LoadType1,LoadType2 decision
```

从文件加载、执行 OM2 模型的示例代码如下：

```cpp
// 1.指定 OM2 模型路径，其余流程与 OM 保持一致
const char* omModelPath = "./model/resnet50_npu.om2";
uint32_t modelId;
// 2.加载离线模型文件，模型加载成功，返回标识模型的ID
ret = aclmdlLoadFromFile(omModelPath, &modelId);
// 3. 执行模型，inputDs 和 outputDs 为模型输入输出的 Dataset对象
ret = aclmdlExeucte(modelId, inputDs, outputDs)
// 4. 卸载模型
ret = aclmdlUnload(modelId)
```

此外，ACL 支持从内存加载 OM2 模型，其加载和执行流程如下（假设 modelData 指向内存中的 OM2 模型）：

```cpp
// 1. 准备 OM2 模型内存
void* modelData;      // 指向 OM2 模型数据，即内存中的 ZIP 数据
size_t modelSize;     // OM2 模型数据大小（字节）
uint32_t modelId;
// 2. 从内存加载离线模型
ret = aclmdlLoadFromMem(modelData, modelSize, &modelId);
// 3. 执行模型，inputDs / outputDs 为已构造的 Dataset
ret = aclmdlExecute(modelId, inputDs, outputDs);
// 4. 卸载模型
ret = aclmdlUnload(modelId);
```

### 通过 OM2 Interface 解析与执行模型

OM2 文件采用 ZIP 格式封装，用户可通过 `unzip` 直接解压，查看生成的模型代码与对应的动态库。在此基础上提供以下能力：

- **独立于 ACL Model 的 C 接口执行模型**

  在 `om2_interface.h` 中提供一组稳定的 C 接口。用户解压 OM2 后，可通过 `dlopen` 直接加载模型动态库，并调用接口完成模型创建与执行，无需依赖 `aclmdl` 模型管理接口。

```cpp
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 创建 OM2 模型实例，自动申请模型所需 Runtime 资源
 * @param model_handle [out] 返回创建的模型实例句柄
 * @param bin_files    [in]  模型相关二进制文件路径列表
 * @param bin_data     [in]  二进制数据指针列表
 * @param bin_size     [in]  二进制数据大小列表
 * @param bin_num      [in]  输入二进制文件的数量
 * @param host_weight_mem_ptr [in] 用户自定义权值内存指针
 */
aclError Om2ModelCreate(om2::Om2ModelHandle* model_handle, 
                        const char** bin_files, 
                        const void** bin_data, 
                        size_t* bin_size, 
                        int bin_num, 
                        void* host_weight_mem_ptr);

/**
 * @brief 执行逻辑接口
 * @note 支持同步与异步两种模式，内部实现对标原有模型执行算子下发逻辑
 */
aclError Om2ModelRunAsync(om2::Om2ModelHandle* model_handle, 
                          aclrtStream stream, 
                          int input_count, 
                          gert::Tensor** input_data, 
                          int output_count, 
                          gert::Tensor** output_data);

aclError Om2ModelRun(om2::Om2ModelHandle* model_handle, 
                     int input_count, 
                     gert::Tensor** input_data, 
                     int output_count, 
                     gert::Tensor** output_data);

/**
 * @brief 销毁 OM2 模型实例
 */
aclError Om2ModelDestroy(om2::Om2ModelHandle* model_handle);

#ifdef __cplusplus
}
#endif
```

- **可重编译的模型代码工程**

  OM2 归档中提供对应的 CMake 构建工程，用户可在解压后直接修改生成的模型代码，并重新编译得到新的模型动态库，用于调试、裁剪或定制化部署。

```mermaid
graph LR
    %% 样式定义
    classDef tool fill:#f9f,stroke:#333,stroke-width:1px;
    classDef file fill:#fff,stroke:#333,stroke-dasharray: 5 5;
    classDef process fill:#D1E0FF,stroke:#0052cc;
    classDef cmd fill:#e1f5fe,stroke:#01579b,font-family:monospace;

    %% 流程节点
    ATC([ATC]) -->|生成| OM2_File[[resnet50_npu.om2]]:::file
    OM2_File --> Unzip[unzip<br/>解压]:::cmd
    
    %% 子图逻辑：利用子图内部的上下级关系强制竖向
    subgraph Project [CMake 构建工程]
        direction TB
        F1[om2_model.h]:::file
        F2[om2_model.cpp]:::file
        F3[CMakeLists.txt]:::file
        F1 -.- F2 -.- F3
    end
    
    Unzip --> Project
    Project --> Modify[修改源码<br/>逻辑定制]:::process
    Modify --> Build[CMake<br/>构建]:::cmd
    
    Build -->|产物| SO[[libresnet50_om2.so]]:::file
    
    SO --> Branch{部署路径选择}
    
    %% 分支 A
    Branch -- 路径 A: ACL Model --> Pack[zip重新打包]:::cmd
    Pack --> ACLLoad[加载执行<br/>aclmdlLoadFromFile]:::process
    
    %% 分支 B
    Branch -- 路径 B: Native --> DLOpen[直接加载执行<br/>dlopen]:::process

    %% 样式应用
    class ATC tool
```

## 应用场景

### 场景一：定位融合算子精度问题

为定位模型精度问题，OM2 提供打印任意算子输入输出 Tensor 的能力（TensorPrinter）。当用户发现转换后的 OM2 模型存在精度偏差时，可通过二分法在生成的代码中插入 TensorPrinter 调用，将结果与原始模型对应算子的输出进行比对。

以下图 ResNet50 模型转换为 OM2 模型为例，原始 ONNX 模型中的 Add 算子与 Relu 算子会在图优化阶段被融合为单一的 AddRelu 算子。若需获取该融合算子的输入输出 Tensor 值，可使用 OM2 提供的脚本修改功能与 TensorPrinter 接口。

```mermaid
graph LR
    subgraph Original_Graph ["融合前 (Original Operators)"]
        direction TB
        C1["/layer1/layer1.0/Conv1"]
        C2["/layer1/layer1.0/Conv2"]
        A["/layer1/layer1.0/Add"]
        R["/layer1/layer1.0/act3/Relu"]
        Out1([Other Ops])

        C1 --> A
        C2 --> A
        A --> R
        R --> Out1
    end

    subgraph Fusion_Process ["图优化"]
        direction LR
        P1(( )) -- "Buffer Fusion" --> P2(( ))
    end

    subgraph Fused_Graph ["融合后 (Fused Operator)"]
        direction TB
        FC1["/layer1/layer1.0/Conv1"]
        FC2["/layer1/layer1.0/Conv2"]
        F["AutomaticBufferFusionOp<br/>(/layer1/layer1.0/Add/layer1/layer1.0/act3/Relu)"]
        Out2([Other Ops])

        FC1 --> F
        FC2 --> F
        F --> Out2
    end

    Original_Graph -.-> Fusion_Process
    Fusion_Process -.-> Fused_Graph

    %% 样式美化
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style R fill:#bbf,stroke:#333,stroke-width:2px
    style F fill:#dfd,stroke:#333,stroke-width:4px
    style C1 fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style C2 fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style FC1 fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style FC2 fill:#fff,stroke:#333,stroke-dasharray: 5 5
    style Out1 fill:#eee,stroke:#999
    style Out2 fill:#eee,stroke:#999
```

算子下发流程遵循标准流程：注册 Kernel、组装参数、下发执行（详细可参考[《Kernel加载与执行接口调用流程》](https://gitcode.com/cann/runtime/blob/master/docs/api_docs/%E6%A6%82%E5%BF%B5%E5%8F%8A%E4%BD%BF%E7%94%A8%E8%AF%B4%E6%98%8E.md)）。在 OM2 生成的代码中，下发逻辑由 GE 代码生成器自动生成。用户解压 OM2 文件后，可直接修改生成的代码，在融合算子前后插入 TensorPrinter 接口调用，重新编译模型动态库并打包加载执行，由此可捕获其输入输出 Tensor  值，可与原始 ONNX 模型进行精度比对。

```cpp
// /layer1/layer1.0/Add/layer1/layer1.0/act3/Relu，获取算子的输入输出 Tensor
auto input0 = GET_TENSOR_ADDR(tensor_id_0);
auto input1 = GET_TENSOR_ADDR(tensor_id_1);
auto output0 = GET_TENSOR_ADDR(tensor_id_2);

// 组装算子启动参数
LaunchKernelCfgHolder op_cfg_holder;
AssembleLaunchConfig(op_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});

// 下发算子执行
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({input0, input1, output0}, func_handles_, block_dim, stream, &op_cfg_holder.cfg)));

// 插入精度比对点：打印融合算子的输入输出张量
TensorPrinter(input0, "/layer1/layer1.0/Add/layer1/layer1.0/act3/Relu_input0.bin");
TensorPrinter(input1, "/layer1/layer1.0/Add/layer1/layer1.0/act3/Relu_input1.bin");
TensorPrinter(output0, "/layer1/layer1.0/Add/layer1/layer1.0/act3/Relu_output0.bin");
```

### 场景二：替换问题算子的二进制

有时，在算子开发过程中引入了缺陷，算子的二进制 Kernel 实现可能存在问题。此时，可直接从 OM2 模型文件中提取目标算子二进制，加载、执行单个二进制进行验证。在问题修复后，将修复后的算子二进制更新至 OM2 模型中，重新打包。

```mermaid
graph LR
    %% 定义节点
    Start([OM2 模型文件])
    Extract[<b>提取二进制</b><br/>从模型剥离目标算子二进制]
    Exec[<b>独立执行验证</b><br/>使用测试向量验证 Kernel 正确性]
    Debug{是否有 Bug?}
    Fix[<b>修复 Kernel 代码</b><br/>修改算子源码并重新编译]
    Update[<b>更新二进制</b><br/>将新二进制注入 OM2]
    Pack([重新打包后的 OM2])

    %% 定义流向
    Start --> Extract
    Extract --> Exec
    Exec --> Debug
    Debug -- Yes --> Fix
    Fix --> Exec
    Debug -- No --> Update
    Update --> Pack

    %% 样式美化
    style Start fill:#f5f5f5,stroke:#333
    style Pack fill:#f5f5f5,stroke:#333
    style Debug fill:#fff4dd,stroke:#d4a017
    style Fix fill:#ffebee,stroke:#c62828
    style Update fill:#e8f5e9,stroke:#2e7d32
    style Extract fill:#e3f2fd,stroke:#1565c0
```

## 与现有 OM 框架的关联与演进

### 继承编译能力与扩展打包模块

OM2 继承现有图编译流程与模型转换工具链，编译产物保持为 GeRootModel 结构。

当前打包阶段支持 `OM_FORMAT_DEFAULT, OM_FORMAT_LITE, OM_FORMAT_NANO, OM_FORMAT_MOBILE` 四种类型，考虑新增OM2 的离线模型类型枚举 `OM_FORMAT_OM2`。基于 ModelHelper 组件扩展打包流程，打包阶段根据运行模式参数进行分支处理，选择输出 OM2 归档格式。

### 优化模型加载机制

OM 模型的加载需反序列化模型定义恢复 GeRootModel，并解析 Protobuf 格式的算子 Task 定义。OM2 采用预编译技术，将上述逻辑前移至编译阶段：在编译期解析 Task 定义并生成算子下发执行的原生代码。模型加载阶段仅需通过 dlopen 加载模型动态库即可完成实例初始化，消除反序列化与解析开销。

```mermaid
graph  LR
    %% 全局设置从左往右布局，使两个子图水平并列
    direction LR

    %% 定义左侧 OM 流程
    subgraph OM_Workflow ["OM 流程"]
        direction LR
        G1["Graph"] --> GC1["Graph Compiler"]
        GC1 --> M1["OM 模型<br/>(二进制文件)"]
        
        M1 --> E1
        
        subgraph E1 ["Executor (解释执行器)"]
            direction LR
            E1_1["反序列化"] --> E1_2["申请 Runtime 资源"]
            E1_2 --> E1_3["解析 Task 定义"]
            E1_3 --> E1_4["注册二进制"]
            E1_4 --> E1_5["下沉算子并执行"]
        end
        
        E1 --> N1["NPU 执行"]
    end

    %% 中间的双向箭头和文字说明
    %% 我们让 GC1 和 GC2 之间通过双向箭头连接
    %% OM_Workflow <--> |"技术栈深，难以通过代码<br/>了解图编译做了什么"| OM2_Workflow

    %% 定义右侧 OM2 流程
    subgraph OM2_Workflow ["OM2 流程"]
        direction LR
        G2["Graph"] --> GC2["Graph Compiler"]
        GC2 --> M2["model.cpp/.py<br/>脚本 (OM2)"]
        M2 --> E2
        subgraph E2 ["OM2 执行器"]
            direction LR
            E2_1["dlopen 模型动态库"] --> E2_2["申请 Runtime 资源"]
            E2_2 --> E2_4["注册二进制"]
            E2_4 --> E2_5["下沉算子并执行"]
        end
        E2 --> N2["NPU"]
    end

    %% 样式美化
    style OM_Workflow fill:#f9f9f9,stroke:#333,stroke-dasharray: 5 5
    style OM2_Workflow fill:#f0f7ff,stroke:#005fb8,stroke-dasharray: 5 5
    
    style GC1 fill:#ffcdd2,stroke:#c62828
    style GC2 fill:#ffcdd2,stroke:#c62828
    style M1 fill:#e0e0e0,stroke:#757575
    style E1 fill:#e0e0e0,stroke:#757575
    style E1_1 fill:#F0E68C,stroke:#757575
    style E1_3 fill:#F0E68C,stroke:#757575
    %% style M2 fill:#cfd8dc,stroke:#546e7a
```

### 简化执行时接口

OM2 模型动态库须导出符合 C 风格调用约定的符号，确保用户和 OM2 执行器通过 `dlsym` 可完成符号绑定。

- **符号可见性**：编译时使用 `-fvisibility=hidden` 配合 `__attribute__((visibility("default")))` 仅导出核心 API，减少符号污染并提升加载速度。

- **调用约定**：强制使用标准 C 调用约定，避免 C++ Name Mangling 导致 `dlsym` 绑定失败。

- **依赖解耦**：`Om2ModelHandle` 的具体实现细节对用户隐藏（不透明指针），确保 OM2 文件升级时不破坏二进制兼容性 (ABI)。

| **导出符号**           | **技术逻辑与功能定义**                                       |
| ---------------------- | ------------------------------------------------------------ |
| **`Om2ModelCreate`**   | **资源自初始化**：通过 `bin_files` 或内存数据 (`bin_data`) 加载模型，自动触发运行环境初始化，包括 Device 内存申请、权重加载及 Task 序列下沉。 |
| **`Om2ModelRunAsync`** | **非阻塞执行**：基于 `aclrtStream` 调度推理任务。支持传入 `gert::Tensor` 数组实现输入输出张量的地址绑定。 |
| **`Om2ModelRun`**      | **同步执行**：在当前线程上下文中阻塞式下发执行逻辑，直至 NPU 返回结果。 |
| **`Om2ModelDestroy`**  | **资源析构**：显式释放模型实例占用的所有 Runtime 资源（如 FeatureMap、Weight 内存等）。 |

### 缩减模型执行时体积

详细设计可参考 [OM2/RFC-003-OM2执行时依赖]()。

OM2 模型以 **“模型即代码”** 形式存在，OM2 模型的表达、资源的管理由编译阶段生成的 OM2 模型动态库承载。执行期不再将模型视为需解释的图结构或数据对象，而是通过 `dlopen` 动态加载模型动态库创建实例，并在执行过程中直接通过 `aclrt` 接口与 Runtime 交互下发算子。OM2 执行时仅负责模型装载、元数据解析及生命周期管理，模型卸载时通过销毁接口 释放资源。

理想状态下，OM2 的执行时仅依赖 aclrt 和 DFX 模块的动态库，缩减后的 OM2 执行时依赖如下图所示：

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

### 兼容ACL离线模型接口

详细设计可参考 [OM2/RFC-004-ACL支持加载执行OM2模型]()。

OM2 模型须保持对现有 ACL Model 接口的向下兼容性，用户从 OM 模型切换至 OM2 模型无需修改脚本。当用户调用 `aclmdlLoad` 系列接口加载 OM2 格式文件时，ACL 框架层须识别 OM2 模型，实现逻辑分发。

## 总体流程与架构

### 新模型归档格式 OM2

以下规范定义了新离线模型归档格式 OM2，我们将逐一介绍该格式的结构，并按功能职责与当前 OM 的模型分区做了映射对比。

```txt
<model_name>.om2
+-- manifest.json                             # 元信息：CANN版本、序列化协议、生成方式等
+-- data
|   +-- model_0
|       +-- model_meta.json                   # 模型的基本信息
|       +-- runtime                           # 模型执行
|           +-- <model_name>_<hashid>_omx.cpp
|           +-- <model_name>_<hashid>_omx.so
|       +-- debug                             # [可选] 调试信息目录
|           +-- ge_model.json                 # 图编译生成的模型信息
|           +-- task_info.json                # 算子的 Task 信息
|           +-- tiling_data                   # 算子的 tiling data 信息
|   +-- model_1                               # [可选] 支持多模型打包                         
|       ...
|   +-- kernels_<npu_arch>                    # 算子二进制
|       +-- te_add_xxxx.o
|   +-- constants                             # 所有模型的常量与权重数据
|       +-- model_0_constants_config.json     # model_0 的常量与权重数据
|       +-- model_1_constants_config.json     # model_1 的常量与权重数据
|       +-- constants_0
|       +-- constants_1
|   +-- so_bins                               # [可选] 算子动态库
...                                           # 可扩展，例如二进制复用场景等
```

OM2 目录结构与 原 OM 分区对照关系：

| OM2 目录                                | OM 分区          | 说明                                                         |
| --------------------------------------- | ---------------- | ------------------------------------------------------------ |
| manifest.json                           | OM Header        | 对应 OM 的首部信息，存放 OM 文件的名称、平台类型、模型分区大小、模型权重、模型数量等信息。 |
| data/model_{index}/model_meta.json      | MODEL_INOUT_INFO | 记录模型输入、输出 tensor 的信息，包含 shape、数据类型、数据格式、档位等。 |
| data/model_{index}/runtime              | NA               | 提供可编译执行的 cpp 源码和可直接执行的 python 脚本。        |
| data/model_{index}/debug/ge_model.pbtxt | MODEL_DEF        | 记录图结构、属性信息，按照 protobuf 序列化。                 |
| data/model_{index}/debug/task_info.json | TASK_INFO        | Task 定义，Task 即具体下发给 RTS 执行的任务，每个算子是一个Task，在 OM2 中作为 Debug 信息使用。 |
| data/kernels_{npu_arch}                 | TBE_KERNELS      | 算子二进制。                                                 |
| data/constants                          | WEIGHTS_DATA     | 模型权重数据。                                               |
| data/so_bins                            | SO_BINS          | 动态 shape、tiling 下沉、算力切分等场景依赖的算子动态库需要打包到 OM 文件中。 |

- **模型元信息**

  `manifest.json` 记录了 OM2 模型元信息，记录 CANN 版本、序列化协议、生成方式、模型数量等。

- **算子二进制**

  离线模型包中包含了预编译的算子二进制文件，这些文件统一存放在 `data/kernels_{npu_arch}` 目录下。其中，占位符 `{npu_arch}` 代表具体 NPU 的架构编号，不同架构对应的算子二进制文件可能有所不同。该目录中每个算子二进制文件的命名遵循如下格式：`te_{opType}_{hashId}.o`。此外，所有算子二进制文件均已进行去重处理，以确保存储效率。

- **模型定义与模型执行时**

  OM2 的核心设计转变在于将模型定义为**可直接执行的代码**，而非传统的静态数据结构。与之相比，OM 文件采用 protobuf 格式来序列化模型的图结构与属性，在执行前需经历额外的反序列化与解压步骤，而 OM2 通过预编译和代码生成，跳过了这一中间环节，实现了更直接的模型载入与执行路径。

- **模型权重与常量**

  在 OM2 文件结构中，`data/constants` 目录对应 OM 文件中的 `WEIGHTS_DATA` 分区，负责集中存放模型的**权重数据与常量输入**。这些数据以紧凑的二进制格式组织，通常在离线模型文件中占据 **90% 以上** 的体积，是模型推理的核心静态资源。另外，可考虑支持跨模型权重共享，以及权重外置的需求。

- **调试信息**

  在 OM2 文件结构中，每个模型子目录下设有 `debug` 可选目录，专门用于存放与模型执行相关的**调试与分析信息**，便于开发者在部署与优化阶段进行问题排查和性能分析。该目录当前主要包含以下两类关键文件：

  - `ge_model_{id}.pbtxt`（对应 MODEL_DEF 分区），该文件以文本格式（protobuf text format）完整记录了模型的**计算图结构、算子属性及网络拓扑关系**。
  - `task_info.json`（对应 TASK_INFO 分区），该文件以 JSON 格式描述了模型中每个算子在硬件（NPU）上对应的 **Task 定义**。每个 Task 对应一个下发至运行时系统执行的最小硬件任务单元。

- **扩展动态库目录**

  `data/so_bins` 可选目录对应 OM 文件中的 `SO_BINS` 分区，用于存放支撑**动态 Shape、Tiling 下沉、算力切分**等高级运行时特性的动态库，再编译阶段识别所需的动态库，按需打包使模型成为一个功能完备、即取即用的独立部署单元。

### GE 生成 OM2 流程

基于 ModelHelper 扩展 OM2 模型打包模块，`StartForRunGraph` 是图编译的主流程，`BuildGraph` 之后生成 `GeRootModel`。离线场景完成编译流程后进入 `SaveRootModel` 模型保存流程，在线场景则进入 `LoadModelOnline` 模型加载阶段。以离线场景为例，图编译流程无需修改，模型保存流程增加 OM2 打包。

```mermaid
---
title: 离线模型编译流程
---
sequenceDiagram
    participant GeGenerator
    participant GraphManager
    participant ModelSaveHelperFactory as ModelSaveHelperFactory
    rect rgba(173, 216, 230, 0.3)
		Note over GeGenerator, GraphManager : BuildModel
        GeGenerator->>GraphManager : AddGraph
        activate GraphManager
        GraphManager-->>GeGenerator : ret: graph_id
        deactivate GraphManager
        GeGenerator->>GraphManager : BuildGraph
        activate GraphManager
        GraphManager-->>GeGenerator : ret: GeRootModel
        deactivate GraphManager
        GeGenerator->>ModelSaveHelperFactory : SaveToOmRootModel
        rect rgba(216, 191, 216, 0.3)
            create participant ModelSaveHelper
            ModelSaveHelperFactory->>ModelSaveHelper : Select and Create
            activate ModelSaveHelper
        
            create participant Codegen
            ModelSaveHelper->>Codegen : Create
            Codegen-->>ModelSaveHelper : ret: cpp & so
    

            participant ZipArchiveWriter
            ModelSaveHelper->>ZipArchiveWriter : Save & Compress
            activate ZipArchiveWriter
            ZipArchiveWriter-->>ModelSaveHelper : ret: OM2
            deactivate ZipArchiveWriter
        end

        ModelSaveHelper-->>GeGenerator : ret: OM2
        deactivate ModelSaveHelper  
    end
```

基于 `ModelSaveHelperFactory` 工厂类扩展 OM2 的打包模块，用户可以灵活选择编译生成的 `GeRootModel` 的打包方式。`OfflineModelFormat` 新增可转换的模型类型 `OfflineModelFormat::OM_FORMAT_OM2`。

```mermaid
---
title: OM2 打包模块
---
classDiagram
	ModelSaveHelperFactory ..> ModelSaveHelper : Create
	ModelSaveHelper <|.. ModelHelper : Realization
	ModelHelper <|-- PreModelHelper : Inheritance
	ModelHelper <|-- NanoModelSaveHelper : Inheritance
	ModelSaveHelper <|.. MobileModelHelper : Realization
	ModelSaveHelper <|.. Om2PackageHelper : Realization
	Codegen <.. Om2PackageHelper : Dependency
	ZipArchiveWriter <.. Om2PackageHelper : Dependency
	class Om2PackageHelper {
		+SaveToOmRootModel()  // 动态&静态
		+SaveToOmModel()      // 静态
		+SetSaveMode()        // 在线与离线
		- SaveConstants()
		- SaveTbeKernels()
		- SaveModelInfo()
		- SaveManifest()
		- SaveCodegenArtifacts()
		- is_offline_
	}
```

以 zip 方式打包依赖第三方压缩库：

- [miniz](https://github.com/richgel999/miniz) 是 PT2 使用的 zip 三方库，具有单源文件、不依赖 zlib 等特点，该压缩库采用 MIT 协议，适用于 CANN 开源项目。
- zlib 是 GE 仓目前已引入的压缩库，除了提供“In-Memory”压缩解压的接口，还可额外编译 minizip 三方库实现压缩和解压缩。

受限于三方库引入的严格管控要求，我们选择直接复用已有的 `zlib-1.2.13`，在其基础上扩展构建 `minizip` 库，并以此实现 `ZipArchiveWriter`（负责打包）与 `RAIIZipArchive`（负责解压）模块。该方案形成了从编译到部署的闭环：图编译后，由 `ZipArchivePackager` 驱动打包生成 OM2 文件；加载时，则由 `RAIIZipArchive` 负责解压。上述实现均位于 `libom2_executor.so` 中，该库是 OM2 模型对 GE 的**最小运行时依赖**。

```mermaid
---
title: ZIP 压缩与解压缩模块
---
classDiagram
	class ZipArchiveWriter {
		- unzFile zip_archive_
		- std::string archive_path_
		- std::string base_name_
		- bool finalized_
		- std::unordered_set files_written_
     
		+ ZipArchiveWriter(archive_path: string)
		+ WriteFile(name: string, data: void*, size: size_t, compress: bool=fasle) bool
		+ WriteBytes(name: string, data: void*, size: size_t, compress: bool=fasle) bool
		+ WriteEndOfFile() bool
		+ IsGood() bool
		- InitArchive() bool
	}

	class RAIIZipArchive {
		- std::string zip_file_path_
		- unzFile zip_archive_
		- bool is_open_

		+ RAIIZipArchive(zip_path: string)
		+ ~RAIIMinizArchive()
		+ GetFileList()
		+ ExtractToFile(entry_name: string, output_dir: string) bool
		+ ExtractToMem(entry_name: string, buff_size: size_t) std::unique_ptr
		+ IsGood() bool
	}
	
	note for ZipArchiveWriter "位于libge_common_base.so<br>提供基础压缩功能"
    note for RAIIZipArchive "位于libom2_runtime.so<br>负责运行时解压"
```

### 模型代码 Codegen 流程

详细可参考 [OM2/RFC-002]()。

OM2 架构的核心演进是将编译生成的 GeRootModel 转换为可执行的 C++ 模型代码及其动态库。该过程由 OM2 的 Codegen 模块驱动，负责将计算图中算子编排、算子 Task 解析、模型执行逻辑转换为代码化的表达。生成流程如下所示：

```mermaid
graph TD
    %% 样式定义
    classDef start_end fill:#D1E0FF,stroke:#0052cc,stroke-width:2px;
    classDef process fill:#fff,stroke:#333;
    classDef loop_box fill:#f5f5f5,stroke:#666,stroke-dasharray: 5 5;

    Start([开始: 触发代码生成与编译]):::start_end --> Init[<b>初始化工程</b><br/>创建 TaskCodeGenerator 与 Program 实例]:::process
    
    Init --> Common[<b>生成公共逻辑</b><br/>写入非任务独有的公共代码]:::process

    subgraph Loop [<b>Task 代码迭代生成</b>]
        direction LR
        GenHelper[生成拼接 Args 代码]:::process
        GenExecute[生成 Task 下发执行代码]:::process
        WritePgm[将生成的代码写入 Program]:::process
        
        GenHelper --> GenExecute --> WritePgm
    end

    Common --> Loop
    Loop --> Print[<b>持久化</b><br/>CodePrinter 将 Program<br/>写入源码文件]:::process
    
    Print --> Compile[<b>编译构建</b><br/>调用工具链对生成的源码进行编译]:::process
    
    Compile --> End([结束: 返回编译产物/库文件]):::start_end

    %% 循环标注
    Loop -.->|遍历所有任务| Loop
```

### OM2 模型加载与执行流程

基于 ACL Model 接口加载、执行 OM2 模型的完整流程如下：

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

## 实现计划

### 阶段一：支持部分静态 Shape 模型转换为 OM2（2026/02/01~2026/03/30）

- [ ] 支持静态 Shape 模型转换为 OM2
- [ ] 支持 AI CORE 和 AI CPU 算子下沉执行
- [ ] 支持部分 Task 类型（详见 [《Task 支持列表》]()）

### 阶段二：完整支持静态 Shape 模型转换为 OM2（2026/03/30~2026/06/30）

- [ ] 规划中

## 兼容性与演进

### **性能影响**

**正面影响：**

- **启动速度提升**：模型从“数据+解释执行”变为“预编译代码”，消除加载时模型反序列化和属性解压缩开销，预计加载时间减少30%。
- **内存占用优化**：实现对 GE 执行时的最小依赖，降低执行时体积和加载阶段内存占用。

**潜在挑战：**

- **包体积增大**：当算子类型和算子数量较多时，Codegen 生成的代码文件和模型 so 可能较大，OM2文件可能比原始OM增大（目标体积膨胀小于等于5%）。
- **首次编译开销**：图编译阶段，需要额外的编译时间生成`data/runtime`中的可执行代码以及对应模型 so。
- **跨平台支持**：需要支持跨 OS 和 CPU 架构的编译能力，当前 toolkit 包中还不具备 ARM 平台编译 X86_64 模型 so 的交叉编译工具链。

### 架构影响

- 对图编译流程的影响：对 GE 图编译流程模型打包格式进行了扩展，除 OM、EXEOM 格式外，额外支持了 OM2 归档格式。
- 对图加载和图执行流程的影响：与当前 GE 的图加载、图执行流程时两套独立的模块，未来需要做到归一。

### 兼容性影响

- **ACL 接口支持**：OM2 全量继承 ACL 对 OM 模型的接口支持能力。
- **OM2 向后兼容**：低版本的CANN软件包环境上转换出的 OM 离线模型，支持在高版本的 CANN 软件包环境上运行，兼容 4 个版本周期，OM2 与之保持一致。OM2 目录变更（删除、更名、移动）的操作影响兼容性，需增加评审门禁。
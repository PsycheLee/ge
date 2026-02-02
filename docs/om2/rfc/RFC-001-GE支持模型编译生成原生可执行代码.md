# RFC-001：GE支持模型编译生成原生可执行代码

## 摘要

本提案旨在定义一种结构化离线模型归档格式（OM2），以重构当前 GE 使用的私有二进制 OM 格式。OM2 通过引入清晰、可扩展的目录结构和显式元数据描述，将模型结构、运行时代码、算子二进制与权重数据进行可视化组织，从而提升模型的**可解释性、可调试性与开发透明度**。

基于 OM2 格式，GE 编译器将引入 Codegen（代码生成）能力，支持将计算图直接编译为面向昇腾 NPU 的原生可执行代码。该特性旨在打破传统图引擎将处理逻辑封装为“黑盒”的限制，实现模型加载与执行流程的深度透明化。同时，OM2 保持与现有 OM 内部分区语义及模型表达能力的一致性，为后续工具链扩展、多模型打包及调试能力增强提供基础。

## 动机

### 背景

OM 是华为昇腾 AI 处理器专用的离线模型格式，它由图编译器将原始模型进行深度优化后生成，用于在 NPU 上实现高性能推理，或作为编译缓存载体来减少重复编译的耗时。当前 GE 使用的 OM 模型文件采用私有二进制格式，模型结构、算子二进制、权重数据被封装在单一文件中，内部组织与分区语义对开发者不可见。该模式降低了模型的可解释性与可验证性，模型内容难以被直接检查、分析或复用，也提高了第三方工具与工程接入的门槛。

在模型调试与性能分析方面，现有流程仍呈现“黑盒”状态。用户模型在编译优化后，其最终执行单元与原始代码之间缺乏直观映射，导致调试依赖日志、昇腾工具等间接分析手段。该模式不仅增加了问题定位的门槛，也限制了开发者在模型开发阶段对算子级行为与性能瓶颈的深入理解。

### 目标

在保持现有 OM 模型表达能力与执行语义不变的前提下，引入更透明的模型归档与执行形态，需要同时满足可扩展性与高性能的双重要求。模型归档不仅需承载结构、权重、算子与运行时代码，还需避免因格式开放而引入额外的加载和运行开销。此外，若模型执行形态需要支持更精细的调试与性能分析，其编译产物必须能够与系统级调试与 Profiling 工具自然协同，这对模型归档格式与代码生成方式等方面提出了特性继承一致性要求。

- **透明可扩展的模型归档格式**：OM2 的结构化打包显著提升模型归档文件的自描述性与可读性，开发者通过 zip 工具实现解压、打包，降低第三方工具解析模型的门槛。
- **源码级映射体验**：提供对标 PyTorch Eager 模式的调试直觉，实现从用户层原始模型到 NPU 实际下发执行算子的**源码级直观映射**。
- **原生调试集成**：支持通过模型代码生成（Codegen）配合 gdb/msprof 等工具，在开发阶段实现模型性能 Profiling、算子异常的定位，告别黑盒分析。
- **高效低依赖的推理部署**：通过预编译的原生代码，降低模型加载时的解析时间开销，进一步缩减 Runtime 执行时的体积。
- **灵活可扩展的开发模式**：由 GE 完成算子编译与 Task 调度，用户可通过 dlopen so 方式进行二次开发（如叠加 AclGraph），实现更灵活的部署、调试和性能优化能力。

## 详细设计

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

### 压缩与解压缩模块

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

### 基于 AST 的 多语言 Codegen 模块

详细可参考 [OM2/RFC-002]()。

### OM2对GE最小执行时依赖

详细可参考 [OM2/RFC-003]()。

### ACL 支持加载和执行 OM2

详细可参考 [OM2/RFC-004]()。

## 实现计划

### 阶段一：支持部分静态 Shape 模型转换为 OM2（2026/02/01~2026/03/30）

- [ ] 支持静态 Shape 模型转换为 OM2
- [ ] 支持 AI CORE 和 AI CPU 算子下沉执行
- [ ] 支持部分 Task 类型（详见 [《Task 支持列表》]()）

### 阶段二：完整支持静态 Shape 模型转换为 OM2（2026/03/30~2026/06/30）

- [ ] 规划中

## 影响分析

### **性能影响**

**正面影响：**

- **启动速度提升**：模型从“数据+解释执行”变为“预编译代码”，消除加载时模型反序列化和属性解压缩开销，预计加载时间减少30%-50%。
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
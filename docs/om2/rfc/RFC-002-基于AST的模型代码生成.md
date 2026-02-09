# RFC-002：基于AST的模型代码生成

## 摘要

本提案提出了一种基于AST（抽象语法树）的模型代码生成方案，通过将传统二进制OM模型转换为结构清晰、可阅读调试的源代码形式，旨在显著提升模型加载性能与调试效率。该方案支持生成模块化的C++执行代码，使用户能够直观理解模型执行流程，并可直接在源码中插入调试逻辑以快速定位精度等问题。通过统一的中间表示层设计，未来可扩展支持Python等多种语言，为昇腾AI处理器的模型交付与调试提供了更透明、高效的解决方案。

## 动机

### 提高可读性
在现有模型交付与执行流程中，OM 文件作为昇腾 AI 处理器使用的离线模型格式，承担的是编译结果的承载与执行时的驱动作用。模型相关的信息以二进制形式呈现，在执行时按照一定的规则在 GE 内部完成模型的加载和执行。

OM 文件并不以表达模型的结构语义或执行意图为目标。模型在 NPU 上的实际执行形态，包括模型生成的Task信息，以及流和内存资源的信息，均无法通过 OM 文件被直接理解。在这种情况下，模型执行行为的分析主要依赖运行时日志、调试工具或经验推断，用户无法仅通过模型产物本身建立起从用户层模型到实际下发执行算子的清晰对应关系。这在模型调试、执行行为排查以及性能分析过程中带来了明显限制。

#### 示例

以如下盘古网络的定位问题流程为例，由于当前GE的OM模型的“黑盒”问题，导致用户使用GE入图后，如果产生精度问题，需要借助多个额外工具来确定问题根因及归属。且这些工具往往使用起来有一定门槛，往往定位过程中需要华为工程师介入，使得问题定位周期长、流程复杂。

```mermaid
flowchart LR
    A["问题发现<br/>盘古图模式精度问题"] --> B["复现问题<br/>缩小数据/减少token"] --> C["定位差异点<br/>比对logits输出"] --> D["获取整网所有算子输出数据<br/><font color='red'>工具：data dump</font>"] --> E["数据比对<br/><font color='red'>工具：msit工具</font>"]
    
    E --> F{问题分类}
    
    F -->|单个算子精度| G["定位第一个精度有误的算子<br/><font color='red'>工具：GE dump图、data dump</font>"] --> H["单个算子复现精度问题<br/><font color='red'>工具：data dump</font>"] --> I["确认问题归属，找对应责任田开发详细定位"]
    F -->|融合算子问题| M["定位到第一个精度有误的融合算子<br/><font color='red'>工具：GE dump图、data dump</font>"] --> N["关闭融合算子pass并验证是否由于融合导致问题"] --> I
    F -->|内存踩踏| J["内存分析<br/><font color='red'>工具：内存工具</font>"] --> K["确认出现踩踏的算子"] --> I
    
    I --> L["🔚 定位完成<br/><font color='red'>4+工具 多轮传递</font>"]
```

基于源码生成的模型执行能力为这一问题提供了新的路径。通过生成可直接阅读和调试的模型执行代码，计算图的实际执行逻辑能够以源码形式被显式呈现，使得用户和开发者可以更直观地理解模型在NPU上的实际执行方式。同时，用户可以直接在生成的代码中插入调试逻辑或导出中间结果，从而显著减少对各类专用调试工具的依赖，简化问题定位流程。以如上提到的盘古图模式精度问题为例，若使用这种新的源码生成方式进行定位，其流程将大幅简化：

```mermaid
flowchart LR
    A["问题发现<br/>盘古图模式精度问题"] --> B["复现问题<br/>缩小数据/减少token"] --> C["定位差异点<br/>比对logits输出"] --> D["在模型源代码中打印输出并定位到第一个精度有问题的算子"]
    
    D --> E{问题分类}
    
    E -->|单个算子精度| G["修改源码为仅下发单个算子并复现问题"] --> I["确认问题归属，找对应责任田开发详细定位"]
    E -->|融合算子问题| M["在源码中将融合算子替换为不做融合的算子Task验证"] --> I
    E -->|内存踩踏| J["源码中打印地址、内存大小等信息定位"] --> I
    
    I --> L["🔚 定位完成"]
```

### 提升模型加载性能

在现有执行流程中，传统 OM 模型在加载阶段存在较为明显的性能开销。模型加载时需要对序列化的模型文件进行反序列化，并解析模型结构与算子属性等信息，以构建加载执行时所需的内部表示，这一过程引入了额外的耗时。

OM2 在编译阶段即生成可直接执行的模型源代码，并将模型加载和执行过程中所依赖的关键信息（如算子属性、结构描述等）通过 codegen 的方式直接固化到代码中。这些信息在传统 OM 中需要在模型加载阶段通过解析模型文件动态生成，而 OM2 由于在编译期已完成相关处理，模型加载阶段无需再进行模型信息解析，从而显著降低了加载阶段的性能开销。

对 OM 与 OM2 的模型体积和加载性能进行了穿刺分析，结果如下，相比传统 OM 形式，OM2 在模型体积控制和加载性能方面都表现更优。

<table>
  <thead>
    <tr>
      <th rowspan="2">模型名称</th>
      <th colspan="4">OM模型文件</th>
      <th colspan="2">OM2模型文件</th>
    </tr>
    <tr>
      <th>模型大小/MB</th>
      <th>文件加载总耗时/ms</th>
      <th>文件读取耗时/ms</th>
      <th>文件解析耗时/ms</th>
      <th>模型大小/MB</th>
      <th>文件加载总耗时/ms</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>resnet50</td>
      <td><strong>49.34</strong></td>
      <td><strong>64.96</strong></td>
      <td>32.98</td>
      <td>31.98</td>
      <td><strong>49.21</strong></td>
      <td><strong>43.31</strong></td>
    </tr>
    <tr>
      <td>resnet152_Opset16</td>
      <td><strong>121.64</strong></td>
      <td><strong>164.98</strong></td>
      <td>72.31</td>
      <td>31.98</td>
      <td><strong>49.21</strong></td>
      <td><strong>43.41</strong></td>
    </tr>
    <tr>
      <td>deberta_Opset16</td>
      <td><strong>265.33</strong></td>
      <td><strong>323.75</strong></td>
      <td>167.17</td>
      <td>156.58</td>
      <td><strong>264.09</strong></td>
      <td><strong>167.90</strong></td>
    </tr>
  </tbody>
</table>

### 目标

生成的源代码本质上是对模型信息的深度表达，它不仅要涵盖传统OM文件所包含的完整模型信息，还需要完全支持与原始OM相同的运行时执行能力。在此基础上，源代码还应帮助用户更深入地理解图引擎在模型加载与执行过程中的内部机制，并为用户提供更精细、更灵活的功能调试手段。

- **可读性**：生成的代码需清晰呈现经过图编译流程后模型的所有关键信息，例如算子任务的调度顺序、模型执行所需的资源分配、输入输出之间的内存复用关系等。用户可以通过阅读代码直观理解模型的加载流程与执行路径。
- **可调试性**：用户可在代码任意位置添加日志或设置断点，实时观察加载与执行过程中的参数与变量状态。此外，通过在算子任务之间插入内存拷贝任务，用户可获取任意中间算子的精度数据，从而精准定位并调试模型中的问题。
- **可扩展性**：基于生成的源码，开发者可以根据实际需求对模型执行流程进行调整或扩展，例如插入算子任务、更换算子二进制实现、变更输入输出内存等，为模型的优化、验证和二次开发提供更高的灵活性。


#### 生成代码预览

以如下包含Add和MatMul两个算子的简单计算图为例：

```mermaid
graph TD
    add_input0 --> Add
    add_input1 --> Add
    Add --> MatMul
    matmul_input1 --> MatMul
```

以静态shape入图场景为例，在模型加载阶段，算子Task下发的核心代码将按照如下形式生成。这段代码清晰展示了算子的输入输出内存复用关系、流分配、任务下发的配置信息，使用户能够直观理解模型的加载和执行流程：

```cpp
// Add
// 获取算子输入输出
// Dtype: INT32, Origin Format: ND, Format: ND, Origin Shape: [1, 2], Shape: [1, 2]
auto add_input0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 2560);
// Dtype: INT32, Origin Format: ND, Format: ND, Origin Shape: [1, 2], Shape: [1, 2]
auto add_input1 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 3072);
// Dtype: INT32, Origin Format: ND, Format: ND, Origin Shape: [1, 2], Shape: [1, 2]
auto add_output0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 0);
LaunchKernelCfgHolder add_cfg_holder;
AssembleLaunchConfig(add_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
// 算子任务下发
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({add_input0, add_input1, add_output0}, func_handles_[0], 1, stream_list_[0], &add_cfg_holder.cfg)));
// MatMul
// 获取算子输入输出
// Dtype: INT32, Origin Format: ND, Format: ND, Origin Shape: [2, 1], Shape: [2, 1]
auto matmul_input1 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 3584);
// Dtype: INT32, Origin Format: ND, Format: ND, Origin Shape: [1, 1], Shape: [1, 1]
auto matmul_output0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 1024);
LaunchKernelCfgHolder matmul_cfg_holder;
AssembleLaunchConfig(matmul_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
// 算子任务下发
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({matmul_output0, matmul_input1, matmul_output0}, func_handles_[1], 1, stream_list_[0], &matmul_cfg_holder.cfg)));
```

如果用户需要使用生成的源码进行精度问题调试，例如需要检查模型中Add算子的输出是否符合预期，可以直接在生成的代码中插入d2h内存拷贝操作来获取中间结果：
```cpp
// Add
...
// Dtype: INT32, Origin Format: ND, Format: ND, Origin Shape: [1, 2], Shape: [1, 2]
auto add_output0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 0);
...
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({add_input0, add_input1, add_output0}, func_handles_[0], 1, stream_list_[0], &add_cfg_holder.cfg)));

// 按照输出的dtype和shape申请host内存
auto add_output0_size = 1 * 2 * sizeof(int32_t);
OM2_CHK_STATUS(aclrtMallocHost(&add_output0_host_, add_output0_size));
// 插入d2h的memcpy任务
OM2_CHK_STATUS(aclrtMemcpyAsync(add_output0_host_, add_output0_size, add_output0, add_output0_size, ACL_MEMCPY_DEVICE_TO_HOST, stream_list_[0]));

// MatMul
...
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({matmul_output0, matmul_input1, matmul_output0}, func_handles_[1], 1, stream_list_[0], &matmul_cfg_holder.cfg)));
```

然后在模型执行结束后同步流并输出结果：
```cpp
// 模型执行
OM2_CHK_STATUS(aclmdlRIExecuteAsync(model_handle_, exe_stream));
OM2_CHK_STATUS(aclrtSynchronizeStream(exe_stream));
// 打印add算子输出值
OM2_CHK_STATUS(om2::PrintTensorData(add_output0_host_));
```
## 详细设计

### OM2Model

为清晰管理模型生成的源代码，我们使用 Om2Model 类来封装模型加载和执行的完整流程。该类将流程划分为多个明确的阶段，每个阶段都有对应的对外接口，包括资源初始化、算子二进制注册、任务下发、同步/异步执行以及资源释放。

```cpp
class Om2Model {
 public:
  Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void *host_weight_mem_ptr);
  ~Om2Model();
  aclError InitResources(); // 模型资源初始化
  aclError RegisterKernels(); // 算子Task二进制注册
  aclError Load(); // 模型中的算子Task下发
  aclError Run(size_t input_count, void **input_data, size_t output_count, void **output_data); // 同步模型执行
  aclError RunAsync(aclrtStream &exe_stream, size_t input_count, void **input_data, size_t output_count, void **output_data); // 异步模型执行
  aclError ReleaseResources(); // 资源释放
};
```

| 接口名 | 阶段 | 接口具体做的事情 |
|--------|------|-----------------|
| **InitResources** | 资源初始化 | • 申请Device内存（Feature Map、权重内存）<br>• 创建模型流、Label、Event等执行时资源<br>• 模型初始化及模型流绑定 |
| **RegisterKernels** | 资源初始化 | • 加载算子二进制文件<br>• 将算子kernel注册到Runtime<br> |
| **Load** | 加载 | • 获取Task输入输出Workspace地址 <br>• 拼接调用Runtime接口下发Task时使用的args <br>• 将Task下沉到执行流 |
| **Run / RunAsync** | 执行 | • 同步/异步执行模型推理 |
| **ReleaseResources** | 资源释放 | • 释放Device内存<br>• 清理执行时资源<br> |

第一阶段的计划包含C++的源码生成，考虑到实际使用场景，我们将 Om2Model 的实现拆分为多个模块化文件。这样做主要有两个优势：

1. 提升代码可读性：对于大型模型，生成的源代码可能长达数万行，拆分后便于开发者快速定位和理解特定功能的实现

2. 优化编译效率：拆分后可通过 CMake 并行编译各模块，显著缩短大型模型的编译时间

生成代码如下组织结构，每个模块实现特定功能，并配套 CMake 编译文件，用户可手动编译生成动态库：

```text
<model_name>.om2
+-- data
| +-- model_0
|     +-- runtime
|         +-- <model_name>_kernel_reg.cpp   # 算子二进制注册
|         +-- <model_name>_load_and_run.cpp # 加载执行
|         +-- <model_name>_resources.cpp    # 资源管理
|         +-- <model_name>_interface.h      # 类、C接口、公共宏定义
|         +-- CMakeLists.txt                # 项目编译配置文件
|         +-- lib<model_name>.so            # 编译生成的动态库
```

各源文件负责实现 Om2Model 的特定对外接口，对应关系如下：

```mermaid
graph TD
    A[Om2Model 类接口实现] --> B[&lt;model_name&gt;_interface.h]
    A --> C[&lt;model_name&gt;_resources.cpp]
    A --> D[&lt;model_name&gt;_kernel_reg.cpp]
    A --> E[&lt;model_name&gt;_load_and_run.cpp]
    
    B --> B1[类定义]
    B --> B2[C接口声明]
    B --> B3[公共宏定义]
    
    C --> C1[Om2Model::InitResources]
    C --> C2[Om2Model::ReleaseResources]
    
    D --> D1[Om2Model::RegisterKernels]
    
    E --> E1[Om2Model::Load]
    
    E --> E2[Om2Model::Run]
    E --> E3[Om2Model::RunAsync]
    
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style B fill:#ccf,stroke:#333,stroke-width:1px
    style C fill:#cfc,stroke:#333,stroke-width:1px
    style D fill:#fcc,stroke:#333,stroke-width:1px
    style E fill:#ffc,stroke:#333,stroke-width:1px
```

### AST

我们采取AST（抽象语法树）的方式来实现源码生成，核心是构建一套统一的中间表示层，以支持“一树多码，语异行同”的目标。具体来说，我们先将模型需要生成的源码翻译为与具体语言无关的AST。在此基础之上，我们可以分别为C++和Python（后续支持）实现各自的后端代码生成器（Emitter）。这样做的主要优势是：

**降低维护成本**：模型的核心执行逻辑只需在AST层面定义和维护一次，避免了为不同语言重复开发和维护多套生成逻辑，降低了同步和更新的成本。

**提高扩展灵活性**：当前我们首先生成C++代码，后续扩展Python支持时，只需新增针对Python的代码生成器，AST前端的构造和优化逻辑可以完全复用。

当前实现的AST设计参考了业界成熟的方案（如LLVM IR、ESTree），采用Visitor模式组织节点遍历，并定义了基础的Ast Node抽象。对于代码生成，设计了专门的CppEmitter，为每一种Ast Node类型实现对应的生成逻辑。

```mermaid
---
title: AST
---
classDiagram
    direction TB
    
    %% Base AST
    class AstNode {
        <<abstract>>
    }

    %% Stmt
    class Stmt {
        <<abstract>>
    }

    %% Expr
    class Expr {
        <<abstract>>
    }

    %% Type
    class Type {

    }

    %% Decl
    class Decl {

    }

    class FunctionDecl {
        +const char *name
        +const Type* return_type
        +ParamVarDecl** params
        +Stmt** body
    }
    Decl <|-- FunctionDecl

    %% Relations
    AstNode <|-- Stmt : Inheritance
    AstNode <|-- Expr : Inheritance

    Stmt <|.. ExprStmt : Realization
    Stmt <|.. DeclStmt : Realization
    Stmt <|.. RawCodeStmt : Realization


    Expr <|.. LiteralExpr : Realization
    Expr <|.. BinaryExpr : Realization
    Expr <|.. UnaryExpr : Realization
    Expr <|.. IdExpr : Realization
    Expr <|.. CallExpr : Realization
```

在第一阶段，暂时使用RawCodeStmt节点来生成所有代码。该节点直接接受一个原始字符串作为内容，并在生成时原样输出，因此目前这部分实现仍是与具体语言（C++）强相关的。这样做是为了尽快实现端到端的代码生成能力，验证整体流程。

```cpp
// ctx用于Ast Node的统一内存管理，codes用于传入不同类型语言的字符串
RawCodeStmt *RawCodeStmt::Create(AstContext &ctx, const std::map<RawCodeLangType, std::string> &codes);
```

后续将逐步引入更多语言无关的AST节点类型（如各类表达式、语句节点），逐步替换RawCodeStmt，使AST真正成为与后端语言解耦的中间表示层，从而更优雅、更结构化地支持多语言代码生成。

### 基于Task类型的源码生成

生成的代码按功能模块被组织到不同的源码文件中，每个文件负责特定的执行逻辑。这种组织方式通过Program数据结构实现，该数据结构按照前述介绍的几个模块化文件（接口头文件、二进制注册文件、资源管理文件、加载执行文件、构建配置文件）进行分区存储。每个分区存储的是AST Node而非最终代码字符串，这使得代码生成过程分为两个阶段：AST构建阶段和代码输出阶段。

在生成的源码中，存在两类代码：

- Task下沉逻辑：不同类型的Task需要调用不同的runtime接口完成下发，其相关的args拼接、流分配等逻辑是不一样的，需要区分处理。这部分逻辑对应OM2Model::Load的实现。

- 公共逻辑：与具体语言无关的基础设施代码，如资源管理、算子二进制注册、内存分配等。公共部分包含Om2Model中除了OM2Model::Load以外的其他实现。

为处理Task下沉逻辑和其他每种task需要单独处理的逻辑，我们设计了TaskCodeGenerator抽象基类及其工厂机制，每个任务类型对应一个具体的生成器实现。这样不同任务类型的代码生成逻辑相互独立，方便后续新增任务类型。

```mermaid
classDiagram
    %% 主控制器模块
    class Om2Codegen {
        负责整个代码生成流程的调度
        管理临时工作空间
        最终编译生成动态库
    }

    class ProgramGenerator {
        生成各个源码文件的内容
        包含所有公共逻辑代码的生成
        调用TaskCodeGenerator生成Task下沉逻辑
    }

    %% AST相关模块
    class AstNode {
        <<抽象基类>>
        语法树节点的基类
        支持Visitor模式遍历
        语言无关的中间表示
    }

    class CppEmitter {
        将AstNode转换为C++代码
        实现Visitor模式
        每个节点类型有对应的生成逻辑
    }

    %% 任务代码生成模块
    class TaskCodeGeneratorFactory {
        <<工厂类>>
        根据任务类型创建对应的代码生成器
    }

    class TaskCodeGenerator {
        <<抽象基类>>
        特定任务类型的代码生成器基类
        生成算子Task下沉逻辑的代码
    }

    %% 文件输出模块
    class Om2CodePrinter {
        将生成的代码写入对应文件
        管理生成文件的路径
        支持多文件输出
    }

    %% 上下文和数据结构
    class Om2CodegenContext {
        包含代码生成所需的所有上下文信息
        模型、参数、资源等
    }

    class Program {
        按文件索引组织的AstNode数组
        存储各个文件的代码内容
        存储的代码内容为AstNode
    }

    %% 关系定义
    Om2Codegen --> Om2CodegenContext : 使用
    Om2Codegen --> TaskCodeGeneratorFactory : 调用
    Om2Codegen --> ProgramGenerator : 调用
    Om2Codegen --> Om2CodePrinter : 调用
    Om2Codegen --> CppEmitter : 使用
    
    ProgramGenerator ..> Program : 填充
    ProgramGenerator --> TaskCodeGenerator: 调用
    
    TaskCodeGeneratorFactory --> TaskCodeGenerator : 创建

    TaskCodeGenerator ..> Program: 填充
    
    Program o-- AstNode : 包含
    
    CppEmitter ..> AstNode : 访问
    
    Om2CodePrinter ..> Program : 读取
```

整个代码生成流程遵循如下层次结构：
- AST构建阶段：
    - ProgramGenerator负责生成所有公共逻辑代码，创建对应的AST节点并填充到Program的相应模块分区中。
    - 对于模型中的每个任务，通过对应的TaskCodeGenerator生成其特有的下发和执行代码的AST节点，同样按模块划分存储到Program中。

- 代码输出阶段：

    - 在所有AST节点构建完成后，Om2Codegen通过对应的Emitter（如CppEmitter）遍历Program中的各个AST节点。Emitter负责将语言无关的AST节点转换为具体语言的源代码字符串。
    - 最后调用Om2CodePrinter将生成的源代码字符串写入对应的文件，并最终编译为动态库

```mermaid
sequenceDiagram
    participant Caller as OM2
    participant OM2 as Om2Codegen
    participant Factory as TaskCodeGeneratorFactory
    participant Prog as ProgramGenerator
    participant Gen as TaskCodeGenerator
    participant Pgm as Program
    participant Prt as CodePrinter

    Caller ->> OM2: 触发整体代码生成和编译流程
    OM2 ->> Factory: 为模型中所有任务创建TaskCodeGenerator
    Factory ->> OM2: 返回TaskCodeGenerator数组
    OM2 ->> Pgm: 创建Program
    Prog ->> Pgm: 生成并写入源代码中非任务独有逻辑的公共代码

    loop 遍历TaskCodeGenerator数组并生成Task独有逻辑的代码
        Prog ->> Gen: 生成Task下发辅助函数实现代码
        Prog ->> Pgm: 将生成的代码写入Program

        Prog ->> Gen: 生成Task下发代码
        Prog ->> Pgm: 将生成的代码写入Program
    end

    OM2 ->> Prt: 将Program中的代码写入文件
    Prt ->> OM2: 返回生成的源代码文件路径
    OM2 ->> OM2: 调用编译工具链，对生成的程序进行编译
    OM2 -->> Caller: 返回编译结果或可执行/库产物
```

#### Task Codegen交付件

如果开发者需要新增一种Task类型的代码生成支持，需要完成以下交付件：
- TaskCodeGenerator派生类实现：继承自TaskCodeGenerator基类，当前基类中定义了以下关键函数需要派生类实现：
```cpp
// 生成该Task类型单独的任务下发代码。该函数会根据具体算子信息，生成任务下发的具体调用，包括输入输出张量地址获取、配置参数组装等。
virtual Status GenTaskDistributionCode(TaskDistributionContext &context) = 0;

// 生成该Task类型的辅助函数和数据结构定义。这些实现代码主要是GenTaskDistributionCode中会调用的运行时接口封装或辅助函数，如配置组装函数、任务分发函数等。
virtual Status GenDistributionImplCode(TaskDistributionImplContext &context) = 0;

// 从TaskDef中解析对应的算子索引
virtual int64_t ParseOpIndex(const domi::TaskDef &task_def);
```

- 注册宏调用：在实现文件中使用REGISTER_TASK_CODE_GENERATOR宏，将Task类型与对应的生成器类进行注册绑定。
```cpp
// MODEL_TASK_KERNEL为task type枚举，KernelTaskCodeGenerator为实现的TaskCodeGenerator派生类
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_KERNEL, KernelTaskCodeGenerator);
```

#### Codegen数据结构 - Context

为提升代码生成的可维护性与规范性，我们采用了结构化的上下文参数封装设计。该设计将所有代码生成过程所需的参数和状态集中管理，既避免了参数在函数间的散落传递，又确保了不同层次的代码生成任务能够仅访问其必需的最小信息集。

对于公共逻辑部分的代码，将整个模型代码生成所需的全部参数和资源封装到统一的上下文结构中：
```cpp
struct Om2CodegenContext {
  ge::GeModelPtr ge_model; // 模型编译后的产物
  Om2RuntimeParam runtime_param; // 执行时使用参数，包含流数量、二进制数量等 
  std::vector<TaskCodeGeneratorPtr> task_code_generator_list; // 用于生成Task下沉逻辑
  std::unordered_map<std::string, uint32_t> func_handle_indices; // 用于算子task下发时找到对应二进制句柄使用
  AstContext ast_ctx; // 用于创建AstNode
};
```

针对Task下沉的代码生成，我们遵循"最小信息原则"进行二次封装。每个代码生成函数仅能访问其必需的信息，避免无关参数的干扰：

```cpp
// GenTaskDistributionCode使用
struct TaskDistributionContext {
  AstContext &ast_ctx; // 用于创建AstNode
  std::vector<AstNode *> &nodes; // 输出，返回生成的AstNode
  const OpDescPtr op_desc; // OpDesc，包含输入输出等图的相关信息
  const domi::TaskDef &task_def; // Task的编译产物
  int64_t op_index; // 算子索引
  std::unordered_map<int64_t, std::string> &data_offset_to_varname; // Data的偏移到变量名映射
  std::unordered_map<int64_t, std::string> &weight_offset_to_varname; // 权重的偏移到变量名映射
  std::unordered_map<std::string, uint32_t> &func_handle_indices; // 用于算子task下发时找到对应二进制句柄使用
};

// GenDistributionImplCode使用
struct TaskDistributionImplContext {
  AstContext &ast_ctx; 
  std::vector<AstNode *> &nodes; 
};
```

## 实现计划
### 阶段一：支持基于RawCodeStmt实现生成cpp源码能力（2026/02/01~2026/03/30）
- [ ] 支持Ast基础框架能力
- [ ] 使用RawCodeStmt实现生成cpp源码的能力
### 阶段二：补齐其他类型Ast Node并实现生成Python源码能力 (2026/04/01~2026/06/30)
- [ ] 补齐其他常见的语言无关的Ast Node实现
- [ ] 使用其他类型Ast Node并逐步替代代码中的RawCodeStmt
- [ ] 实现生成Python源码的能力

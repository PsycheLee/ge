# RFC-002：基于AST的模型代码生成

## 动机

### 提高可读性
在现有模型交付与执行流程中，OM 文件作为昇腾 AI 处理器使用的离线模型格式，承担的是编译结果的承载与运行时执行的驱动作用。模型相关的信息以二进制形式进行组织，并按照既定格式进行解析与使用。

OM 文件并不以表达模型的结构语义或执行意图为目标。模型在 NPU 上的实际执行形态，包括任务的拆分方式、调度关系，以及流和内存资源的使用情况，在 OM 层面均是隐式存在的，难以被直接理解或验证。

在这种情况下，模型执行行为的分析主要依赖运行时日志、调试工具或经验推断，用户无法仅通过模型产物本身建立起从用户层模型到实际下发执行算子的清晰对应关系。这在模型调试、执行行为排查以及性能分析过程中带来了明显限制。

#### 示例

基于 AST 的模型代码生成机制为这一问题提供了新的路径。通过将计算图映射为结构化、可阅读的中间表示（AST），并进一步生成对应的执行代码，模型的执行逻辑能够以源码形式被显式呈现，从而使用户和开发者可以更直观地理解模型在 NPU 上的实际执行方式。

### 提升模型加载性能

在现有执行流程中，OM 模型在加载阶段存在较为明显的性能开销，模型体积和加载时延对整体执行效率产生直接影响。针对该问题，对 OM 与 OM2 的模型体积和加载性能进行了穿刺分析。分析结果显示，相比传统 OM 形式，OM2 在模型体积控制和加载性能方面表现更优。

### 目标

生成的源代码本质上是对模型信息的深度表达，它不仅要涵盖传统OM文件所包含的完整模型信息，还需要完全支持与原始OM相同的运行时执行能力。在此基础上，源代码还应帮助用户更深入地理解图引擎在模型加载与执行过程中的内部机制，并为用户提供更精细、更灵活的功能调试手段。

- **可读性**：生成的代码需清晰呈现经过图编译流程后模型的所有关键信息，例如算子任务的调度顺序、模型执行所需的资源分配、输入输出之间的内存复用关系等。用户可以通过阅读代码直观理解模型的加载流程与执行路径。
- **可调试性**：用户可在代码任意位置添加日志或设置断点，实时观察加载与执行过程中的参数与变量状态。此外，通过在算子任务之间插入内存拷贝任务，用户可获取任意中间算子的精度数据，从而精准定位并调试模型中的问题。
- **可扩展性**：


#### 生成代码预览

生成的源代码会按照如下的格式展示（当前阶段仅做cpp源码，以此为例），按照模型加载过程中的流程拆分成多个文件进行展示，同时会生成CMake文件供用户手动编译生成动态库。

```text
<model_name>.om2
+-- data
| +-- model_0
| +-- runtime
| +-- <model_name>_args_manager.cpp # 算子任务下发参数管理 
| +-- <model_name>_kernel_reg.cpp   # 算子二进制注册
| +-- <model_name>_load_and_run.cpp # 加载执行
| +-- <model_name>_resources.cpp    # 资源管理
| +-- <model_name>_interface.h      # 类、C接口、公共宏定义
| +-- CMakeLists.txt                # 用于编译
| +-- lib<model_name>.so            # 编译生成的动态库
```
假设一个模型中包含了如下算子：

```mermaid
graph TD
    Data1 --> Add
    Data2 --> Add
    Add --> MatMul
    Data3 --> MatMul
```

则这部分在模型加载时做算子任务下发的代码会生成如下，生成的代码可表达出模型中的算子任务类型以及输入输出等信息：

```cpp
// Add
auto add_input0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 2560);
auto add_input1 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 3072);
auto add_output0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 0);
LaunchKernelCfgHolder add_cfg_holder;
AssembleLaunchConfig(add_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({add_input0, add_input1, add_output0}, func_handles_[0], 1, stream_list_[0], &add_cfg_holder.cfg)));
// MatMul
auto matmul_input1 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 3584);
auto matmul_output0 = GET_TENSOR_ADDR(total_dev_mem_ptr_, 1024);
LaunchKernelCfgHolder matmul_cfg_holder;
AssembleLaunchConfig(matmul_cfg_holder, {0U, ACL_RT_ENGINE_TYPE_AIC, 0U, false, false, 0U});
OM2_CHK_STATUS((KernelTaskDistribute<2, 1>({matmul_output0, matmul_input1, matmul_output0}, func_handles_[1], 1, stream_list_[0], &matmul_cfg_holder.cfg)));
```

## 详细设计

### AST

### 基于Task类型的源码生成

#### 代码示例

## 实现计划
### 阶段一：支持基于RawCodeStmt实现生成cpp源码能力（2026/02/01~2026/03/30）
- [ ] 支持Ast基础框架能力
- [ ] 使用RawCodeStmt实现生成cpp源码的能力
### 阶段二：补齐其他类型Ast Node并实现生成Python源码能力 (2026/04/01~2026/06/30)
- [ ] 补齐其他类型Ast Node，包含常见Stmt和Expr Node
- [ ] 使用其他类型Ast Node逐步替代掉代码中动态生成部分使用的RawCodeStmt
- [ ] 实现生成Python源码的能力
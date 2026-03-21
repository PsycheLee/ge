# RFC-005: OM2 支持地址刷新

## 摘要
在CANN（Compute Architecture for Neural Networks）静态图执行流程中，地址刷新是连接“图编译”与“图执行”的关键环节，其核心作用是为Device侧任务（task）准备准确的运行时内存地址参数。具体流程如下：
1. 阶段划分：编译与执行的解耦
静态图执行分为图编译和图执行两个阶段：
图编译：将原始神经网络模型转换为可存储、可复用的OM2模型文件（Offline Model v2），该文件包含模型的计算逻辑、算子信息及内存需求描述。
图执行：加载OM2文件并驱动其在Device侧（如昇腾AI处理器）运行，地址刷新即发生在该阶段的初期。
2. 地址刷新的核心流程
地址刷新围绕“内存分配-地址映射-参数填充”展开，具体步骤如下：
解析OM2模型：从OM2文件中提取所有待执行的task（对应模型中的算子或计算单元），并统计每个task所需的内存大小（如输入/输出张量、临时缓冲区等）。
申请Device内存：汇总所有task的内存需求，计算总内存大小后向Device侧申请一块连续的内存区域，获取其基地址（base address）。
计算task地址：以基地址为起点，根据每个task的内存偏移量，计算出该task在Device侧的实际内存地址（如输入地址、输出地址、权重地址等）。
刷新task入参：将上述计算出的地址作为调用RTS（Runtime Service）接口的参数，填充到对应task的执行上下文中，确保Device侧执行时能正确访问内存数据。
3. 核心价值
地址刷新解决了“编译期静态内存规划”与“执行期动态内存分配”的匹配问题，通过将OM2模型中的逻辑内存需求映射到Device侧的实际物理内存，为后续task的正确执行提供了基础保障。

## 动机

### 背景
OM 是华为昇腾 AI 处理器专用的离线模型格式，它由图编译器将原始模型进行深度优化后生成，用于在 NPU 上实现高性能推理，或作为编译缓存载体来减少重复编译的耗时。当前 GE 使用的 OM 模型文件采用私有二进制格式，模型结构、算子二进制、权重数据被封装在单一文件中，内部组织与分区语义对开发者不可见。该模式降低了模型的可解释性与可验证性，模型内容难以被直接检查、分析或复用，也提高了第三方工具与工程接入的门槛。

在模型调试与性能分析方面，现有流程仍呈现“黑盒”状态。用户模型在编译优化后，其最终执行单元与原始代码之间缺乏直观映射，导致调试依赖日志、昇腾工具等间接分析手段。该模式不仅增加了问题定位的门槛，也限制了开发者在模型开发阶段对算子级行为与性能瓶颈的深入理解。


### 目标
在保持现有 OM 模型表达能力与执行语义不变的前提下，支持通过模型代码生成（Codegen） 生成执行过程中业务代码， 对开发者透明，从而提升模型执行的可解释性、可调试性与开发透明度。

## 详细设计

## GE内存分类

|类别|用途|备注|
|-|-|-|
|权重Weights内存|存放模型的权重数据，每个graph单独分配，不复用|涉及|
|Feture Map内存|存放算子的iow数据，其中i不分内存，共用前驱动算子的输出内存。每个graph单独分配，不复用|涉及|
|Fixed Feture Map内存|在 Feture Map可刷新场景下，存放不可刷新算子的iow数据|不涉及|
|File Constant内存|存放外置权重数据|不涉及|
|P2P内存|模型attr属性p2p_memory_size|不涉及|
|Session Scope内存|模型attr属性session_scope_memory_size|不涉及|
|Host 内存|模型attr属性host_memory_size|不涉及|
|Host SVM内存|模型attr属性host_svm_size|不涉及|
## OM模型结构
[OM格式详情参见RFC-001：GE支持模型编译生成原生可执行代码](https://gitcode.com/ClarkXie/ge/blob/om2_rfc_docs/docs/om2/rfc/RFC-001-GE%E6%94%AF%E6%8C%81%E6%A8%A1%E5%9E%8B%E7%BC%96%E8%AF%91%E7%94%9F%E6%88%90%E5%8E%9F%E7%94%9F%E5%8F%AF%E6%89%A7%E8%A1%8C%E4%BB%A3%E7%A0%81.md)

以OM分区格式为例（OM2是对OM各分区的拆分，各分区内容无变化），简介如下：
|分区|说明|备注|
|-|-|-|
|ModelFileHeader|模型头，定义模型的整体信息|涉及|
|ModelPartitionTable|模型详细组成部分|涉及|
|ModelPartition-MODEL_DEF|记录图结构、属性信息，MODEL_DEF = 0|涉及|
|ModelPartition-WEIGHTS_DATA|模型权重数据，WEIGHTS_DATA = 1|涉及|
|ModelPartition-TASK_INFO|模型task定义，TASK_INFO = 2|涉及|
|ModelPartition-TBE_KERNELS|算子信息，TBE_KERNELS = 3|涉及|
|ModelPartition-CUST_AICPU_KERNELS|CUST_AICPU_KERNELS = 4|不涉及|
|ModelPartition-SO_BINS|SO_BINS = 5|涉及|
|ModelPartition-FLOW_MODE|FLOW_MODEL = 6|不涉及|
|ModelPartition-FLOW_SUBMODEL|FLOW_SUBMODEL = 7|不涉及|
|ModelPartition-MODEL_INOUT_INFO|MODEL_INOUT_INFO = 8|涉及|
|ModelPartition- STATIC_TASK_DESC|STATIC_TASK_DESC = 9|不涉及|
|ModelPartition-DYNAMIC_TASK_DESC|DYNAMIC_TASK_DESC = 10|不涉及|
|ModelPartition-TASK_PARAM|TASK_PARAM = 11|不涉及|
|ModelPartition- TILING_DATA|TILING_DATA = 12|不涉及|
|ModelPartition-PRE_MODEL_DESC|PRE_MODEL_DESC = 20|不涉及|
|ModelPartition-PRE_MODEL_SQE|PRE_MODEL_SQE = 21|不涉及|
|ModelPartition-PRE_KERNEL_ARGS|PRE_KERNEL_ARGS = 22|不涉及|
|ModelPartition-PRE_MODEL_DESC_EXTEND|PRE_MODEL_DESC_EXTEND = 23|不涉及|
|ModelPartition-BUNDLE_MODEL_INFO|BUNDLE_MODEL_INFO = 24|不涉及|
|ModelPartition-BUNDLE_MODEL_VAR_INFO|BUNDLE_MODEL_VAR_INFO = 25|不涉及|

## OM模型下沉&地址刷新
模型下沉原理详见[CANN模型下沉技术](https://developer.huawei.com/consumer/cn/forum/topic/0201156439927413178)，其中涉及到地址刷新的部分细节如下图所示（当前GE实现）：
![Screenshot from 2026-02-12 15-00-24.png](https://raw.gitcode.com/user-images/assets/8805888/241dbda6-a1e3-4e8f-8ea1-5736d1841238/Screenshot_from_2026-02-12_15-00-24.png 'Screenshot from 2026-02-12 15-00-24.png')

![Screenshot from 2026-02-12 14-46-58.png](https://raw.gitcode.com/user-images/assets/8805888/0bd3412c-fd55-42fa-8c85-c119d97f442b/Screenshot_from_2026-02-12_14-46-58.png 'Screenshot from 2026-02-12 14-46-58.png')

本次透明执行时地址刷新不部分，当前只作模型IO的刷新，简单实现基本功能，如下图：
![Screenshot from 2026-02-12 15-09-12.png](https://raw.gitcode.com/user-images/assets/8805888/21bb3f0e-0e64-4fc6-8416-799994d9696c/Screenshot_from_2026-02-12_15-09-12.png 'Screenshot from 2026-02-12 15-09-12.png')

涉及到的新、老接口如下表：
|原接口|alc接口|备注|
|-|-|-|
|rtsLaunchKernelWithHostArgs|[aclrtLaunchKernelWithHostArgs](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/appdevgapi/aclcppdevg_03_1961.html)||
|rtsLaunchKernelWithDevArgs|aclrtLaunchKernelV2||
|rtMemcpy|[aclrtMemcpy](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/appdevgapi/aclcppdevg_03_0105.html)||
|rtMemcpyAsync|[aclrtMemcpyAsync](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/appdevgapi/aclcppdevg_03_0106.html)||
|rtModelExecute|[aclmdlExecute](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/appdevgapi/aclcppdevg_03_0298.html)||
|rtModelExecuteSync|[aclmdlExecuteAsync](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/appdevgapi/aclcppdevg_03_0299.html)||

支持的task范围：
|类型|分类|备注(0305前支持情况)|
|-|-|-|
|MODEL_TASK_KERNEL|AiCore|支持|
|MODEL_TASK_EVENT_RECORD||不支持|
|MODEL_TASK_EVENT_WAIT||不支持|
|MODEL_TASK_FUSION_START||不支持|
|MODEL_TASK_FUSION_END||不支持|
|MODEL_TASK_KERNEL_EX||不支持|
|MODEL_TASK_HCCL||不支持|
|MODEL_TASK_STREAM_SWITCH||不支持|
|MODEL_TASK_STREAM_ACTIVE||不支持|
|MODEL_TASK_LABEL_SET||不支持|
|MODEL_TASK_LABEL_SWITCH||不支持|
|MODEL_TASK_LABEL_GOTO||不支持|
|MODEL_TASK_PROFILER_TRACE||不支持|
|MODEL_TASK_MEMCPY_ASYNC||不支持|
|MODEL_TASK_NOTIFY_RECORD||不支持|
|MODEL_TASK_NOTIFY_WAIT||不支持|
|MODEL_TASK_REDUCE_ASYNC||不支持|
|MODEL_TASK_RDMA_SEND||不支持|
|MODEL_TASK_EVENT_RESET||不支持|
|MODEL_TASK_END_GRAPH||不支持|
|MODEL_TASK_STREAM_SWITCH_N||不支持|
|MODEL_TASK_RDMA_DB_SEND||不支持|
|MODEL_TASK_MEMCPY_ADDR_ASYNC||不支持|
|MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX||不支持|
|MODEL_TASK_STREAM_LABEL_GOTO||不支持|
|MODEL_TASK_MODEL_EXIT||不支持|
|MODEL_TASK_ALL_KERNEL|AiCore|支持|
|MODEL_TASK_PROFILER_TRACE_EX||不支持|
|MODEL_TASK_FFTS||不支持|
|MODEL_TASK_FFTS_PLUS||不支持|
|MODEL_TASK_DSA||不支持|
|MODEL_TASK_CMO||不支持|
|MODEL_TASK_BARRIER||不支持|
|MODEL_TASK_NPU_GET_FLOAT_STATUS||不支持|
|MODEL_TASK_NPU_CLEAR_FLOAT_STATUS||不支持|
|MODEL_TASK_DVPP||不支持|
|MODEL_TASK_NPU_GET_DEBUG_FLOAT_STATUS||不支持|
|MODEL_TASK_NPU_CLEAR_DEBUG_FLOAT_STATUS||不支持|
|MODEL_TASK_CMO_ADDR||不支持|
|MODEL_TASK_VECTOR_KERNEL|AiCore|支持|
|MODEL_TASK_VECTOR_ALL_KERNEL|AiCore|不支持|
|MODEL_TASK_UPDATE||不支持|
|MODEL_TASK_NOP||不支持|
|MODEL_TASK_PREPROCESS_KERNEL||支持|
|MODEL_TASK_SUPER_KERNEL||不支持|
|MODEL_TASK_MEM_EVENT_RECORD||不支持|
|MODEL_TASK_MEM_EVENT_WAIT||不支持|
|MODEL_TASK_FUSION_KERNEL||不支持|
|MODEL_TASK_KERNEL_LAUNCH_V2||不支持|
|MODEL_TASK_CCU_KERNEL||不支持|




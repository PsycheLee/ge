# RFC-005: OM2 支持地址刷新

## 摘要
本提案旨在对OM2离线模型地址刷新进行阐述，将模型运行时代码进行可视化组织，从而提升模型执行的可解释性、可调试性与开发透明度。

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
|Fixed Feture Map内存|在 Feture Map可刷新场景下，存放不可刷新算子的iow数据|离线场景不涉及|
|File Constant内存|存放外置权重数据|涉及|
|P2P内存|模型attr属性p2p_memory_size|不涉及?|
|Session Scope内存|模型attr属性session_scope_memory_size|不涉及?|
|Host 内存|模型attr属性host_memory_size|不涉及?|
|Host SVM内存|模型attr属性host_svm_size|不涉及?|
## OM模型结构
[OM格式详情参见RFC-001：GE支持模型编译生成原生可执行代码](https://gitcode.com/ClarkXie/ge/blob/om2_rfc_docs/docs/om2/rfc/RFC-001-GE%E6%94%AF%E6%8C%81%E6%A8%A1%E5%9E%8B%E7%BC%96%E8%AF%91%E7%94%9F%E6%88%90%E5%8E%9F%E7%94%9F%E5%8F%AF%E6%89%A7%E8%A1%8C%E4%BB%A3%E7%A0%81.md)

以OM分区格式为例（OM2是对OM各分区的拆分，各分区内容无变化），简介如下：
|分区|说明|备注|
|-|-|-|
|ModelFileHeader|xxxxxxxxxxxxxx||
|ModelPartitionTable|xxxxxxxxxxxxxx||
|ModelPartition-MODEL_DEF|xxxxxxxxxxxxxx|MODEL_DEF = 0|
|ModelPartition-TASK_INFO|xxxxxxxxxxxxxx|TASK_INFO = 2|
|ModelPartition-WEIGHTS_DATA|xxxxxxxxxxxxxx|WEIGHTS_DATA = 1|
|ModelPartition-TBE_KERNELS|xxxxxxxxxxxxxx|TBE_KERNELS = 3|
|ModelPartition-SO_BINS|xxxxxxxxxxxxxx|SO_BINS = 5|
|ModelPartition-CUST_AICPU_KERNELS|xxxxxxxxxxxxxx|CUST_AICPU_KERNELS = 4|
|ModelPartition-FLOW_MODE|xxxxxxxxxxxxxx|FLOW_MODEL = 6|
|ModelPartition-FLOW_SUBMODEL|xxxxxxxxxxxxxx|FLOW_SUBMODEL = 7|
|ModelPartition-MODEL_INOUT_INFO|xxxxxxxxxxxxxx|MODEL_INOUT_INFO = 8|
|ModelPartition- STATIC_TASK_DESC|xxxxxxxxxxxxxx|STATIC_TASK_DESC = 9|
|ModelPartition-DYNAMIC_TASK_DESC|xxxxxxxxxxxxxx|DYNAMIC_TASK_DESC = 10|
|ModelPartition-TASK_PARAM|xxxxxxxxxxxxxx|TASK_PARAM = 11|
|ModelPartition- TILING_DATA|xxxxxxxxxxxxxx|TILING_DATA = 12|
|ModelPartition-PRE_MODEL_DESC|xxxxxxxxxxxxxx|PRE_MODEL_DESC = 20|
|ModelPartition-PRE_MODEL_SQE|xxxxxxxxxxxxxx|PRE_MODEL_SQE = 21|
|ModelPartition-PRE_KERNEL_ARGS|xxxxxxxxxxxxxx|PRE_KERNEL_ARGS = 22|
|ModelPartition-PRE_MODEL_DESC_EXTEND|xxxxxxxxxxxxxx|PRE_MODEL_DESC_EXTEND = 23|
|ModelPartition-BUNDLE_MODEL_INFO|xxxxxxxxxxxxxx|BUNDLE_MODEL_INFO = 24|
|ModelPartition-BUNDLE_MODEL_VAR_INFO|xxxxxxxxxxxxxx|BUNDLE_MODEL_VAR_INFO = 25|


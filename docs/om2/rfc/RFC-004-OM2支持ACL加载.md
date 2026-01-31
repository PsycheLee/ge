# RFC-004: OM2 支持 ACL 加载

## 概述和目标

### 背景


### 目标
1. 评估ACL接口适配，实现ACL支持OM2模型打包格式
2. 设计OM2格式的executor，实现OM2模型的加载和执行。



## 详细设计

<!-- ### 历史原型库协议设计 -->
<!-- 详细设计参考：[历史原型库协议文档](../design/history_op_registry_protocol.md) -->

<!-- 关键设计要点：
- **定位与职责**：历史原型库是一套长期维护的协议与数据产物，用于跨版本归档算子 IR 原型信息
- **目录结构**：按算子分包组织，包含版本索引、元信息和算子原型数据
- **数据格式**：采用 JSON 格式，包含最小字段集确保向后兼容
- **生成与发布**：由 `gen_esb --extract-history` 生成，随 Ops run 包发布
- **消费方式**：通过文件系统接口读取，服务于ES或者其他场景

### C++ API 兼容性设计
详细设计参考：[C++ API 兼容性设计文档](../design/es_cxx_compatibility_design.md)

关键设计要点：

#### 模块架构与职责划分
- **历史原型库模块**：负责存储和管理历史原型数据（Ops组件）
- **gen_esb 工具模块**：负责数据生成、读取、业务逻辑和代码生成（GE组件）

#### 重载生成与二义性处理
**核心问题**：
1. C++ 默认参数必须在参数列表末尾的限制
2. `EsTensorLike` 支持标量类型隐式转换导致的二义性

#### 数据流与构建流程
- **商发版本构建**：同时生成 C++ 重载接口和历史原型库数据
- **非商发构建**：仅生成 C++ 重载接口
- **工程-算子-GE 三方配合**：通过编译宏传递信息，统一打包发布 -->

## 实现计划

<!-- ### 阶段一：接口对齐与基础模块开发（1周）
- **M0阶段（0.5天）**：数据结构定义与接口对齐
- **第1周**：基础模块开发，包括公共提取器、历史数据读写器

### 阶段二：核心功能开发（1周）
- **第2周**：重载规划器、二义性检测器、C++生成器对接

### 阶段三：集成联调（1周）
- **第3周**：端到端测试、边界场景验证

### 总预计耗时：3~4周

## 影响分析

### 技术影响
- **正向影响**：提供稳定的 C++ API 兼容性保障，提升用户体验
- **风险**：重载二义性处理复杂度较高，需要严格的测试验证

### 架构影响
- **模块依赖**：增加历史原型库模块，但职责边界清晰
- **构建流程**：商发版本构建流程需要调整，增加历史数据生成步骤

### 兼容性影响
- **向后兼容**：通过重载机制支持确保现有 API 调用不受影响

### 维护成本
- **协议维护**：需要长期维护历史原型库协议
- **工具维护**：`gen_esb` 工具需要持续维护重载生成逻辑 -->

## ACL接口分析

|接口名|接口分类|接口概述|OM2是否需要适配|
|-|-|-|-|
|aclmdlLoadFromFile|Load/Unload|加载离线模型|是|
|aclmdlLoadFromFileWithMem|Load/Unload|加载离线模型，用力自行管理模型运行的内存|是|
|aclmdlSetConfigOpt|Load/Unload|设置模型加载的配置项|否|
|aclmdlLoadWithConfig|Load/Unload|指定配置信息并加载模型|是|
|aclmdlUnLoad|Load/Unload|卸载模型|是|
|aclmdlExecute|Execute|执行模型推理|是|
|aclmdlExecuteAsync|Execute|异步执行模型推理|是|
|aclmdlSetExecConfigOpt|Execute|设置模型执行的配置项|否|
|aclmdlExecuteV2|Execute|根据aclmdlSetExecConfigOpt的配置执行模型推理|是|
|aclmdlExecuteAsyncV2|Execute|根据aclmdlSetExecConfigOpt的配置异步执行模型推理|是|
|aclmdlQuerySize|Execute|根据模型文件获取执行时所需的权值内存大小、工作内存大小|是|
|aclmdlDestroyExecConfigHandle|aclmdlExecConfigHandle|销毁aclmdlExecConfigHandle|否|
|aclmdlGetDesc|aclmdlDesc|根据模型ID获取模型描述信息|是|
|aclmdlQuerySizeFromMem|Execute|根据内存中的模型数据获取执行时所需的权值内存大小、工作内存大小|是|
|aclmdlGetDescFromMem|aclmdlDesc|从内存中获取模型描述信息|是|
|aclmdlCreateDesc|aclmdlDesc|创建aclmdlDesc模型描述信息|否|
|aclmdlDestroyDesc|aclmdlDesc|销毁aclmdlDesc|否|
|aclmdlGetNumInputs|aclmdlDesc|根据模型描述信息获取模型的输入个数|否|
|aclmdlGetNumOutputs|aclmdlDesc|根据模型描述信息获取模型的输出个数|否|
|aclmdlGetInputSizeByIndex|aclmdlDesc|根据模型描述信息获取指定输入的大小|否|
|aclmdlGetOutputSizeByIndex|aclmdlDesc|根据模型描述信息获取指定输出的大小|否|
|aclmdlGetInputNameByIndex|aclmdlDesc|根据模型描述信息获取指定输入的输入名称|否|
|aclmdlGetOutputNameByIndex|aclmdlDesc|根据模型描述信息获取指定输出的输出算子名称、算子输出边的下标、top名称或输出名称|否|
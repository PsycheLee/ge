# acl_mdl 模块支持 OM2 格式需求设计

## 简介

### 目的

本设计文档描述 GE (Graph Engine) acl_mdl 子模块支持 OM2 模型格式的需求分析和设计方案，涵盖以下三个核心需求：

1. **acl_mdl.h 和 acl_base_mdl.h 接口 OM2 适配分析**：分析接口是否需要适配 OM2，以及典型场景的适配方案
2. **OM 和 OM2 解耦需求分析**：拆分 libacl_mdl_impl.so，隔离 OM 和 OM2 实现
3. **modena 形态编译打包适配**：为内存受限场景提供桩 so 替代方案

### 范围

本文档涵盖：
- acl_mdl.h 接口的 OM2 适配分析（典型场景）
- acl_base_mdl.h 接口的 OM2 适配分析（TensorDesc 数据结构操作）
- libacl_mdl_impl.so 和 libacl_mdl_impl_v2.so 的拆分设计
- modena 形态的桩 so 生成和打包方案

本文档不包括：
- OM2 格式本身的定义和规范（由编译器侧文档覆盖）
- Om2ModelExecutor 的内部实现细节

---

## 一、acl_mdl.h 和 acl_base_mdl.h 接口 OM2 适配分析

### 1.0 适配整体架构概览

OM2 适配的核心思路：**接口层路由 + 实现层拆分 + 形态差异化安装**。

```mermaid
graph TB
    subgraph L0["用户调用"]
        A1["aclmdlLoadFromFile(path)"]
        A2["aclmdlExecute(modelId)"]
        A3["aclmdlGetDesc(modelId)"]
    end
    
    subgraph L1["接口路由层<br/>libacl_mdl.so"]
        R1["路由判断"]
        R2["IsOm2ModelByPath(path)"]
        R3["IsOm2ModelById(modelId)"]
    end
    
    subgraph L2a["OM 路径<br/>libacl_mdl_impl.so"]
        OM1["aclmdlLoadFromFileImpl"]
        OM2["aclmdlExecuteImpl"]
        OM3["aclmdlGetDescImpl"]
    end
    
    subgraph L2b["OM2 路径<br/>libacl_mdl_impl_v2.so"]
        V2_1["aclmdlLoadFromFileImplV2"]
        V2_2["aclmdlExecuteImplV2"]
        V2_3["aclmdlGetDescImplV2"]
    end
    
    subgraph L3a["OM 底层依赖<br/>（GE 图相关）"]
        G1["AclResourceManager"]
        G2["TensorDesc"]
        G3["graph, gert"]
    end
    
    subgraph L3b["OM2 底层依赖<br/>（轻量级）"]
        V2G1["AclResourceManagerV2"]
        V2G2["Om2TensorDesc"]
        V2G3["om2_executor"]
    end
    
    A1 --> R1
    A2 --> R1
    A3 --> R1
    
    R1 --> R2
    R1 --> R3
    
    R2 -->|OM 模型| OM1
    R2 -->|OM2 模型| V2_1
    
    R3 -->|OM modelId| OM2
    R3 -->|OM2 modelId| V2_2
    R3 -->|OM modelId| OM3
    R3 -->|OM2 modelId| V2_3
    
    OM1 --> G1
    OM2 --> G1
    OM3 --> G2
    G1 --> G3
    G2 --> G3
    
    V2_1 --> V2G1
    V2_2 --> V2G1
    V2_3 --> V2G2
    V2G1 --> V2G3
    V2G2 -.->|独立实现| V2G3
    
    style L2a fill:#ffcccc,stroke:#ff0000
    style L2b fill:#ccffcc,stroke:#00aa00,stroke-width:2px
    style L3a fill:#ffeeee
    style L3b fill:#eeffcc
    style R1 fill:#fff9c4,stroke:#f9a825
```

**核心适配点**：

| 适配维度 | 具体内容 | 涉及章节 |
|---------|---------|---------|
| **接口路由** | 根据入参类型（path/data/modelId）判断 OM 或 OM2 | 1.4.4 |
| **资源管理解耦** | AclResourceManager → AclResourceManagerV2 | 1.4.2 |
| **TensorDesc 解耦** | TensorDesc → Om2TensorDesc | 1.4.3 |
| **接口分类适配** | Bundle/AIPP/Queue/查询/DFX/动态档位等 7 类接口 | 1.4.1 |
| **形态差异化** | normal: 真实 so + GE 依赖；modena: stub so（无 GE 依赖） | 三 |

### 1.1 接口分类原则

acl_mdl.h 和 acl_base_mdl.h 中定义的接口按照 OM2 适配需求分为四类：

| 分类 | 说明 | 典型接口 |
|-----|-----|---------|
| **已支持** | model.cpp 中已实现并适配 OM2 格式 | aclmdlExecute, aclmdlExecuteAsync |
| **待适配** | model.cpp 中已实现但尚未适配 OM2，需新增支持 | aclmdlLoadFromFile, aclmdlQuerySize |
| **不涉及-数据结构** | 基于 modelDesc/Dataset/Config 操作，无需适配执行器 | aclmdlGetNumInputs, aclmdlGetInputDims |
| **不涉及-nano 形态** | 仅 nano 形态支持的接口 | aclmdlExecuteAsyncV2, aclmdlQueryExeOMDesc |

**关键原则**：接口 OM2 适配仅限于 model.cpp 和 acl_aipp.cpp 中已实现的接口。头文件中定义但在实现文件中未实现的接口，不在本次适配范围内。

**判定方法**：在 model.cpp/acl_aipp.cpp 中查找对应 Impl 函数（如 xxxImpl），若不存在则判定为未实现接口，不需要适配。

### 1.2 Shape 类型概念澄清

分析接口适配前，需明确 OM2 的 Shape 支持情况：

| Shape 类型 | 说明 | OM2 支持情况 |
|-----------|-----|-------------|
| **静态 Shape** | 编译时固定，执行时不变 | ⏳ 部分支持（加载、执行、描述获取已支持；QuerySize、GetDescFromFile 等待适配） |
| **动态档位** | 编译时形成多个固定档位，本质是静态模型 | ⏳ 待适配（aclmdlSetDynamicBatchSize 等接口需适配） |
| **运行时动态 Shape (RT2)** | 执行时 Shape 可变，需要动态调度 | ❌ 不支持 |

### 1.3 已支持接口分析

当前已支持 OM2 的核心接口（16 个）：

| 序号 | 接口名称 | 功能说明 | 适配状态 |
|-----|---------|---------|---------|
| 1 | aclmdlLoadFromFile | 从文件加载模型 | ✅ 已适配OM2 |
| 2 | aclmdlUnload | 卸载模型 | ✅ 已适配OM2 |
| 3 | aclmdlExecute | 同步执行模型 | ✅ 已适配OM2 |
| 4 | aclmdlExecuteAsync | 异步执行模型 | ✅ 已适配OM2 |
| 5 | aclmdlGetDesc | 获取模型描述 | ✅ 已适配OM2 |
| 6 | aclmdlLoadFromFileWithMem | 从文件加载（用户管理内存） | ✅ 已适配OM2 |
| 7 | aclmdlLoadFromMem | 从内存加载模型 | ✅ 已适配OM2 |
| 8 | aclmdlLoadFromMemWithMem | 从内存加载（用户管理内存） | ✅ 已适配OM2 |
| 9 | aclmdlQuerySize | 查询模型内存需求 | ✅ 已适配OM2 |
| 10 | aclmdlQuerySizeFromMem | 从内存查询模型大小 | ✅ 已适配OM2 |
| 11 | aclmdlExecuteV2 | 同步执行（含超时配置） | ✅ 已适配OM2（新增） |
| 12 | aclmdlGetCurOutputDims | 获取当前输出维度 | ✅ 已适配OM2（新增） |
| 13 | aclmdlGetOpAttr | 获取算子属性 | ✅ 已适配OM2（新增） |
| 14 | aclmdlGetDescFromFile | 加载前从文件获取描述 | ✅ 已适配OM2（新增） |
| 15 | aclmdlGetDescFromMem | 加载前从内存获取描述 | ✅ 已适配OM2（新增） |
| 16 | aclmdlCreateAndGetOpDesc | 创建并获取算子描述 | ✅ 已适配OM2（新增） |

### 1.4 接口适配要点

#### 1.4.1 接口分类适配

待适配接口按功能类别分为以下几类：

| 类别 | 接口数量 | 涉及接口 | 适配要点 |
|-----|---------|---------|---------|
| **Bundle 接口** | 14 | aclmdlBundleLoadFromFile, aclmdlBundleInitFromFile, aclmdlBundleGetModelNum 等 | OM2 Bundle 格式需定义，子模型 OM2 检测和加载方式需适配 |
| **AIPP 接口** | 4 | aclmdlGetAippType, aclmdlGetFirstAippInfo, aclmdlSetInputAIPP 等 | Om2ModelExecutor 需支持 AIPP 操作，AIPP 参数传递方式需适配 |
| **Queue 接口** | 3 | aclmdlLoadFromFileWithQ, aclmdlLoadFromMemWithQ, aclmdlLoadWithConfig | Om2ModelExecutor 需新增 Queue 加载方法 |
| **查询类接口** | 4 | aclmdlQuerySize, aclmdlQuerySizeFromMem, aclmdlGetDescFromFile, aclmdlGetDescFromMem | 需适配执行器接口封装 |
| **DFX 接口** | 1 | aclmdlCreateAndGetOpDesc | OM2 需维护 deviceId+streamId+taskId 映射关系 |
| **资源恢复接口** | 1 | aclRecoverAllHcclTasks | OM 和 OM2 接口都需要调用 |
| **动态档位接口** | 3 | aclmdlSetDynamicBatchSize, aclmdlSetDynamicHWSize, aclmdlSetInputDynamicDims | OM2 若支持动态档位需适配执行器接口封装 |

#### 1.4.2 AclResourceManager 依赖解耦

**问题分析**：

当前 aclResourceManager 类依赖 GE 图相关 so（graph, gert 等），OM2 实现层（libacl_mdl_impl_v2.so）不应依赖这些 so。

**涉及接口**：
- aclmdlLoadFromFile、aclmdlUnload、aclmdlGetDesc、aclmdlBundleGetModelNum、aclmdlBundleGetModelId 等

**解决方案**：

新增 `AclResourceManagerV2` 类，专门用于 OM2 路径：

```
┌─────────────────────────────────────────────────────────────┐
│                    libacl_mdl_impl.so                        │
│                     (OM 专属实现)                             │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  AclResourceManager                                      ││
│  │  - ModelId 管理                                          ││
│  │  - BundleId 管理                                         ││
│  │  - 依赖 graph, gert 等 GE so                              ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                  libacl_mdl_impl_v2.so                       │
│                   (OM2 + 公共实现)                            │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  AclResourceManagerV2                                    ││
│  │  - ModelId 管理（仅 OM2）                                 ││
│  │  - BundleId 管理（仅 OM2）                                ││
│  │  - 不依赖 graph, gert                                     ││
│  │  - 仅依赖 om2_executor                                    ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

**类设计要点**：

| 项目 | AclResourceManager | AclResourceManagerV2 |
|-----|--------------------|-----------------------|
| 适用路径 | OM 模型 | OM2 模型 |
| ModelId 存储 | OM modelId → DavinciModel | OM2 modelId → Om2ModelExecutor |
| BundleId 存储 | OM Bundle 信息 | OM2 Bundle 信息 |
| 底层依赖 | graph, gert, ge_executor_shared | om2_executor |
| 使用位置 | aclmdl*Impl 函数中 | aclmdl*ImplV2 函数中 |

#### 1.4.3 GeTensorDesc 依赖解耦

**问题分析**：

`aclmdlGetDesc` 返回的 `aclTensorDesc` 内部使用了 `ge::TensorDesc`，该类依赖 GE 图相关 so（graph, gert）。OM2 路径不应依赖这些 so。

**涉及接口**：
- **aclmdlGetDesc**：返回 aclTensorDesc，内部使用 TensorDesc，**需解耦**
- **aclmdlGetInputDims、aclmdlGetOutputDims 等**：基于 aclmdlDesc 数据结构操作，**不涉及 TensorDesc 解耦**

**解决方案**：

仅对 `aclmdlGetDesc` 接口进行 TensorDesc 解耦：

```
┌─────────────────────────────────────────────────────────────┐
│                    libacl_mdl_impl.so                        │
│                     (OM 专属实现)                             │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  aclmdlGetDescImpl                                       ││
│  │  - 返回 aclTensorDesc                                    ││
│  │  - aclTensorDesc 内部使用 ge::TensorDesc               ││
│  │  - 依赖 graph, gert 等 GE so                              ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                  libacl_mdl_impl_v2.so                       │
│                   (OM2 + 公共实现)                            │
│  ┌─────────────────────────────────────────────────────────┐│
│  │  aclmdlGetDescImplV2                                     ││
│  │  - 返回 aclTensorDesc                                    ││
│  │  - aclTensorDesc 内部使用 Om2TensorDesc（独立实现）        ││
│  │  - 不依赖 graph, gert                                     ││
│  └─────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────┘
```

**适配要点**：

| 接口 | 是否需解耦 | 原因 |
|-----|----------|-----|
| aclmdlGetDesc | ✅ 需解耦 | 返回的 aclTensorDesc 内部使用 TensorDesc |
| aclmdlGetInputDims | ➖ 不涉及 | 基于 aclmdlDesc 数据结构操作，不涉及 TensorDesc |
| aclmdlGetOutputDims | ➖ 不涉及 | 基于 aclmdlDesc 数据结构操作，不涉及 TensorDesc |
| aclmdlGetInputFormat | ➖ 不涉及 | 基于 aclmdlDesc 数据结构操作，不涉及 TensorDesc |

**备注**：基于 aclmdlDesc 操作的接口（aclmdlGetNumInputs、aclmdlGetInputDims 等）无需解耦 GE 依赖，仅 aclmdlGetDesc 需要适配。

#### 1.4.4 接口路由判断设计

不同接口根据入参类型使用不同的路由判断方式：

| 入参类型 | 路由判断接口 | 适用接口示例 | 判断逻辑 |
|---------|-------------|-------------|---------|
| **modelPath** | `IsOm2ModelByPath(path)` | aclmdlLoadFromFile, aclmdlQuerySize, aclmdlGetDescFromFile | 检查模型文件头部标识 |
| **modelData** | `IsOm2ModelByData(data, size)` | aclmdlLoadFromMem, aclmdlQuerySizeFromMem, aclmdlGetDescFromMem | 检查模型数据头部标识 |
| **modelId** | `IsOm2ModelById(modelId)` | aclmdlExecute, aclmdlUnload, aclmdlGetDesc | 根据 AclResourceManager/AclResourceManagerV2 中的存储判断 |
| **bundleId** | `IsOm2BundleById(bundleId)` | aclmdlBundleLoadModel, aclmdlBundleUnload | 根据 BundleManager 中的存储判断 |
| **handle** | `IsOm2ModelByConfig(handle)` | aclmdlLoadWithConfig | 从 config handle 中获取 modelPath/modelData 后判断 |
| **其他** | 直接调用 OM 或 OM2 接口 | aclRecoverAllHcclTasks | 无需路由判断，两种接口都需调用 |

**路由判断函数设计**：

```cpp
// libacl_mdl_impl_v2.so 提供的路由判断接口
ACL_MDL_V2_API bool IsOm2ModelByPath(const char *modelPath);
ACL_MDL_V2_API bool IsOm2ModelByData(const void *modelData, size_t modelSize);
ACL_MDL_V2_API bool IsOm2ModelById(uint32_t modelId);
ACL_MDL_V2_API bool IsOm2BundleById(uint32_t bundleId);

// libacl_mdl.so 路由层调用示例
aclError aclmdlLoadFromFile(const char *modelPath, uint32_t *modelId) {
    if (IsOm2ModelByPath(modelPath)) {
        return aclmdlLoadFromFileImplV2(modelPath, modelId);  // OM2
    } else {
        return aclmdlLoadFromFileImpl(modelPath, modelId);     // OM
    }
}

aclError aclmdlExecute(uint32_t modelId, aclmdlDataset *input, aclmdlDataset *output) {
    if (IsOm2ModelById(modelId)) {
        return aclmdlExecuteImplV2(modelId, input, output);    // OM2
    } else {
        return aclmdlExecuteImpl(modelId, input, output);      // OM
    }
}
```

### 1.5 接口评估结论

所有接口已完成 OM2 适配评估，评估结论如下：

#### 1.5.1 Queue 加载接口评估结论

**涉及接口**：aclmdlLoadFromFileWithQ, aclmdlLoadFromMemWithQ, aclmdlLoadWithConfig

**评估结论**：⏳ 待适配

**适配要点**：
- Om2ModelExecutor 需新增 Queue 加载方法
- Om2ModelLoadArg 需扩展 queue_ids 字段
- aclmdlLoadWithConfig 的 Queue 分支需改为调用新增方法
- 路由判断：aclmdlLoadFromFileWithQ 使用 `IsOm2ModelByPath(path)`，aclmdlLoadFromMemWithQ 使用 `IsOm2ModelByData(data, size)`，aclmdlLoadWithConfig 使用 `IsOm2ModelByConfig(handle)`

**依赖**：Om2ModelExecutor 需提供 Queue 支持

#### 1.5.2 AIPP 接口评估结论

**涉及接口**：aclmdlGetAippType, aclmdlGetFirstAippInfo, aclmdlSetInputAIPP, aclmdlSetAIPPByInputIndex 等

**评估结论**：⏳ 待适配

**适配要点**：
- Om2ModelExecutor 需支持 AIPP 操作
- OM2 中 AIPP 数据存储方式需确认
- AIPP 参数传递方式需与 OM 兼容

**备注**：AIPP 参数结构操作接口（aclmdlCreateAIPP, aclmdlSetAIPPInputFormat 等）为纯数据结构操作，不涉及适配。

#### 1.5.3 Bundle 接口评估结论

**涉及接口**：aclmdlBundleLoadFromFile, aclmdlBundleInitFromFile, aclmdlBundleGetModelNum 等 14 个接口

**评估结论**：⏳ 待适配

**适配要点**：
- OM2 Bundle 格式需定义
- OM2 Bundle 与 OM Bundle 结构需确认差异
- 子模型的 OM2 检测和加载方式需适配
- aclmdlBundleGetModelNum, aclmdlBundleGetModelId 涉及 AclResourceManager，需使用 AclResourceManagerV2

**备注**：
- Bundle 工具接口（aclmdlBundleCreateQueryInfo, aclmdlBundleGetQueryModelNum 等 5 个）为纯数据结构操作，不涉及适配
- 路由判断使用 `IsOm2BundleById(bundleId)` 或 `IsOm2ModelByPath/Data`

#### 1.5.4 动态档位接口评估结论

**涉及接口**：aclmdlSetDynamicBatchSize, aclmdlSetDynamicHWSize, aclmdlSetInputDynamicDims

**评估结论**：⏳ 待适配

**适配要点**：
- OM2 若支持动态档位需适配执行器接口封装
- 路由判断使用 `IsOm2ModelById(modelId)`

#### 1.5.5 查询类接口评估结论

**涉及接口**：aclmdlQuerySize, aclmdlQuerySizeFromMem, aclmdlGetDescFromFile, aclmdlGetDescFromMem

**评估结论**：⏳ 待适配

**适配要点**：
- aclmdlQuerySize/aclmdlQuerySizeFromMem：需适配执行器接口封装
- aclmdlGetDescFromFile/aclmdlGetDescFromMem：需临时创建 Om2ModelExecutor 获取描述信息
- 路由判断：aclmdlQuerySize 使用 `IsOm2ModelByPath(path)`，aclmdlQuerySizeFromMem 使用 `IsOm2ModelByData(data, size)`，aclmdlGetDescFromFile 使用 `IsOm2ModelByPath(path)`，aclmdlGetDescFromMem 使用 `IsOm2ModelByData(data, size)`

#### 1.5.6 DFX 接口评估结论

**涉及接口**：aclmdlCreateAndGetOpDesc

**评估结论**：⏳ 待适配

**适配要点**：
- dfx 调试接口，OM2 需维护 deviceId+streamId+taskId 映射关系
- 或不考虑性能，OM 和 OM2 都查询一遍
- 路由判断待设计

#### 1.5.7 资源恢复接口评估结论

**涉及接口**：aclRecoverAllHcclTasks

**评估结论**：⏳ 待适配

**适配要点**：
- OM 和 OM2 接口都需要调用
- 无需路由判断，两种接口都需调用

#### 1.5.8 nano 形态专属接口

**涉及接口**：aclmdlExecuteAsyncV2, aclmdlQueryExeOMDesc

**评估结论**：➖ 不涉及（仅 nano 形态支持）

#### 1.5.9 TensorDesc 格式转换接口评估结论

**涉及接口**：aclTransTensorDescFormat（acl_base_mdl.h 中唯一需适配接口）

**评估结论**：⏳ 待适配

**适配要点**：om2不适配，直接返回不支持，接口层路由默认走om的流程。

### 1.6 不涉及适配接口

#### 1.6.1 基于 modelDesc 操作的接口

基于 modelDesc 数据结构操作的接口，无需适配底层执行器：

| 接口 | 原因 |
|-----|-----|
| aclmdlGetNumInputs/Outputs | 基于 modelDesc.size() |
| aclmdlGetInputDims/OutputDims | 基于 modelDesc.dims |
| aclmdlGetDynamicBatch | 基于 modelDesc.dynamicBatch |
| aclmdlGetTensorRealName | 基于 modelDesc 名称映射 |

#### 1.6.2 nano 形态专属接口

部分接口仅 nano 形态支持，不涉及 OM2 适配：

| 接口 | 说明 |
|-----|-----|
| aclmdlExecuteAsyncV2 | 仅 nano 形态支持异步执行含超时配置 |
| aclmdlQueryExeOMDesc | 仅 nano 形态支持查询模型分区详情 |

---

## 二、OM 和 OM2 解耦需求分析

### 2.1 当前架构问题

当前 libacl_mdl_impl.so 包含 OM 和 OM2 混合逻辑：

```
┌─────────────────────────────────────────┐
│           libacl_mdl_impl.so            │
│            (实现层混合)                  │
│  ┌─────────────┐  ┌─────────────┐       │
│  │ OM 加载执行  │  │OM2 加载执行 │       │
│  │ OM AIPP     │  │OM2 AIPP    │       │
│  │ OM Bundle   │  │OM2 Bundle  │       │
│  └─────────────┘  └─────────────┘       │
└─────────────────────────────────────────┘
         ↓                    ↓
    GE 图相关库           om2_executor
    (graph, gert...)      (OM2 专属)
```

**问题**：
1. OM 和 OM2 代码耦合，稳定性互相影响
2. OM 直接依赖 om2_executor，依赖链混乱

### 2.2 目标架构

拆分为三个 so：libacl_mdl.so（路由层）、libacl_mdl_impl.so（OM实现层）、libacl_mdl_impl_v2.so（OM2实现层 + 公共）

#### 2.2.1 拆分前 so 依赖关系图

```mermaid
graph TB
    subgraph L1["用户层"]
        A["用户应用"]
    end
    
    subgraph L2["ACL 接口层"]
        B["libacl_mdl.so<br/>接口层"]
    end
    
    subgraph L3["实现层 - 混合"]
        C["libacl_mdl_impl.so<br/>OM + OM2 混合"]
    end
    
    subgraph L4["GE 底层库"]
        D1["ge_executor_shared"]
        D2["graph"]
        D3["gert"]
        D4["om2_executor"]
    end
    
    subgraph L5["运行时"]
        E["runtime.so"]
    end
    
    A --> B
    B --> C
    C --> D1
    C --> D2
    C --> D3
    C --> D4
    D1 --> E
    D2 --> E
    D3 --> E
    D4 --> E
    
    style C fill:#ffcccc,stroke:#ff0000,stroke-width:2px
    style D4 fill:#ccffcc,stroke:#00aa00
```

#### 2.2.2 拆分后 so 依赖关系图

```mermaid
graph TB
    subgraph L1["用户层"]
        A["用户应用"]
    end
    
    subgraph L2["ACL 接口路由层"]
        B["libacl_mdl.so<br/>路由判断<br/>IsOm2Model()"]
    end
    
    subgraph L3a["OM 实现层"]
        C["libacl_mdl_impl.so<br/>OM 专属实现"]
    end
    
    subgraph L3b["OM2 实现层 + 公共层"]
        D["libacl_mdl_impl_v2.so<br/>OM2 + 公共逻辑"]
    end
    
    subgraph L4a["OM 底层依赖 - GE 图库"]
        E1["ge_executor_shared"]
        E2["graph"]
        E3["gert"]
    end
    
    subgraph L4b["OM2 底层依赖 - 轻量库"]
        F1["om2_executor"]
    end
    
    subgraph L5["运行时"]
        G["runtime.so"]
    end
    
    A --> B
    B -->|OM 路径| C
    B -->|OM2 路径| D
    C -->|公共逻辑依赖| D
    C --> E1
    C --> E2
    C --> E3
    D --> F1
    E1 --> G
    E2 --> G
    E3 --> G
    F1 --> G
    
    style D fill:#ccffcc,stroke:#00aa00,stroke-width:2px
    style F1 fill:#ccccff,stroke:#0000aa
```

### 2.3 拆分原则

| 原则 | 说明 |
|-----|-----|
| OM 逻辑隔离 | OM 相关逻辑保留在 libacl_mdl_impl.so |
| OM2 逻辑独立 | OM2 相关逻辑放到 libacl_mdl_impl_v2.so |
| 公共逻辑下沉 | 公共数据结构、判断接口放到 libacl_mdl_impl_v2.so |
| 依赖分离 | impl.so 不依赖 om2_executor，impl_v2.so 不依赖 graph/gert |

### 2.4 逻辑拆分定义

#### 2.4.1 公共逻辑（libacl_mdl_impl_v2.so）

| 类别 | 内容 |
|-----|-----|
| 判断接口 | IsOm2ModelImplV2, DetectModelTypeImplV2 |
| 数据结构 | aclmdlDesc, aclmdlDataset, aclmdlConfigHandle |
| 工具函数 | StringUtils, AclErrorLogManager |

#### 2.4.2 OM2 专属逻辑（libacl_mdl_impl_v2.so）

| 类别 | 内容 |
|-----|-----|
| 加载逻辑 | Om2ModelLoadFromFileWithMem, CheckOm2UserLoadConfigOptValid |
| 执行逻辑 | Om2ModelExecute |
| 描述逻辑 | Om2GetModelDesc |

#### 2.4.3 OM 专属逻辑（libacl_mdl_impl.so）

| 类别 | 内容 |
|-----|-----|
| 加载逻辑 | ModelLoadFromFileWithMem, RuntimeV2ModelLoadFromFileWithMem |
| 执行逻辑 | ModelExecute, RuntimeV2ModelExecute |
| AIPP 逻辑 | OM AIPP 相关函数 |

### 2.5 导出符号设计

**命名风格对比**：

| so | 命名风格 | 示例 |
|----|---------|-----|
| libacl_mdl_impl.so | `aclmdl*Impl` | aclmdlLoadFromFileImpl |
| libacl_mdl_impl_v2.so | `aclmdl*ImplV2` | aclmdlLoadFromFileImplV2 |

**libacl_mdl_impl_v2.so 导出符号**：

```cpp
// 判断接口
ACL_MDL_V2_API aclError IsOm2ModelImplV2(const char *path, bool *isOm2);
ACL_MDL_V2_API bool IsOm2ExecutorImplV2(uint32_t modelId);

// OM2 接口
ACL_MDL_V2_API aclError aclmdlLoadFromFileImplV2(const char *path, uint32_t *modelId);
ACL_MDL_V2_API aclError aclmdlExecuteImplV2(uint32_t modelId, ...);
```

**libacl_mdl_impl.so 导出符号**（保持原有）：

```cpp
ACL_FUNC_VISIBILITY aclError aclmdlLoadFromFileImpl(const char *path, uint32_t *modelId);
ACL_FUNC_VISIBILITY aclError aclmdlExecuteImpl(uint32_t modelId, ...);
```

### 2.6 接口路由设计

libacl_mdl.so 根据模型类型调用对应 impl so：

```cpp
aclError aclmdlLoadFromFile(const char *modelPath, uint32_t *modelId) {
    bool isOm2Model = false;
    aclError ret = IsOm2ModelImplV2(modelPath, &isOm2Model);
    if (ret != ACL_SUCCESS) return ret;
    
    if (isOm2Model) {
        return aclmdlLoadFromFileImplV2(modelPath, modelId);  // OM2
    } else {
        return aclmdlLoadFromFileImpl(modelPath, modelId);     // OM
    }
}
```

### 2.7 依赖关系变化

| so | 修改前 | 修改后 |
|----|--------|--------|
| libacl_mdl.so | → impl.so | → impl.so, impl_v2.so |
| libacl_mdl_impl.so | → graph, gert, om2_executor | → impl_v2.so, graph, gert (移除 om2_executor) |
| libacl_mdl_impl_v2.so | (新增) | → om2_executor (不依赖 graph/gert) |

### 2.8 文件拆分方案

```
api/acl/acl_model/
├── model/
│   ├── model.cpp         → OM 逻辑（libacl_mdl_impl.so）
│   ├── model_v2.cpp      → OM2 逻辑（新增，libacl_mdl_impl_v2.so）
│   ├── model_common.cpp  → 公共逻辑（新增，libacl_mdl_impl_v2.so）
│   ├── acl_aipp.cpp      → OM AIPP（libacl_mdl_impl.so）
│   ├── acl_aipp_v2.cpp   → OM2 AIPP（新增，libacl_mdl_impl_v2.so）
├── types/
│   ├── model_desc_internal.h   → 公共数据结构（libacl_mdl_impl_v2.so）
├── CMakeLists.txt        → 新增 libacl_mdl_impl_v2.so 编译目标
```

### 2.9 解耦收益

| 收益 | 说明 |
|-----|-----|
| 隔离性 | OM 和 OM2 代码隔离，互不影响 |
| 依赖清晰 | OM 不依赖 om2_executor，OM2 不依赖 graph/gert |
| 内存优化 | modena 形态可用桩 so 替代 OM 实现 |
| 编译效率 | OM2 修改无需重编译 OM 相关代码 |

---

## 三、modena 形态编译打包适配

### 3.1 背景与需求

modena 形态特点：
- 默认使用 OM2 格式模型
- 内存资源较少
- 不需要 OM 格式模型支持

**需求**：用桩 so 替代真实 libacl_mdl_impl.so，节省内存占用。

### 3.2 桩 so 定义

桩 so 提供与真实 libacl_mdl_impl.so 相同的导出符号，但实现为空函数（返回 ACL_ERROR_API_NOT_SUPPORT）。

```mermaid
graph TB
    subgraph L1["modena 形态"]
        A["用户应用<br/>仅使用 OM2"]
    end
    
    subgraph L2["接口层"]
        B["libacl_mdl.so<br/>路由层"]
    end
    
    subgraph L3a["OM 桩实现"]
        C["libacl_mdl_impl.so<br/>桩 so"]
        C1["空实现函数"]
        C2["返回错误码"]
        C3["体积小"]
    end
    
    subgraph L3b["OM2 实现"]
        D["libacl_mdl_impl_v2.so<br/>真实实现"]
    end
    
    subgraph L4b["OM2 底层"]
        F["om2_executor"]
    end
    
    A --> B
    B -->|IsOm2=true| D
    B -->|IsOm2=false| C
    D --> F
    
    style C fill:#ffffcc,stroke:#aaaa00
    style D fill:#ccffcc,stroke:#00aa00
```

### 3.3 桩 so 设计要求

| 要求 | 说明 |
|-----|-----|
| 符号兼容 | 导出符号与真实 so 完全一致 |
| 返回值规范 | 返回 ACL_ERROR_API_NOT_SUPPORT |
| 体积最小化 | 不包含实际逻辑和依赖 |
| 无副作用 | 空实现不执行任何操作 |

### 3.4 桩文件生成方案

#### 3.4.1 Python 脚本生成桩 cpp

```python
# scripts/generate_impl_stub.py
#!/usr/bin/env python3
"""
生成 libacl_mdl_impl.so 的桩文件
根据 acl_mdl.h 和 acl_base_mdl.h 头文件生成 xxxImpl 函数的空实现
"""

import re
import sys

def parse_acl_mdl_impl_functions(header_path):
    """解析 acl_mdl.h，提取 aclmdl*Impl 函数声明"""
    impl_functions = []
    with open(header_path, 'r') as f:
        content = f.read()
    pattern = r'ACL_FUNC_VISIBILITY\s+(\w+)\s+(aclmdl\w+Impl)\s*\(([^)]*)\)'
    for match in re.findall(pattern, content):
        impl_functions.append({
            'return_type': match[0],
            'func_name': match[1],
            'params': match[2]
        })
    return impl_functions

def parse_acl_base_mdl_functions(header_path):
    """解析 acl_base_mdl.h，提取 acl* 函数声明（TensorDesc 操作接口）"""
    functions = []
    with open(header_path, 'r') as f:
        content = f.read()
    # acl_base_mdl.h 中的接口没有 Impl 后缀，直接匹配函数声明
    pattern = r'ACL_FUNC_VISIBILITY\s+(\w+)\s+(acl(?:Create|Destroy|Set|Get|Trans)\w+Desc\w*)\s*\(([^)]*)\)'
    for match in re.findall(pattern, content):
        functions.append({
            'return_type': match[0],
            'func_name': match[1],
            'params': match[2]
        })
    return functions

def generate_stub_cpp(impl_functions, tensor_functions, output_path):
    """生成桩 cpp 文件"""
    lines = [
        '// Auto-generated stub file for libacl_mdl_impl.so',
        '// Do not modify manually. Generated by generate_impl_stub.py',
        '',
        '#include "acl_base.h"',
        ''
    ]
    # acl_mdl.h 的 Impl 函数
    lines.append('// acl_mdl.h Impl functions')
    for func in impl_functions:
        lines.append(f'{func["return_type"]} {func["func_name"]}({func["params"]}) {{')
        lines.append('    return ACL_ERROR_API_NOT_SUPPORT;')
        lines.append('}')
        lines.append('')
    # acl_base_mdl.h 的 TensorDesc 函数
    lines.append('// acl_base_mdl.h TensorDesc functions')
    for func in tensor_functions:
        lines.append(f'{func["return_type"]} {func["func_name"]}({func["params"]}) {{')
        lines.append('    return ACL_ERROR_API_NOT_SUPPORT;')
        lines.append('}')
        lines.append('')
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

if __name__ == '__main__':
    acl_mdl_header = sys.argv[1]      # acl_mdl.h
    acl_base_mdl_header = sys.argv[2] # acl_base_mdl.h
    output_path = sys.argv[3]         # 输出桩文件
    
    impl_functions = parse_acl_mdl_impl_functions(acl_mdl_header)
    tensor_functions = parse_acl_base_mdl_functions(acl_base_mdl_header)
    generate_stub_cpp(impl_functions, tensor_functions, output_path)
```

#### 3.4.2 桩函数示例

```cpp
// acl_mdl_impl_stub.cpp（自动生成）

#include "acl_base.h"

// acl_mdl.h Impl functions
aclError aclmdlLoadFromFileImpl(const char *modelPath, uint32_t *modelId) {
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlExecuteImpl(uint32_t modelId, aclmdlDataset *input, aclmdlDataset *output) {
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlUnloadImpl(uint32_t modelId) {
    return ACL_ERROR_API_NOT_SUPPORT;
}

// acl_base_mdl.h TensorDesc functions
aclTensorDesc *aclCreateTensorDesc(aclDataType dataType, 
                                    int64_t *dims, 
                                    size_t numDims, 
                                    aclFormat format) {
    return nullptr;
}

aclError aclDestroyTensorDesc(aclTensorDesc *desc) {
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclDataType aclGetTensorDescType(const aclTensorDesc *desc) {
    return ACL_DT_UNDEFINED;
}

aclError aclSetTensorShapeRange(aclTensorDesc *desc, 
                                 size_t dimsCount, 
                                 int64_t *dimsRange) {
    return ACL_ERROR_API_NOT_SUPPORT;
}
```

### 3.5 CMake 编译桩 so

**设计要求**：不管是否是 modena 形态，都需要编译桩 so。桩 so 的输出文件名与业务 so 保持一致（均为 libacl_mdl_impl.so），通过不同输出目录区分。桩 so 需包含 acl_mdl.h 和 acl_base_mdl.h 的所有接口。

```cmake
# api/acl/acl_model/CMakeLists.txt

# 始终编译桩 so（不受形态控制）
# 桩 so 放到 stub 子目录，与真实 so 区分

# 1. 生成桩文件（同时处理 acl_mdl.h 和 acl_base_mdl.h）
execute_process(
    COMMAND ${PYTHON_EXECUTABLE} 
        ${CMAKE_SOURCE_DIR}/scripts/generate_impl_stub.py
        ${CMAKE_SOURCE_DIR}/inc/external/acl/acl_mdl.h
        ${CMAKE_SOURCE_DIR}/inc/external/acl/acl_base_mdl.h
        ${CMAKE_CURRENT_BINARY_DIR}/stub/acl_mdl_impl_stub.cpp
    OUTPUT_VARIABLE STUB_GEN_OUTPUT
)

# 2. 编译桩 so
add_library(acl_mdl_impl_stub SHARED
    ${CMAKE_CURRENT_BINARY_DIR}/stub/acl_mdl_impl_stub.cpp
)

set_target_properties(acl_mdl_impl_stub PROPERTIES
    OUTPUT_NAME "acl_mdl_impl"           # 文件名与业务 so 相同
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/stub"  # 放到 stub 目录
)

target_link_libraries(acl_mdl_impl_stub PRIVATE
    c_sec
)

# 3. 真实业务 so（原有目标不变）
add_library(acl_mdl_impl SHARED
    model/model.cpp
    model/acl_aipp.cpp
    ...
)

set_target_properties(acl_mdl_impl PROPERTIES
    OUTPUT_NAME "acl_mdl_impl"           # 文件名与桩 so 相同
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"  # 放到默认目录
)

# 编译结果：
# ${CMAKE_CURRENT_BINARY_DIR}/libacl_mdl_impl.so       - 真实业务 so
# ${CMAKE_CURRENT_BINARY_DIR}/stub/libacl_mdl_impl.so  - 桩 so（包含 acl_mdl.h + acl_base_mdl.h 接口）
```

**编译输出结构**：

```
build/api/acl/acl_model/
├── libacl_mdl.so              # 路由层
├── libacl_mdl_impl.so         # 真实 OM 实现（normal 形态使用）
├── stub/
│   └── libacl_mdl_impl.so     # 桩 OM 实现（modena 形态使用）
└── libacl_mdl_impl_v2.so      # OM2 实现（两种形态都使用）
```

### 3.6 打包脚本处理

**设计原则**：不管是否是 modena 形态，打包的结构都是一致的。两种形态都打包真实 so 和 stub so。

**打包目录结构**：

```
package/lib64/
├── libacl_mdl.so              # 路由层
├── libacl_mdl_impl.so         # 真实 OM 实现
├── libacl_mdl_impl_v2.so      # OM2 实现
├── stub/
│   └── libacl_mdl_impl.so     # 桩 OM 实现
├── ge_executor_shared.so      # OM 底层依赖
├── graph.so                   # OM 底层依赖
├── gert.so                    # OM 底层依赖
├── ge_common_base.so          # OM 底层依赖
└── graph_base.so              # OM 底层依赖
```

**打包脚本示例**：

```bash
# scripts/package_acl_mdl.sh
# 打包阶段：不管形态，打包内容一致

BUILD_DIR="${BUILD_DIR:-build/api/acl/acl_model}"
PACKAGE_DIR="${PACKAGE_DIR:-package}"

package_acl_mdl_libs() {
    local pkg_dir="${PACKAGE_DIR}/lib64"
    mkdir -p "${pkg_dir}/stub"
    
    # 打包路由层和 OM2 实现
    cp "${BUILD_DIR}/libacl_mdl.so" "${pkg_dir}/"
    cp "${BUILD_DIR}/libacl_mdl_impl_v2.so" "${pkg_dir}/"
    
    # 打包真实 OM 实现
    cp "${BUILD_DIR}/libacl_mdl_impl.so" "${pkg_dir}/"
    
    # 打包桩 OM 实现（放到 stub 子目录）
    cp "${BUILD_DIR}/stub/libacl_mdl_impl.so" "${pkg_dir}/stub/"
    
    # 打包 OM 底层依赖
    cp "${BUILD_DIR}/../ge_executor_shared.so" "${pkg_dir}/"
    cp "${BUILD_DIR}/../graph.so" "${pkg_dir}/"
    cp "${BUILD_DIR}/../gert.so" "${pkg_dir}/"
    cp "${BUILD_DIR}/../ge_common_base.so" "${pkg_dir}/"
    cp "${BUILD_DIR}/../graph_base.so" "${pkg_dir}/"
    
    echo "Package completed: real so + stub so + OM dependencies"
}

package_acl_mdl_libs
```

### 3.7 安装脚本处理

**设计原则**：根据形态决定安装内容。modena 形态下使用 stub so 替换真实 so，不安装 OM 底层依赖。

**安装脚本示例**：

```bash
# scripts/install_acl_mdl.sh
# 安装阶段：根据形态选择安装内容

PRODUCT_FORM="${PRODUCT_FORM:-normal}"
PACKAGE_DIR="${PACKAGE_DIR:-package}"
INSTALL_PATH="${INSTALL_PATH:-/usr/local/Ascend}"

install_acl_mdl_libs() {
    local lib_dir="${INSTALL_PATH}/lib64"
    local pkg_dir="${PACKAGE_DIR}/lib64"
    mkdir -p "${lib_dir}"
    
    # 安装路由层和 OM2 实现（两种形态都安装）
    install -m 755 "${pkg_dir}/libacl_mdl.so" "${lib_dir}/"
    install -m 755 "${pkg_dir}/libacl_mdl_impl_v2.so" "${lib_dir}/"
    
    # 安装 impl so（根据形态选择）
    if [ "${PRODUCT_FORM}" == "modena" ]; then
        echo "Installing stub libacl_mdl_impl.so for modena"
        # modena 形态：使用 stub so 替换真实 so
        install -m 755 "${pkg_dir}/stub/libacl_mdl_impl.so" "${lib_dir}/libacl_mdl_impl.so"
        
        # modena 形态不安装 OM 底层依赖（节省空间）
    else
        echo "Installing real libacl_mdl_impl.so for normal"
        # normal 形态：使用真实 so
        install -m 755 "${pkg_dir}/libacl_mdl_impl.so" "${lib_dir}/"
        
        # normal 形态安装 OM 底层依赖
        install -m 755 "${pkg_dir}/ge_executor_shared.so" "${lib_dir}/"
        install -m 755 "${pkg_dir}/graph.so" "${lib_dir}/"
        install -m 755 "${pkg_dir}/gert.so" "${lib_dir}/"
        install -m 755 "${pkg_dir}/ge_common_base.so" "${lib_dir}/"
        install -m 755 "${pkg_dir}/graph_base.so" "${lib_dir}/"
    fi
}

install_acl_mdl_libs
```

### 3.8 形态对比

| 项目 | normal 形态 | modena 形态 |
|-----|------------|------------|
| **编译产物** | 真实 so + 桩 so | 真实 so + 桩 so |
| **打包内容** | 真实 so + 桩 so + OM 底层依赖 | 真实 so + 桩 so + OM 底层依赖 |
| **打包结构** | 一致（完整打包） | 一致（完整打包） |
| **安装选择** | 真实 impl.so + OM 底层依赖 | stub impl.so（替换真实 so） |
| **安装文件名** | libacl_mdl_impl.so | libacl_mdl_impl.so（同名） |
| **OM 底层依赖** | 安装 | 不安装 |
| **内存占用** | 较大 | 较小 |
| **模型格式支持** | OM + OM2 | 仅 OM2 |

**关键差异**：
- **打包阶段**：两种形态打包内容一致
- **安装阶段**：modena 形态用 stub so 替换真实 so，不安装 OM 底层依赖

### 3.9 构建流程

```bash
# 编译（两种形态都执行相同编译）
cmake ..
make

# 打包（不管形态，打包内容一致）
bash scripts/package_acl_mdl.sh

# 安装（根据形态参数选择安装内容）
bash scripts/install_acl_mdl.sh PRODUCT_FORM=normal   # 安装真实 so + OM 底层依赖
bash scripts/install_acl_mdl.sh PRODUCT_FORM=modena   # 安装 stub so（替换真实 so，无 OM 底层依赖）
```

---

## 附录

### A. 接口全量清单及 OM2 适配状态

acl_mdl.h 共 98 个接口，acl_base_mdl.h 共 26 个接口。根据分析结果，接口按适配状态和路由方式分类如下：

#### A.1 已支持 OM2 的接口（6 个）

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 工作量 | 备注 |
|-----|---------|---------|-------------|---------|-------|-----|
| 1 | aclmdlExecute | 同步执行模型 | ✅ 已支持 | 根据modelId路由 | - | |
| 2 | aclmdlExecuteAsync | 异步执行模型 | ✅ 已支持 | 根据modelId路由 | - | |
| 3 | aclmdlGetDesc | 获取模型描述 | ✅ 已支持 | 根据modelId路由 | 0.1 | 涉及ge tensordesc重写、aclresourcemanager适配 |
| 4 | aclmdlLoadFromFileWithMem | 从文件加载（用户管理内存） | ✅ 已支持 | 根据modelPath路由 | - | |
| 5 | aclmdlLoadFromMem | 从内存加载模型 | ✅ 已支持 | 根据modelData路由 | - | |
| 6 | aclmdlLoadFromMemWithMem | 从内存加载（用户管理内存） | ✅ 已支持 | 根据modelData路由 | - | |

#### A.2 待适配 OM2 的接口（34 个）

**加载执行类接口（10 个）：**

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 工作量 | 备注 |
|-----|---------|---------|-------------|---------|-------|-----|
| 7 | aclmdlLoadFromFile | 从文件加载模型 | ⏳ 待适配 | 根据modelPath路由 | 0.02 | AclResourceManager拆分om2部分 |
| 8 | aclmdlLoadFromFileWithQ | Queue 模式从文件加载 | ⏳ 待适配 | 根据modelPath路由 | 0.1 | |
| 9 | aclmdlLoadFromMemWithQ | Queue 模式从内存加载 | ⏳ 待适配 | 根据modelData路由 | 0.02 | |
| 10 | aclmdlLoadWithConfig | 根据配置加载模型 | ⏳ 待适配 | 根据handle路由 | 0.1 | |
| 11 | aclmdlUnload | 卸载模型 | ⏳ 待适配 | 根据modelId路由 | 0.02 | 涉及acl_resource_manager适配 |
| 12 | aclmdlExecuteV2 | 同步执行（含超时配置） | ⏳ 待适配 | 根据modelId路由 | 0.02 | |
| 13 | aclmdlGetDescFromFile | 加载前从文件获取描述 | ⏳ 待适配 | 根据modelPath路由 | 0.02 | |
| 14 | aclmdlGetDescFromMem | 加载前从内存获取描述 | ⏳ 待适配 | 根据modelData路由 | 0.02 | |
| 15 | aclmdlQuerySize | 查询模型内存需求 | ⏳ 待适配 | 根据modelPath路由 | 0.02 | |
| 16 | aclmdlQuerySizeFromMem | 从内存查询模型大小 | ⏳ 待适配 | 根据modelData路由 | 0.02 | |

**AIPP 相关接口（4 个）：**

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 工作量 |
|-----|---------|---------|-------------|---------|-------|
| 17 | aclmdlGetAippType | 获取 AIPP 类型 | ⏳ 待适配 | 根据modelId路由 | 0.02 |
| 18 | aclmdlGetFirstAippInfo | 获取静态 AIPP 信息 | ⏳ 待适配 | 根据modelId路由 | 0.02 |
| 19 | aclmdlSetInputAIPP | 设置输入 AIPP | ⏳ 待适配 | 根据modelId路由 | 0.02 |
| 20 | aclmdlSetAIPPByInputIndex | 按索引设置 AIPP | ⏳ 待适配 | 根据modelId路由 | 0.02 |

**动态档位接口（3 个）：**

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 工作量 |
|-----|---------|---------|-------------|---------|-------|
| 21 | aclmdlSetDynamicBatchSize | 设置动态档位 | ⏳ 待适配 | 根据modelId路由 | 0.02 |
| 22 | aclmdlSetDynamicHWSize | 设置动态 HW 档位 | ⏳ 待适配 | 根据modelId路由 | 0.02 |
| 23 | aclmdlSetInputDynamicDims | 设置动态维度档位 | ⏳ 待适配 | 根据modelId路由 | 0.02 |

**Bundle 相关接口（14 个）：**

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 工作量 |
|-----|---------|---------|-------------|---------|-------|
| 24 | aclmdlBundleLoadFromFile | 从文件加载 Bundle 模型 | ⏳ 待适配 | 根据modelPath路由 | 0.02 |
| 25 | aclmdlBundleLoadFromMem | 从内存加载 Bundle 模型 | ⏳ 待适配 | 根据modelData路由 | 0.02 |
| 26 | aclmdlBundleInitFromFile | 从文件初始化 Bundle | ⏳ 待适配 | 根据modelPath路由 | 0.02 |
| 27 | aclmdlBundleInitFromMem | 从内存初始化 Bundle | ⏳ 待适配 | 根据modelData路由 | 0.02 |
| 28 | aclmdlBundleQueryInfoFromFile | 从文件查询 Bundle 信息 | ⏳ 待适配 | 根据modelPath路由 | 0.02 |
| 29 | aclmdlBundleQueryInfoFromMem | 从内存查询 Bundle 信息 | ⏳ 待适配 | 根据modelData路由 | 0.02 |
| 30 | aclmdlBundleUnload | 卸载 Bundle 模型 | ⏳ 待适配 | 根据bundleId路由 | 0.02 |
| 31 | aclmdlBundleLoadModel | 加载 Bundle 内子模型 | ⏳ 待适配 | 根据bundleId路由 | 0.02 |
| 32 | aclmdlBundleLoadModelWithMem | 加载子模型（用户管理内存） | ⏳ 待适配 | 根据bundleId路由 | 0.02 |
| 33 | aclmdlBundleLoadModelWithConfig | 加载子模型（配置方式） | ⏳ 待适配 | 根据bundleId路由 | 0.02 |
| 34 | aclmdlBundleUnloadModel | 卸载 Bundle 内子模型 | ⏳ 待适配 | 根据bundleId路由 | 0.02 |
| 35 | aclmdlBundleGetModelNum | 获取 Bundle 子模型数量 | ⏳ 待适配 | 使用v2 so公共接口 | 0.02 | 涉及AclResourceManager，建议解耦 |
| 36 | aclmdlBundleGetModelId | 获取子模型 ID | ⏳ 待适配 | 使用v2 so公共接口 | 0.02 | 涉及AclResourceManager，建议解耦 |

**其他接口（4 个）：**

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 工作量 | 备注 |
|-----|---------|---------|-------------|---------|-------|-----|
| 37 | aclmdlCreateAndGetOpDesc | 根据任务 ID 获取算子描述 | ⏳ 待适配 | 待设计路由方式 | 0.1 | dfx接口，可选方案：om2维护映射关系或都查询一遍 |
| 38 | aclmdlGetCurOutputDims | 获取当前输出维度 | ⏳ 待适配 | 根据modelId路由 | 0.02 | |
| 39 | aclmdlGetOpAttr | 获取算子属性 | ⏳ 待适配 | 根据modelId路由 | 0.02 | |
| 40 | aclRecoverAllHcclTasks | 恢复所有 HCCL 任务 | ⏳ 待适配 | 两种接口都需要调用 | 0.02 | |

#### A.3 不涉及适配-数据结构操作（基于 modelDesc）（23 个）

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 |
|-----|---------|---------|-------------|---------|
| 41 | aclmdlCreateDesc | 创建模型描述结构 | ➖ 不涉及 | 使用v2 so公共接口 |
| 42 | aclmdlDestroyDesc | 销毁模型描述结构 | ➖ 不涉及 | 使用v2 so公共接口 |
| 43 | aclmdlGetNumInputs | 获取输入数量 | ➖ 不涉及 | 使用v2 so公共接口 |
| 44 | aclmdlGetNumOutputs | 获取输出数量 | ➖ 不涉及 | 使用v2 so公共接口 |
| 45 | aclmdlGetInputSizeByIndex | 获取指定输入大小 | ➖ 不涉及 | 使用v2 so公共接口 |
| 46 | aclmdlGetOutputSizeByIndex | 获取指定输出大小 | ➖ 不涉及 | 使用v2 so公共接口 |
| 47 | aclmdlGetInputDims | 获取输入维度信息 | ➖ 不涉及 | 使用v2 so公共接口 |
| 48 | aclmdlGetOutputDims | 获取输出维度信息 | ➖ 不涉及 | 使用v2 so公共接口 |
| 49 | aclmdlGetInputDimsV2 | 获取输入维度（含 AIPP） | ➖ 不涉及 | 使用v2 so公共接口 |
| 50 | aclmdlGetInputDimsRange | 获取输入维度范围 | ➖ 不涉及 | 使用v2 so公共接口 |
| 51 | aclmdlGetInputNameByIndex | 根据索引获取输入名称 | ➖ 不涉及 | 使用v2 so公共接口 |
| 52 | aclmdlGetOutputNameByIndex | 根据索引获取输出名称 | ➖ 不涉及 | 使用v2 so公共接口 |
| 53 | aclmdlGetInputFormat | 获取输入格式 | ➖ 不涉及 | 使用v2 so公共接口 |
| 54 | aclmdlGetOutputFormat | 获取输出格式 | ➖ 不涉及 | 使用v2 so公共接口 |
| 55 | aclmdlGetInputDataType | 获取输入数据类型 | ➖ 不涉及 | 使用v2 so公共接口 |
| 56 | aclmdlGetOutputDataType | 获取输出数据类型 | ➖ 不涉及 | 使用v2 so公共接口 |
| 57 | aclmdlGetInputIndexByName | 根据名称获取输入索引 | ➖ 不涉及 | 使用v2 so公共接口 |
| 58 | aclmdlGetOutputIndexByName | 根据名称获取输出索引 | ➖ 不涉及 | 使用v2 so公共接口 |
| 59 | aclmdlGetDynamicBatch | 获取动态档位列表 | ➖ 不涉及 | 使用v2 so公共接口 |
| 60 | aclmdlGetDynamicHW | 获取动态 HW 档位列表 | ➖ 不涉及 | 使用v2 so公共接口 |
| 61 | aclmdlGetInputDynamicGearCount | 获取动态档位数量 | ➖ 不涉及 | 使用v2 so公共接口 |
| 62 | aclmdlGetInputDynamicDims | 获取动态维度档位 | ➖ 不涉及 | 使用v2 so公共接口 |
| 63 | aclmdlGetTensorRealName | 获取真实张量名称 | ➖ 不涉及 | 使用v2 so公共接口 |

#### A.4 不涉及适配-数据结构操作（基于 Dataset/Config）（14 个）

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 |
|-----|---------|---------|-------------|---------|
| 64 | aclmdlCreateDataset | 创建数据集 | ➖ 不涉及 | 使用v2 so公共接口 |
| 65 | aclmdlDestroyDataset | 销毁数据集 | ➖ 不涉及 | 使用v2 so公共接口 |
| 66 | aclmdlAddDatasetBuffer | 添加数据缓冲 | ➖ 不涉及 | 使用v2 so公共接口 |
| 67 | aclmdlGetDatasetNumBuffers | 获取缓冲数量 | ➖ 不涉及 | 使用v2 so公共接口 |
| 68 | aclmdlGetDatasetBuffer | 获取指定缓冲 | ➖ 不涉及 | 使用v2 so公共接口 |
| 69 | aclmdlSetDatasetTensorDesc | 设置张量描述 | ➖ 不涉及 | 使用v2 so公共接口 |
| 70 | aclmdlGetDatasetTensorDesc | 获取张量描述 | ➖ 不涉及 | 使用v2 so公共接口 |
| 71 | aclmdlCreateExecConfigHandle | 创建执行配置句柄 | ➖ 不涉及 | 使用v2 so公共接口 |
| 72 | aclmdlDestroyExecConfigHandle | 销毁执行配置句柄 | ➖ 不涉及 | 使用v2 so公共接口 |
| 73 | aclmdlCreateConfigHandle | 创建加载配置句柄 | ➖ 不涉及 | 使用v2 so公共接口 |
| 74 | aclmdlDestroyConfigHandle | 销毁加载配置句柄 | ➖ 不涉及 | 使用v2 so公共接口 |
| 75 | aclmdlSetConfigOpt | 设置加载配置选项 | ➖ 不涉及 | 使用v2 so公共接口 |
| 76 | aclmdlSetExecConfigOpt | 设置执行配置选项 | ➖ 不涉及 | 使用v2 so公共接口 |
| 77 | aclmdlSetExternalWeightAddress | 设置外置权重地址 | ➖ 不涉及 | 使用v2 so公共接口 |

#### A.5 不涉及适配-数据结构操作（AIPP 参数）（14 个）

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 |
|-----|---------|---------|-------------|---------|
| 78 | aclmdlCreateAIPP | 创建 AIPP 参数结构 | ➖ 不涉及 | 使用v2 so公共接口 |
| 79 | aclmdlDestroyAIPP | 销毁 AIPP 参数结构 | ➖ 不涉及 | 使用v2 so公共接口 |
| 80 | aclmdlGetAippDataSize | 获取 AIPP 数据大小 | ➖ 不涉及 | 使用v2 so公共接口 |
| 81 | aclmdlSetAIPPInputFormat | 设置 AIPP 输入格式 | ➖ 不涉及 | 使用v2 so公共接口 |
| 82 | aclmdlSetAIPPCscParams | 设置 CSC 参数 | ➖ 不涉及 | 使用v2 so公共接口 |
| 83 | aclmdlSetAIPPRbuvSwapSwitch | 设置 RBUV 交换开关 | ➖ 不涉及 | 使用v2 so公共接口 |
| 84 | aclmdlSetAIPPAxSwapSwitch | 设置 AX 交换开关 | ➖ 不涉及 | 使用v2 so公共接口 |
| 85 | aclmdlSetAIPPSrcImageSize | 设置源图像尺寸 | ➖ 不涉及 | 使用v2 so公共接口 |
| 86 | aclmdlSetAIPPScfParams | 设置缩放参数 | ➖ 不涉及 | 使用v2 so公共接口 |
| 87 | aclmdlSetAIPPCropParams | 设置裁剪参数 | ➖ 不涉及 | 使用v2 so公共接口 |
| 88 | aclmdlSetAIPPPaddingParams | 设置填充参数 | ➖ 不涉及 | 使用v2 so公共接口 |
| 89 | aclmdlSetAIPPDtcPixelMean | 设置均值参数 | ➖ 不涉及 | 使用v2 so公共接口 |
| 90 | aclmdlSetAIPPDtcPixelMin | 设置最小值参数 | ➖ 不涉及 | 使用v2 so公共接口 |
| 91 | aclmdlSetAIPPPixelVarReci | 设置方差倒数参数 | ➖ 不涉及 | 使用v2 so公共接口 |

#### A.6 不涉及适配-数据结构操作（Bundle 工具）（5 个）

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 |
|-----|---------|---------|-------------|---------|
| 92 | aclmdlBundleCreateQueryInfo | 创建 Bundle 查询信息结构 | ➖ 不涉及 | 使用v2 so公共接口 |
| 93 | aclmdlBundleDestroyQueryInfo | 销毁 Bundle 查询信息结构 | ➖ 不涉及 | 使用v2 so公共接口 |
| 94 | aclmdlBundleGetQueryModelNum | 获取查询结果中的子模型数量 | ➖ 不涉及 | 使用v2 so公共接口 |
| 95 | aclmdlBundleGetVarWeightSize | 获取变量权重大小 | ➖ 不涉及 | 使用v2 so公共接口 |
| 96 | aclmdlBundleGetSize | 获取子模型内存大小 | ➖ 不涉及 | 使用v2 so公共接口 |

#### A.7 不涉及适配-nano 形态专属接口（2 个）

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 备注 |
|-----|---------|---------|-------------|-----|
| 97 | aclmdlExecuteAsyncV2 | 异步执行（含超时配置） | ➖ 不涉及 | 仅 nano 形态支持 |
| 98 | aclmdlQueryExeOMDesc | 查询模型分区详情 | ➖ 不涉及 | 仅 nano 形态支持 |

---

### A.8 acl_base_mdl.h 接口清单（TensorDesc 操作，26 个）

acl_base_mdl.h 定义了 TensorDesc 数据结构操作接口，共 26 个接口，均为纯数据结构操作，不涉及底层执行器，无需适配 OM2：

| 序号 | 接口名称 | 功能说明 | OM2 适配状态 | 路由方式 | 备注 |
|-----|---------|---------|-------------|---------|-----|
| 1 | aclCreateTensorDesc | 创建 TensorDesc | ➖ 不涉及 | 使用v2 so公共接口 | |
| 2 | aclDestroyTensorDesc | 销毁 TensorDesc | ➖ 不涉及 | 使用v2 so公共接口 | |
| 3 | aclSetTensorShapeRange | 设置形状范围 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 4 | aclSetTensorValueRange | 设置值范围 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 5 | aclGetTensorDescType | 获取数据类型 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 6 | aclGetTensorDescFormat | 获取格式 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 7 | aclGetTensorDescSize | 获取大小 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 8 | aclGetTensorDescElementCount | 获取元素数量 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 9 | aclGetTensorDescNumDims | 获取维度数量 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 10 | aclGetTensorDescDim | 获取指定维度大小 | ➖ 不涉及 | 使用v2 so公共接口 | deprecated |
| 11 | aclGetTensorDescDimV2 | 获取指定维度大小 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 12 | aclGetTensorDescDimRange | 获取维度范围 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 13 | aclSetTensorDescName | 设置名称 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 14 | aclGetTensorDescName | 获取名称 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 15 | aclTransTensorDescFormat | 转换格式 | ⏳ 待适配 | 待设计路由方式 | 依赖 ge::GeFormatUtil::TransShape，需解耦 GE |
| 16 | aclSetTensorStorageFormat | 设置存储格式 | ➖ 不涉及 | 使用v2 so公共接口 | deprecated |
| 17 | aclSetTensorStorageShape | 设置存储形状 | ➖ 不涉及 | 使用v2 so公共接口 | deprecated |
| 18 | aclSetTensorFormat | 设置格式 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 19 | aclSetTensorShape | 设置形状 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 20 | aclSetTensorOriginFormat | 设置原始格式 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 21 | aclSetTensorOriginShape | 设置原始形状 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 22 | aclGetTensorDescByIndex | 按索引获取 TensorDesc | ➖ 不涉及 | 使用v2 so公共接口 | |
| 23 | aclGetTensorDescAddress | 获取 TensorDesc 地址 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 24 | aclSetTensorDynamicInput | 设置动态输入名称 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 25 | aclSetTensorConst | 设置常量数据 | ➖ 不涉及 | 使用v2 so公共接口 | |
| 26 | aclSetTensorPlaceMent | 设置内存类型 | ➖ 不涉及 | 使用v2 so公共接口 | |

**acl_base_mdl.h 统计**：26 个接口，其中 25 个为 TensorDesc 数据结构操作，无需适配 OM2。**aclTransTensorDescFormat 需待适配**，因为该接口依赖 ge::GeFormatUtil::TransShape，需解耦 GE 实现。

---

### A.9 全量统计汇总

| 头文件 | 接口数量 | 需适配 | 不涉及 |
|--------|---------|--------|--------|
| acl_mdl.h | 98 | 40（已支持 6 + 待适配 34） | 58（数据结构 56 + nano 形态 2） |
| acl_base_mdl.h | 26 | 1（aclTransTensorDescFormat） | 25 |
| **合计** | **124** | **41** | **83** |

**工作量估算**：
- acl_mdl.h 已支持接口：6 个，无需额外工作（aclmdlGetDesc 需适配 aclresourcemanager）
- acl_mdl.h 待适配接口：34 个
- acl_base_mdl.h 待适配接口：1 个（aclTransTensorDescFormat），需解耦 GE 实现

### B. 文件组织

```
scripts/
├── generate_impl_stub.py    # 桩文件生成脚本（处理 acl_mdl.h + acl_base_mdl.h）
├── package_acl_mdl.sh       # 打包脚本（形态判断）
└── install_acl_mdl.sh       # 安装脚本（形态判断）

api/acl/acl_model/
├── model/
│   ├── model.cpp            # OM 实现（libacl_mdl_impl.so）
│   ├── model_v2.cpp         # OM2 实现（新增，libacl_mdl_impl_v2.so）
│   ├── model_common.cpp     # 公共逻辑（新增，libacl_mdl_impl_v2.so）
├── CMakeLists.txt           # 构建配置（编译真实 so + 桩 so）

build/api/acl/acl_model/
├── libacl_mdl.so            # 路由层
├── libacl_mdl_impl.so       # 真实 OM 实现
├── libacl_mdl_impl_v2.so    # OM2 实现
└── stub/
│   └── libacl_mdl_impl.so   # 桩 OM 实现（modena 形态使用，包含 124 个接口）
```

**桩 so 接口覆盖**：
- acl_mdl.h 接口：98 个（aclmdl*Impl 函数）
- acl_base_mdl.h 接口：26 个（TensorDesc 操作函数）
- 总计：124 个接口

### C. 构建命令

```bash
# 编译（两种形态统一编译，同时生成真实 so 和桩 so）
cmake ..
make

# 打包（不管形态，打包内容一致）
bash scripts/package_acl_mdl.sh

# 安装（根据形态参数选择安装内容）
bash scripts/install_acl_mdl.sh PRODUCT_FORM=normal   # 安装真实 so + OM 底层依赖
bash scripts/install_acl_mdl.sh PRODUCT_FORM=modena   # 安装 stub so（替换真实 so，无 OM 底层依赖）
```

---

## 验收标准

1. 核心接口（加载、执行、描述、查询）完成 OM2 适配
2. libacl_mdl_impl.so 和 libacl_mdl_impl_v2.so 拆分完成
3. modena 形态桩 so 编译和打包流程验证通过
4. OM 格式模型在 normal 形态继续正常执行
5. OM2 格式模型在两种形态都能正常执行
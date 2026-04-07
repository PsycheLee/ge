# SRS-OM2支持外置权重

## 1. 概述

OM2（Offline Model 2）支持外置权重功能，允许用户自行管理模型运行的内存。通过外置权重接口，用户可以将权重数据存放在指定的Device内存中，实现更灵活的内存管理。

## 2. 背景与现状

### 2.1 背景

OM2 旨在提供更灵活的离线模型执行能力，支持用户自行管理模型权重内存。外置权重功能使得用户可以在模型加载前预先分配和初始化权重内存，提升内存复用效率。

### 2.2 现状分析

当前 ACL 接口需适配 OM2 场景的外置权重加载，主要涉及以下接口：
- 模型加载接口：支持从文件/内存加载模型并指定外置权重内存
- 模型查询接口：获取模型执行所需的内存大小信息

## 3. 功能需求

### 3.1 接口功能说明

|接口|功能说明|
|-|-|
|aclmdlLoadFromFileWithMem|从文件加载离线模型数据，由用户自行管理模型运行的内存。|
|aclmdlLoadFromMemWithMem|从内存加载离线模型数据，由用户自行管理模型运行的内存。|
|aclmdlLoadWithConfig|指定模型加载时需要的配置信息，并进行模型加载。|
|aclmdlSetExternalWeightAddress|配置存放外置权重的Device内存，调用方需在模型加载前将外置权重数据复制到该内存中。若存在多个外置权重文件，则需多次调用此接口。|
|aclmdlQuerySize|根据模型文件获取模型执行时所需的权值内存大小、工作内存大小。|
|aclmdlQuerySizeFromMem|根据内存中的模型数据获取模型执行时所需的权值内存大小、工作内存大小。|

## 4. 非功能需求

### 4.1 兼容性需求

- OM2 外置权重接口行为与现有 ACL 接口保持一致
- 支持 OM2 与 OM 模型加载接口的混合使用

## 5. 详细设计

### 5.1 aclmdlLoadFromFileWithMem

**功能说明**：从文件加载离线模型数据，由用户自行管理模型运行的内存。

**执行步骤**：
1. 校验模型为om2模型
2. 组装ModelLoadArg
3. 调用LoadOm2ExecutorFromData将ModelLoadArg传递给executor

**适配修改**：
1. 适配 aclmdlLoadFromFileWithMemImpl :增加om2分支，使用 ConstructGeModelLoadArg() 组装 ModelLoadArg
2. 适配 Om2ModelLoadLoadFromFileWithMem :增加入参传递 ModelLoadArg
3. 适配 LoadOm2ExecutorFromData :传递 ModelLoadArg

---

### 5.2 aclmdlLoadFromMemWithMem

**功能说明**：从内存加载离线模型数据，由用户自行管理模型运行的内存。

**执行步骤**：同 aclmdlLoadFromFileWithMem

**适配修改**：
1. 适配 aclmdlLoadFromMemWithMemImpl :增加om2分支，使用 ConstructGeModelLoadArg() 组装 ModelLoadArg
2. 适配 Om2ModelLoadFromMemWithMem :增加入参传递ModelLoadArg
3. 适配 LoadOm2ExecutorFromData :传递ModelLoadArg

---

### 5.3 aclmdlLoadWithConfig

**功能说明**：指定模型加载时需要的配置信息，并进行模型加载。

**支持场景**：
- ACL_MDL_LOAD_FROM_FILE
- ACL_MDL_LOAD_FROM_FILE_WITH_MEM
- ACL_MDL_LOAD_FROM_MEM
- ACL_MDL_LOAD_FROM_MEM_WITH_MEM

**适配修改**：
1. aclmdlLoadWithConfigImpl 增加om2执行分支
2. aclmdlLoadWithConfigImpl 不支持的场景校验拦截

---

### 5.4 aclmdlSetExternalWeightAddress

**功能说明**：配置存放外置权重的Device内存，调用方需在模型加载前将外置权重数据复制到该内存中。

**适配说明**：接口无需针对om2做适配

---

### 5.5 aclmdlQuerySize

**功能说明**：根据模型文件获取模型执行时所需的权值内存大小、工作内存大小。

**适配修改**：
1. 增加om2分支
2. 调用 om2 执行器的 GetMemAndWeightSize() 接口获取工作内存大小和权重大小

---

### 5.6 aclmdlQuerySizeFromMem

**功能说明**：根据内存中的模型数据获取模型执行时所需的权值内存大小、工作内存大小。

**适配修改**：
1. 增加om2分支
2. 调用 om2 执行器的 GetMemAndWeightSize() 接口获取工作内存大小和权重大小

## 6. 验收标准

### 6.1 功能验收

| 验收项 | 验收标准 |
|--------|----------|
| aclmdlLoadFromFileWithMem | OM2模型能从文件加载，用户可自行管理内存 |
| aclmdlLoadFromMemWithMem | OM2模型能从内存加载，用户可自行管理内存 |
| aclmdlLoadWithConfig | 支持带配置加载OM2模型 |
| aclmdlSetExternalWeightAddress | 能正确配置外置权重地址 |
| aclmdlQuerySize | 能正确查询OM2模型的内存需求 |
| aclmdlQuerySizeFromMem | 能正确从内存查询OM2模型的内存需求 |

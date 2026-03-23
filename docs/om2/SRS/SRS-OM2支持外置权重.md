# RFC-004: ACL 接口支持 OM2 外置权重

## 摘要

OM2 支持外置权重，相关接口适配。

## 整体设计

ACL接口适配列表

|接口|功能|
|-|-|
|aclmdlLoadFromFileWithMem|从文件加载离线模型数据，由用户自行管理模型运行的内存。|
|aclmdlLoadFromMemWithMem|从内存加载离线模型数据，由用户自行管理模型运行的内存。|
|aclmdlLoadWithConfig|指定模型加载时需要的配置信息，并进行模型加载。|
|aclmdlSetExternalWeightAddress|配置存放外置权重的Device内存，调用方需在模型加载前将外置权重数据复制到该内存中。若存在多个外置权重文件，则需多次调用此接口。|
|aclmdlQuerySize|根据模型文件获取模型执行时所需的权值内存大小、工作内存大小。|
|aclmdlQuerySizeFromMem|根据内存中的模型数据获取模型执行时所需的权值内存大小、工作内存大小。|

## 详细设计

### aclmdlLoadFromFileWithMem

接口参考静态图执行，执行步骤如下
1.校验模型为om2模型
2.组装ModelLoadArg
3.调用LoadOm2ExecutorFromData将ModelLoadArg传递给executor

适配修改：
1. 适配 aclmdlLoadFromFileWithMemImpl :增加om2分支，使用 ConstructGeModelLoadArg() 组装 ModelLoadArg
2. 适配 Om2ModelLoadFromFileWithMem :增加入参传递 ModelLoadArg
3. 适配 LoadOm2ExecutorFromData :传递 ModelLoadArg

### aclmdlLoadFromMemWithMem

接口流程同 aclmdlLoadFromFileWithMem

适配修改：
1. 适配 aclmdlLoadFromMemWithMemImpl :增加om2分支，使用 ConstructGeModelLoadArg() 组装 ModelLoadArg
2. 适配 Om2ModelLoadFromMemWithMem :增加入参传递ModelLoadArg
3. 适配 LoadOm2ExecutorFromData :传递ModelLoadArg

### aclmdlLoadWithConfig

接口主要适配 ACL_MDL_LOAD_FROM_FILE、ACL_MDL_LOAD_FROM_FILE_WITH_MEM、ACL_MDL_LOAD_FROM_MEM、ACL_MDL_LOAD_FROM_MEM_WITH_MEM 四种场景，分别对应的是 aclmdlLoadFromFile、aclmdlLoadFromFileWithMem、aclmdlLoadFromMem、aclmdlLoadFromMemWithMem四个接口。

适配修改：
1. aclmdlLoadWithConfigImpl 增加om2执行分支
2. aclmdlLoadWithConfigImpl 不支持的场景校验拦截

### aclmdlSetExternalWeightAddress

接口无需针对om2做适配

### aclmdlQuerySize

接口适配：
1. 增加om2分支
2. 调用 om2 执行器的 GetMemAndWeightSize() 接口获取工作内存大小和权重大小。

### aclmdlQuerySizeFromMem

接口适配：
1. 增加om2分支
2. 调用 om2 执行器的 GetMemAndWeightSize() 接口获取工作内存大小和权重大小。


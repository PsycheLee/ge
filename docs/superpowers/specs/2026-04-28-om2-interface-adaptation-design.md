# OM2接口适配实现设计文档

## 一、概述

### 1.1 目标

完成25个待适配接口的OM2路由层和实现层代码，实现OM和OM2的SO解耦。

### 1.2 设计原则

1. **路由层正常判断**：在`acl_model.cpp`中添加路由判断逻辑，根据模型类型分支调用Impl或ImplV2
2. **OM2返回不支持**：在`model_v2.cpp`等文件中实现ImplV2函数，统一返回`ACL_ERROR_API_NOT_SUPPORT`
3. **保持架构完整**：即使当前不支持，也要保持路由层结构完整，便于后续扩展

### 1.3 待适配接口清单

| 模块 | 接口数量 | 涉及文件 |
|-----|---------|---------|
| Queue接口 | 3 | acl_model.cpp, model_v2.cpp |
| AIPP接口 | 4 | acl_model.cpp, acl_aipp_v2.cpp |
| 动态档位接口 | 3 | acl_model.cpp, model_v2.cpp |
| Bundle接口 | 14 | acl_model.cpp, model_v2.cpp |
| 资源恢复接口 | 1 | acl_model.cpp, model_v2.cpp |
| **总计** | **25** | - |

## 二、实现方案

### 2.1 模块1：Queue接口（3个）

#### 2.1.1 涉及接口

1. `aclmdlLoadFromFileWithQ`
2. `aclmdlLoadFromMemWithQ`
3. `aclmdlLoadWithConfig`

#### 2.1.2 实现步骤

**步骤1：在acl_model.cpp中修改路由层**

当前代码：
```cpp
aclError aclmdlLoadFromFileWithQ(const char *modelPath, uint32_t *modelId,
                                 const uint32_t *inputQ, size_t inputQNum,
                                 const uint32_t *outputQ, size_t outputQNum)
{
    return aclmdlLoadFromFileWithQImpl(modelPath, modelId, inputQ, inputQNum, outputQ, outputQNum);
}
```

修改为：
```cpp
aclError aclmdlLoadFromFileWithQ(const char *modelPath, uint32_t *modelId,
                                 const uint32_t *inputQ, size_t inputQNum,
                                 const uint32_t *outputQ, size_t outputQNum)
{
    // 参数校验
    if (modelPath == nullptr || modelId == nullptr) {
        ACL_LOG_ERROR("[Check][Param] Invalid param.");
        return ACL_ERROR_PARAM_INVALID;
    }

    // 路由判断：检查是否为OM2模型
    bool isOm2Model = false;
    aclError ret = IsOm2ModelByPath(modelPath, &isOm2Model);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    // 分支调用
    if (isOm2Model) {
        return aclmdlLoadFromFileWithQImplV2(modelPath, modelId, inputQ, inputQNum, outputQ, outputQNum);
    } else {
        return aclmdlLoadFromFileWithQImpl(modelPath, modelId, inputQ, inputQNum, outputQ, outputQNum);
    }
}
```

**步骤2：在model_v2.cpp中实现ImplV2函数**

```cpp
aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId,
                                       const uint32_t *inputQ, size_t inputQNum,
                                       const uint32_t *outputQ, size_t outputQNum)
{
    (void)modelPath;
    (void)modelId;
    (void)inputQ;
    (void)inputQNum;
    (void)outputQ;
    (void)outputQNum;

    ACL_LOG_ERROR("[OM2] Queue mode not support for OM2 model, path=%s", modelPath);
    return ACL_ERROR_API_NOT_SUPPORT;
}
```

**步骤3：实现路由判断函数IsOm2ModelByPath**

需要创建`model_common.cpp`文件，实现路由判断函数：

```cpp
aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2)
{
    if (modelPath == nullptr || isOm2 == nullptr) {
        return ACL_ERROR_PARAM_INVALID;
    }

    // 打开文件读取magic头
    FILE *fp = fopen(modelPath, "rb");
    if (fp == nullptr) {
        ACL_LOG_ERROR("Failed to open model file: %s", modelPath);
        return ACL_ERROR_OPEN_FILE;
    }

    // 读取前4个字节检查magic
    char magic[4] = {0};
    size_t readSize = fread(magic, 1, 4, fp);
    fclose(fp);

    if (readSize != 4) {
        ACL_LOG_ERROR("Failed to read model file magic");
        return ACL_ERROR_READ_MODEL_FAILURE;
    }

    // 检查是否为"OM2\0"
    *isOm2 = (magic[0] == 'O' && magic[1] == 'M' && magic[2] == '2' && magic[3] == '\0');
    return ACL_SUCCESS;
}
```

#### 2.1.3 其他Queue接口

`aclmdlLoadFromMemWithQ`和`aclmdlLoadWithConfig`的实现方式类似，分别使用：
- `IsOm2ModelByData(modelData, modelSize, &isOm2)` - 从内存数据判断
- `IsOm2ModelByConfig(handle, &isOm2)` - 从配置句柄判断

### 2.2 模块2：AIPP接口（4个）

#### 2.2.1 涉及接口

1. `aclmdlGetAippType`
2. `aclmdlGetFirstAippInfo`
3. `aclmdlSetInputAIPP`
4. `aclmdlSetAIPPByInputIndex`

#### 2.2.2 实现步骤

**步骤1：在acl_model.cpp中修改路由层**

```cpp
aclError aclmdlGetAippType(uint32_t modelId, size_t index,
                           aclAippType *aippType,
                           size_t *dynamicAttachedDataIndex,
                           size_t *dynamicBatchDataIndex)
{
    // 参数校验
    if (aippType == nullptr) {
        ACL_LOG_ERROR("[Check][Param] Invalid param.");
        return ACL_ERROR_PARAM_INVALID;
    }

    // 路由判断：根据modelId判断是否为OM2模型
    bool isOm2Model = IsOm2ModelById(modelId);

    // 分支调用
    if (isOm2Model) {
        return aclmdlGetAippTypeImplV2(modelId, index, aippType,
                                       dynamicAttachedDataIndex,
                                       dynamicBatchDataIndex);
    } else {
        return aclmdlGetAippTypeImpl(modelId, index, aippType,
                                     dynamicAttachedDataIndex,
                                     dynamicBatchDataIndex);
    }
}
```

**步骤2：在acl_aipp_v2.cpp中实现ImplV2函数**

```cpp
aclError aclmdlGetAippTypeImplV2(uint32_t modelId, size_t index,
                                 aclAippType *aippType,
                                 size_t *dynamicAttachedDataIndex,
                                 size_t *dynamicBatchDataIndex)
{
    (void)modelId;
    (void)index;
    (void)aippType;
    (void)dynamicAttachedDataIndex;
    (void)dynamicBatchDataIndex;

    ACL_LOG_ERROR("[OM2] AIPP interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}
```

**步骤3：实现IsOm2ModelById函数**

在`model_common.cpp`中添加：

```cpp
bool IsOm2ModelById(uint32_t modelId)
{
    // 从AclResourceManagerV2查询
    auto &resourceManagerV2 = acl::AclResourceManagerV2::GetInstance();
    return resourceManagerV2.IsOm2ModelById(modelId);
}
```

### 2.3 模块3：动态档位接口（3个）

#### 2.3.1 涉及接口

1. `aclmdlSetDynamicBatchSize`
2. `aclmdlSetDynamicHWSize`
3. `aclmdlSetInputDynamicDims`

#### 2.3.2 实现方式

与AIPP接口类似，使用`IsOm2ModelById`进行路由判断，ImplV2函数返回`ACL_ERROR_NOT_SUPPORTED`（注意：动态档位使用NOT_SUPPORTED而不是API_NOT_SUPPORT）。

### 2.4 模块4：Bundle接口（14个）

#### 2.4.1 接口分类

**加载类（6个）**：
- `aclmdlBundleLoadFromFile` - 使用IsOm2ModelByPath
- `aclmdlBundleLoadFromMem` - 使用IsOm2ModelByData
- `aclmdlBundleInitFromFile` - 使用IsOm2ModelByPath
- `aclmdlBundleInitFromMem` - 使用IsOm2ModelByData
- `aclmdlBundleQueryInfoFromFile` - 使用IsOm2ModelByPath
- `aclmdlBundleQueryInfoFromMem` - 使用IsOm2ModelByData

**管理类（6个）**：
- `aclmdlBundleUnload` - 使用IsOm2BundleById
- `aclmdlBundleLoadModel` - 使用IsOm2BundleById
- `aclmdlBundleUnloadModel` - 使用IsOm2BundleById
- `aclmdlBundleGetWeightSize` - 使用IsOm2BundleById
- `aclmdlBundleGetModelId` - 使用IsOm2BundleById
- `aclmdlBundleGetModelName` - 使用IsOm2BundleById

**内存类（2个）**：
- `aclmdlBundleLoadFromFileWithMem` - 使用IsOm2ModelByPath
- `aclmdlBundleLoadFromMemWithMem` - 使用IsOm2ModelByData

#### 2.4.2 实现IsOm2BundleById函数

```cpp
bool IsOm2BundleById(uint32_t bundleId)
{
    // 从AclResourceManagerV2查询
    auto &resourceManagerV2 = acl::AclResourceManagerV2::GetInstance();
    return resourceManagerV2.IsOm2BundleById(bundleId);
}
```

### 2.5 模块5：aclRecoverAllHcclTasks（1个）

#### 2.5.1 特殊处理

这个接口需要双路径调用（OM和OM2都需要调用），无需路由判断。

```cpp
aclError aclRecoverAllHcclTasks()
{
    // OM和OM2都需要调用
    aclError ret1 = aclRecoverAllHcclTasksImpl();    // OM路径
    aclError ret2 = aclRecoverAllHcclTasksImplV2();  // OM2路径

    // 任意一个失败则返回失败
    if (ret1 != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM] Recover HCCL tasks failed, ret=%d", ret1);
        return ret1;
    }
    if (ret2 != ACL_SUCCESS) {
        ACL_LOG_ERROR("[OM2] Recover HCCL tasks failed, ret=%d", ret2);
        return ret2;
    }

    return ACL_SUCCESS;
}
```

## 三、文件修改清单

### 3.1 需要修改的文件

| 文件 | 修改内容 | 行数估算 |
|-----|---------|---------|
| acl_model.cpp | 添加25个接口的路由判断逻辑 | ~500行 |
| model_v2.cpp | 添加Queue、动态档位、Bundle、资源恢复接口的ImplV2实现 | ~300行 |
| acl_aipp_v2.cpp | 添加4个AIPP接口的ImplV2实现 | ~80行 |
| model_common.cpp | 创建文件，实现路由判断函数 | ~200行 |
| model_common.h | 创建文件，声明路由判断函数 | ~50行 |

### 3.2 需要创建的文件

- `model_common.cpp` - 公共路由判断函数实现
- `model_common.h` - 公共路由判断函数声明

## 四、实现顺序

### 4.1 第一阶段：基础设施

1. 创建`model_common.h`和`model_common.cpp`
2. 实现路由判断函数：
   - `IsOm2ModelByPath`
   - `IsOm2ModelByData`
   - `IsOm2ModelById`
   - `IsOm2BundleById`

### 4.2 第二阶段：分模块实现

1. **Queue接口**（3个）- 验证架构
2. **AIPP接口**（4个）- 验证AIPP路径
3. **动态档位接口**（3个）- 相对独立
4. **Bundle接口**（14个）- 最复杂
5. **资源恢复接口**（1个）- 特殊处理

### 4.3 第三阶段：测试验证

1. 编译验证
2. 单元测试
3. 集成测试

## 五、关键设计要点

### 5.1 统一错误码

- Queue/AIPP/Bundle接口：`ACL_ERROR_API_NOT_SUPPORT`
- 动态档位接口：`ACL_ERROR_NOT_SUPPORTED`

### 5.2 日志规范

```cpp
ACL_LOG_ERROR("[OM2] XXX interface not support for OM2 model.");
```

### 5.3 参数处理

所有ImplV2函数需要：
1. 使用`(void)param`避免未使用参数警告
2. 统一返回错误码
3. 添加日志说明

## 六、依赖关系

### 6.1 依赖的类

- `AclResourceManagerV2` - 用于IsOm2ModelById和IsOm2BundleById
- 需要确保该类已经实现并可用

### 6.2 头文件依赖

```cpp
#include "acl_model_impl.h"
#include "acl_model_impl_v2.h"
#include "model_common.h"
#include "acl_resource_manager_v2.h"
```

## 七、验收标准

1. ✅ 所有25个接口的路由层实现完成
2. ✅ 所有25个接口的ImplV2实现完成
3. ✅ 路由判断函数实现完成
4. ✅ 代码编译通过
5. ✅ OM模型继续正常工作
6. ✅ OM2模型调用待适配接口返回正确错误码

## 八、风险与注意事项

### 8.1 风险

1. **AclResourceManagerV2未实现**：需要确认该类已经实现
2. **头文件依赖**：需要确认所有头文件路径正确
3. **编译依赖**：需要确认CMakeLists.txt配置正确

### 8.2 注意事项

1. 保持代码风格一致
2. 添加必要的注释
3. 参数校验要完整
4. 错误日志要清晰

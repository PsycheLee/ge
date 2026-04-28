# AIPP 接口模块详细适配方案

## 一、模块概述

### 1.1 接口列表

AIPP（AI Pre-Processing）接口共4个，用于模型预处理配置，涉及图像预处理参数设置。

**⏳ 待适配接口（4个）**

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 1 | aclmdlGetAippType | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 2 | aclmdlGetFirstAippInfo | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 3 | aclmdlSetInputAIPP | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 4 | aclmdlSetAIPPByInputIndex | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

**说明**：
- OM2场景：当前仅支持静态AIPP，AIPP信息从model_meta.json解析
- 待适配接口：路由层正常分支，ImplV2函数返回 ACL_ERROR_API_NOT_SUPPORT
- OM场景：正常实现AIPP配置逻辑

---

## 二、OM2 AIPP 概念澄清

### 2.1 OM 与 OM2 的 AIPP 差异

| 项目 | OM格式 | OM2格式 | 差异说明 |
|-----|--------|---------|---------|
| **AIPP存储位置** | 模型结构内嵌 | model_meta.json | OM2将AIPP信息存储在元数据JSON中 |
| **AIPP类型** | 静态/动态 AIPP | 仅静态 AIPP | OM2暂不支持动态AIPP |
| **参数传递方式** | GeTensorDesc附加属性 | Om2TensorDesc独立字段 | 数据结构差异 |
| **配置时机** | 加载前配置 | 加载后配置 | OM2支持执行前配置AIPP参数 |
| **底层依赖** | graph::AippInfo | om2_executor内部 | OM2不依赖graph库 |

---

## 三、当前处理策略

### 3.1 路由实现示例

所有AIPP接口采用相同的处理策略：路由层正常判断，OM2实现层返回不支持。

**路由层实现**：
```cpp
aclError aclmdlGetAippType(uint32_t modelId, size_t index,
                           aclAippType *aippType,
                           size_t *dynamicAttachedDataIndex,
                           size_t *dynamicBatchDataIndex) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Model = resource_manager_v2.IsOm2ModelById(modelId);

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

aclError aclmdlGetFirstAippInfo(uint32_t modelId, size_t index,
                               aclmdlAippInfo *aippInfo) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Model = resource_manager_v2.IsOm2ModelById(modelId);

    if (isOm2Model) {
        return aclmdlGetFirstAippInfoImplV2(modelId, index, aippInfo);
    } else {
        return aclmdlGetFirstAippInfoImpl(modelId, index, aippInfo);
    }
}

aclError aclmdlSetInputAIPP(uint32_t modelId, size_t index,
                           aclmdlAippInfo *aippInfo) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Model = resource_manager_v2.IsOm2ModelById(modelId);

    if (isOm2Model) {
        return aclmdlSetInputAIPPImplV2(modelId, index, aippInfo);
    } else {
        return aclmdlSetInputAIPPImpl(modelId, index, aippInfo);
    }
}

aclError aclmdlSetAIPPByInputIndex(uint32_t modelId, size_t inputIndex,
                                  aclmdlAippInfo *aippInfo) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Model = resource_manager_v2.IsOm2ModelById(modelId);

    if (isOm2Model) {
        return aclmdlSetAIPPByInputIndexImplV2(modelId, inputIndex, aippInfo);
    } else {
        return aclmdlSetAIPPByInputIndexImpl(modelId, inputIndex, aippInfo);
    }
}
```

**OM2实现层（返回不支持）**：
```cpp
aclError aclmdlGetAippTypeImplV2(uint32_t modelId, size_t index,
                                 aclAippType *aippType,
                                 size_t *dynamicAttachedDataIndex,
                                 size_t *dynamicBatchDataIndex) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] AIPP interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlGetFirstAippInfoImplV2(uint32_t modelId, size_t index,
                                      aclmdlAippInfo *aippInfo) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] AIPP interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetInputAIPPImplV2(uint32_t modelId, size_t index,
                                  aclmdlAippInfo *aippInfo) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] AIPP interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlSetAIPPByInputIndexImplV2(uint32_t modelId, size_t inputIndex,
                                         aclmdlAippInfo *aippInfo) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] AIPP interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}
```

---

## 四、总结

### 4.1 待适配接口统计

| 接口类别 | 待适配数量 | 处理策略 |
|---------|-----------|---------|
| **查询类** | 2个 | aclmdlGetAippType、aclmdlGetFirstAippInfo返回不支持 |
| **配置类** | 2个 | aclmdlSetInputAIPP、aclmdlSetAIPPByInputIndex返回不支持 |
| **总计** | **4个** | 路由层正常分支，ImplV2返回ACL_ERROR_API_NOT_SUPPORT |

### 4.2 测试要点

- ✅ 路由判断准确性（OM/OM2模型区分）
- ✅ OM2场景返回不支持错误码（ACL_ERROR_API_NOT_SUPPORT）
- ✅ OM场景正常执行AIPP配置逻辑


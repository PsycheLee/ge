# 动态档位及其他接口模块适配方案

## 一、模块概述

动态档位及其他接口共7个，分为两类：
- 动态档位接口：3个（待适配）
- 其他接口：4个（其中3个已完成，1个待适配）

---

## 二、接口列表

### 2.1 动态档位接口（3个，待适配）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 1 | aclmdlSetDynamicBatchSize | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 2 | aclmdlSetDynamicHWSize | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 3 | aclmdlSetInputDynamicDims | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

**说明**：
- OM2支持静态Shape和多档位模型（编译时固定）
- OM2不支持运行时动态档位设置（返回 ACL_ERROR_NOT_SUPPORTED）
- OM支持运行时动态档位设置（正常逻辑）

### 2.2 其他接口（4个，已完成3个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 4 | aclmdlCreateAndGetOpDesc | ✅ 已完成 | 正常路由判断 | ImplV2正常逻辑 | Impl正常逻辑 |
| 5 | aclmdlGetCurOutputDims | ✅ 已完成 | 正常路由判断 | ImplV2正常逻辑 | Impl正常逻辑 |
| 6 | aclmdlGetOpAttr | ✅ 已完成 | 正常路由判断 | ImplV2正常逻辑 | Impl正常逻辑 |
| 7 | aclRecoverAllHcclTasks | ⏳ 待适配 | 无需路由 | OM+OM2都调用 | OM正常逻辑 |

**说明**：
- aclmdlCreateAndGetOpDesc、aclmdlGetCurOutputDims、aclmdlGetOpAttr：已完成OM2适配
- aclRecoverAllHcclTasks：待适配，OM和OM2都需要调用

---

## 三、当前处理策略

### 3.1 动态档位接口（返回不支持）

**路由层实现**：
```cpp
aclError aclmdlSetDynamicBatchSize(uint32_t modelId, const char *inputName,
                                   uint64_t dynamicBatchSize) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Model = resource_manager_v2.IsOm2ModelById(modelId);

    if (isOm2Model) {
        return aclmdlSetDynamicBatchSizeImplV2(modelId, inputName, dynamicBatchSize);
    } else {
        return aclmdlSetDynamicBatchSizeImpl(modelId, inputName, dynamicBatchSize);
    }
}

// aclmdlSetDynamicHWSize、aclmdlSetInputDynamicDims同理
```

**OM2实现层（返回不支持）**：
```cpp
aclError aclmdlSetDynamicBatchSizeImplV2(uint32_t modelId, const char *inputName,
                                        uint64_t dynamicBatchSize) {
    GELOGE(ACL_ERROR_NOT_SUPPORTED,
           "[OM2] Dynamic batch setting not support for OM2 model (fixed at compile time).");
    return ACL_ERROR_NOT_SUPPORTED;
}

aclError aclmdlSetDynamicHWSizeImplV2(uint32_t modelId, const char *inputName,
                                     uint64_t dynamicHWWidth, uint64_t dynamicHWHeight) {
    GELOGE(ACL_ERROR_NOT_SUPPORTED,
           "[OM2] Dynamic HW setting not support for OM2 model (fixed at compile time).");
    return ACL_ERROR_NOT_SUPPORTED;
}

aclError aclmdlSetInputDynamicDimsImplV2(uint32_t modelId, const char *inputName,
                                        const aclmdlIODims *dims) {
    GELOGE(ACL_ERROR_NOT_SUPPORTED,
           "[OM2] Dynamic dims setting not support for OM2 model (fixed at compile time).");
    return ACL_ERROR_NOT_SUPPORTED;
}
```

### 3.2 aclRecoverAllHcclTasks（双路径调用）

```cpp
aclError aclRecoverAllHcclTasks() {
    // OM和OM2都需要调用（无需路由判断）
    aclError ret1 = aclRecoverAllHcclTasksImpl();    // OM路径
    aclError ret2 = aclRecoverAllHcclTasksImplV2();  // OM2路径

    // 两个路径都调用，任意一个失败则返回失败
    if (ret1 != ACL_SUCCESS) {
        return ret1;
    }
    if (ret2 != ACL_SUCCESS) {
        return ret2;
    }
    return ACL_SUCCESS;
}
```

---

## 四、总结

### 4.1 待适配接口统计

| 接口类别 | 待适配数量 | 处理策略 |
|---------|-----------|---------|
| **动态档位接口** | 3个 | ImplV2返回ACL_ERROR_NOT_SUPPORTED（编译时固定） |
| **其他接口** | 1个 | aclRecoverAllHcclTasks双路径调用 |
| **总计** | **4个** | - |

### 4.2 已完成接口统计

| 接口名称 | 实现位置 |
|---------|---------|
| aclmdlCreateAndGetOpDesc | aclmdlCreateAndGetOpDescImplV2（model_v2.cpp） |
| aclmdlGetCurOutputDims | aclmdlGetCurOutputDimsImplV2（model_v2.cpp） |
| aclmdlGetOpAttr | aclmdlGetOpAttrImplV2（model_v2.cpp） |

### 4.3 测试要点

**动态档位接口**：
- ✅ 路由判断准确性（OM/OM2模型区分）
- ✅ OM2场景返回不支持错误码（ACL_ERROR_NOT_SUPPORTED）
- ✅ OM场景正常执行动态档位设置逻辑

**其他接口**：
- ✅ aclRecoverAllHcclTasks双路径调用正确性（OM和OM2都调用）
- ✅ aclmdlCreateAndGetOpDesc、aclmdlGetCurOutputDims、aclmdlGetOpAttr功能正确性（已完成）
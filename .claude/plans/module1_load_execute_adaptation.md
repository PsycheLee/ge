# 加载执行类接口详细适配方案

## 一、模块概述

### 1.1 接口列表

加载执行类接口共16个，是OM2适配的核心接口，涉及模型生命周期管理。

**✅ 已完成适配的接口（16个）**

| 序号 | 接口名称 | OM2适配状态 | 路由方式 | 实现层 |
|-----|---------|-----------|---------|--------|
| 1 | aclmdlLoadFromFile | ✅ 已完成 | IsOm2ModelByPath(path) | aclmdlLoadFromFileImplV2 |
| 2 | aclmdlUnload | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlUnloadImplV2 |
| 3 | aclmdlExecute | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlExecuteImplV2 |
| 4 | aclmdlExecuteAsync | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlExecuteAsyncImplV2 |
| 5 | aclmdlGetDesc | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlGetDescImplV2 |
| 6 | aclmdlLoadFromFileWithMem | ✅ 已完成 | IsOm2ModelByPath(path) | aclmdlLoadFromFileWithMemImplV2 |
| 7 | aclmdlLoadFromMem | ✅ 已完成 | IsOm2ModelByData(data, size) | aclmdlLoadFromMemImplV2 |
| 8 | aclmdlLoadFromMemWithMem | ✅ 已完成 | IsOm2ModelByData(data, size) | aclmdlLoadFromMemWithMemImplV2 |
| 9 | aclmdlQuerySize | ✅ 已完成 | IsOm2ModelByPath(path) | aclmdlQuerySizeImplV2 |
| 10 | aclmdlQuerySizeFromMem | ✅ 已完成 | IsOm2ModelByData(data, size) | aclmdlQuerySizeFromMemImplV2 |
| 11 | aclmdlExecuteV2 | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlExecuteV2ImplV2 |
| 12 | aclmdlGetCurOutputDims | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlGetCurOutputDimsImplV2 |
| 13 | aclmdlGetOpAttr | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlGetOpAttrImplV2 |
| 14 | aclmdlGetDescFromFile | ✅ 已完成 | IsOm2ModelByPath(path) | aclmdlGetDescFromFileImplV2 |
| 15 | aclmdlGetDescFromMem | ✅ 已完成 | IsOm2ModelByData(data, size) | aclmdlGetDescFromMemImplV2 |
| 16 | aclmdlCreateAndGetOpDesc | ✅ 已完成 | IsOm2ModelById(modelId) | aclmdlCreateAndGetOpDescImplV2 |

**⏳ 待适配的Queue模式接口（3个）**

| 序号 | 接口名称 | OM2适配状态 | 路由方式 | 优先级 |
|-----|---------|-----------|---------|--------|
| 17 | aclmdlLoadFromFileWithQ | ⏳ 待适配 | IsOm2ModelByPath(path) | P2 |
| 18 | aclmdlLoadFromMemWithQ | ⏳ 待适配 | IsOm2ModelByData(data, size) | P2 |
| 19 | aclmdlLoadWithConfig | ⏳ 待适配 | IsOm2ModelByConfig(handle) | P2 |

**说明**：
- ✅ 已完成的16个接口：实现了完整的OM2路径适配，包括路由判断、ImplV2实现、Om2ModelExecutor调用
- ⏳ 待适配的3个接口：Queue模式接口，依赖Queue功能支持，优先级较低
- 所有已完成接口的适配代码位于 `api/acl/acl_model/model/model_v2.cpp`（OM2实现层）
- 路由判断实现位于 `api/acl/acl_model/model/model_router.cpp`（接口路由层）

---

## 二、已完成接口实现说明

### 2.1 核心实现文件位置

所有已完成接口的实现分布在以下文件：

- **acl接口实现层**：`api/acl/acl_model/model/model.cpp`（路由层）
  - 实现：aclmdlLoadFromFile、aclmdlUnload、aclmdlExecute、aclmdlExecuteAsync、aclmdlGetDesc等16个接口
  - 路由逻辑：接口函数内部调用 IsOm2ModelByPath/Data/ById 判断模型类型，分支调用Impl或ImplV2
  - 示例：aclmdlLoadFromFile 内部判断 isOm2Model，然后调用 Impl 或 ImplV2

- **OM实现层**：`api/acl/acl_model/model/model.cpp`（同文件）
  - 实现：aclmdlLoadFromFileImpl、aclmdlUnloadImpl、aclmdlExecuteImpl等Impl函数
  - OM逻辑：调用 ModelV2Executor、AclResourceManager 等OM组件

- **OM2实现层**：`api/acl/acl_model/model/model_v2.cpp`
  - 实现：aclmdlLoadFromFileImplV2、aclmdlUnloadImplV2、aclmdlExecuteImplV2等16个ImplV2函数
  - OM2逻辑：调用 Om2ModelExecutor、AclResourceManagerV2 等OM2专属组件

- **公共辅助函数**：`api/acl/acl_model/model/model_common.cpp`
  - 实现：IsOm2ModelByPath、IsOm2ModelByData、IsOm2ModelById、IsOm2BundleById
  - 路由判断：检查模型文件magic头标识（"OM2\0"）判断模型类型

### 2.2 路由判断逻辑示例

```cpp
aclError aclmdlLoadFromFile(const char *modelPath, uint32_t *modelId) {
    bool isOm2Model = false;
    aclError ret = IsOm2ModelByPath(modelPath, &isOm2Model);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    if (isOm2Model) {
        return aclmdlLoadFromFileImplV2(modelPath, modelId);  // OM2路径
    } else {
        return aclmdlLoadFromFileImpl(modelPath, modelId);    // OM路径
    }
}

aclError aclmdlUnload(uint32_t modelId) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Model = resource_manager_v2.IsOm2ModelById(modelId);

    if (isOm2Model) {
        return aclmdlUnloadImplV2(modelId);  // OM2路径
    } else {
        return aclmdlUnloadImpl(modelId);    // OM路径
    }
}
```

### 2.3 OM2实现层核心逻辑

**模型加载流程**（aclmdlLoadFromFileImplV2）：
1. 加载OM2模型数据（LoadOm2DataFromFile）
2. 获取默认加载参数（GetDefaultLoadArg）
3. 创建 Om2ModelExecutor 实例
4. 创建 RtSession 并获取 sessionId
5. 执行 executor->Load(model_data, load_arg, session_id)
6. 注册到 AclResourceManagerV2（AddOm2Executor）

**模型执行流程**（aclmdlExecuteImplV2）：
1. 从 AclResourceManagerV2 获取 executor
2. 转换 Dataset 到 Tensor（ConvertDatasetToTensors）
3. 调用 executor->Run（同步）或 executor->RunAsync（异步）

**模型卸载流程**（aclmdlUnloadImplV2）：
1. 检查模型是否存在（GetOm2Executor）
2. 删除执行器（DeleteOm2Executor，自动清理资源）

**模型描述获取**（aclmdlGetDescImplV2）：
1. 从 executor 获取 Om2TensorDesc 信息（GetModelDescInfo）
2. 填充 aclmdlDesc（PopulateAclmdlDescFromOm2TensorDescs）

---

## 三、Queue加载接口适配方案（当前策略）

### 3.1 当前处理策略

对于待适配的3个Queue接口，采用以下策略：

**路由层（acl接口实现层）**：正常进行路由判断，根据 isOm2Model 分支调用 Impl 或 ImplV2
**OM2实现层（ImplV2函数）**：在 ImplV2 函数内部返回 `ACL_ERROR_API_NOT_SUPPORT`
**OM实现层（Impl函数）**：正常实现Queue加载逻辑

**设计优势**：
- 保持路由层结构完整性，后续无需修改路由代码
- 只需修改OM2实现层的ImplV2函数即可支持Queue模式
- OM和OM2路径的分支逻辑在路由层统一处理

**路由实现示例（正常路由逻辑）**：
```cpp
aclError aclmdlLoadFromFileWithQ(const char *modelPath, uint32_t *modelId,
                                 uint32_t *queueId, uint32_t queueNum) {
    // 参数校验
    if (modelPath == nullptr || modelId == nullptr ||
        queueId == nullptr || queueNum == 0U) {
        GELOGE(ACL_ERROR_PARAM_INVALID, "[Check][Param] Invalid param.");
        return ACL_ERROR_PARAM_INVALID;
    }

    // 路由判断
    bool isOm2Model = false;
    aclError ret = IsOm2ModelByPath(modelPath, &isOm2Model);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    // 分支调用（保持结构完整）
    if (isOm2Model) {
        return aclmdlLoadFromFileWithQImplV2(modelPath, modelId, queueId, queueNum);  // OM2路径
    } else {
        return aclmdlLoadFromFileWithQImpl(modelPath, modelId, queueId, queueNum);    // OM路径
    }
}

aclError aclmdlLoadFromMemWithQ(const void *modelData, size_t modelSize,
                               uint32_t *modelId, uint32_t *queueId,
                               uint32_t queueNum) {
    bool isOm2Model = false;
    aclError ret = IsOm2ModelByData(modelData, modelSize, &isOm2Model);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    if (isOm2Model) {
        return aclmdlLoadFromMemWithQImplV2(modelData, modelSize, modelId, queueId, queueNum);
    } else {
        return aclmdlLoadFromMemWithQImpl(modelData, modelSize, modelId, queueId, queueNum);
    }
}

aclError aclmdlLoadWithConfig(aclmdlConfigHandle *handle, uint32_t *modelId) {
    bool isOm2Model = false;
    aclError ret = IsOm2ModelByConfig(handle, &isOm2Model);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    if (isOm2Model) {
        return aclmdlLoadWithConfigImplV2(handle, modelId);
    } else {
        return aclmdlLoadWithConfigImpl(handle, modelId);
    }
}
```

**OM2实现层（返回不支持）**：
```cpp
aclError aclmdlLoadFromFileWithQImplV2(const char *modelPath, uint32_t *modelId,
                                      uint32_t *queueId, uint32_t queueNum) {
    // OM2场景：Queue模式不支持
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] Queue mode not support for OM2 model, path=%s", modelPath);
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadFromMemWithQImplV2(const void *modelData, size_t modelSize,
                                     uint32_t *modelId, uint32_t *queueId,
                                     uint32_t queueNum) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] Queue mode not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlLoadWithConfigImplV2(aclmdlConfigHandle *handle, uint32_t *modelId) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] Config load not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}
```

### 3.2 待适配接口列表

| 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|---------|---------|-----------|----------|---------|
| aclmdlLoadFromFileWithQ | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| aclmdlLoadFromMemWithQ | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| aclmdlLoadWithConfig | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |


---

## 四、总结

### 4.1 已完成适配接口统计

| 接口类别 | 已完成数量 | 实现函数示例 |
|---------|-----------|-------------|
| **加载类** | 5个 | aclmdlLoadFromFileImplV2, aclmdlLoadFromFileWithMemImplV2, aclmdlLoadFromMemImplV2, aclmdlLoadFromMemWithMemImplV2 |
| **卸载类** | 1个 | aclmdlUnloadImplV2 |
| **执行类** | 3个 | aclmdlExecuteImplV2, aclmdlExecuteAsyncImplV2, aclmdlExecuteV2ImplV2 |
| **描述查询类** | 4个 | aclmdlGetDescImplV2, aclmdlGetDescFromFileImplV2, aclmdlGetDescFromMemImplV2, aclmdlGetCurOutputDimsImplV2 |
| **大小查询类** | 2个 | aclmdlQuerySizeImplV2, aclmdlQuerySizeFromMemImplV2 |
| **算子属性类** | 2个 | aclmdlGetOpAttrImplV2, aclmdlCreateAndGetOpDescImplV2 |
| **总计** | **16个** | model.cpp（路由层+OM实现）, model_v2.cpp（OM2实现）, model_common.cpp（公共函数） |

### 4.2 待适配接口处理策略

3个Queue接口当前采用"路由正常，ImplV2返回不支持"策略：
- aclmdlLoadFromFileWithQ：路由层正常分支，ImplV2返回 ACL_ERROR_API_NOT_SUPPORT
- aclmdlLoadFromMemWithQ：路由层正常分支，ImplV2返回 ACL_ERROR_API_NOT_SUPPORT
- aclmdlLoadWithConfig：路由层正常分支，ImplV2返回 ACL_ERROR_API_NOT_SUPPORT

后续支持Queue模式只需修改 model_v2.cpp 中的 ImplV2 函数实现。

### 4.3 测试要点

- ✅ 路由判断准确性（OM/OM2模型区分）
- ✅ OM2加载流程完整性（文件加载 → executor创建 → 资源注册）
- ✅ OM2卸载资源清理完整性（executor删除 → session清理）
- ✅ OM2执行流程正确性（Dataset转Tensor → Run/RunAsync）
- ✅ 模型描述获取正确性（Om2TensorDesc转换）
- ✅ QuerySize准确性（work_size/weight_size读取）
- ✅ Queue接口返回不支持错误码（ACL_ERROR_API_NOT_SUPPORT）
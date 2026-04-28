# acl_mdl 模块支持 OM2 需求设计方案细化汇总

## 零、接口适配状态汇总（总）

### 0.1 总体统计

| 模块类别 | 接口总数 | 已完成适配 | 待适配 | 处理策略 |
|---------|---------|-----------|--------|---------|
| **加载执行类** | 19个 | 16个 | 3个 | 已完成：正常路由+ImplV2实现<br/>待适配：路由正常+ImplV2返回不支持 |
| **AIPP接口** | 4个 | 0个 | 4个 | 路由正常+ImplV2返回不支持 |
| **Bundle接口** | 14个 | 0个 | 14个 | 路由正常+ImplV2返回不支持 |
| **动态档位接口** | 3个 | 0个 | 3个 | 路由正常+ImplV2返回不支持 |
| **其他接口** | 4个 | 3个 | 1个 | 已完成：正常实现<br/>待适配：双路径调用 |
| **总计** | **44个** | **19个** | **25个** | - |

**适配进度**：19/44接口已完成（43%）

### 0.2 统一路由架构

**架构设计**：
- **acl接口实现层**（model.cpp）：负责路由判断，在接口函数内部调用 IsOm2ModelByPath/Data/ById 判断模型类型，分支调用 Impl 或 ImplV2
- **OM实现层**（model.cpp同文件）：实现 Impl 函数，调用 ModelV2Executor、AclResourceManager 等OM组件
- **OM2实现层**（model_v2.cpp）：实现 ImplV2 函数，调用 Om2ModelExecutor、AclResourceManagerV2 等OM2专属组件
- **公共辅助函数**（model_common.cpp）：提供 IsOm2ModelByPath/Data/ById 等路由判断函数

**路由判断函数**：
- `IsOm2ModelByPath`：检查文件头magic "OM2\0"
- `IsOm2ModelById`：查询 AclResourceManagerV2 存储的 modelId
- `IsOm2BundleById`：查询 BundleManager 存储的 bundleId

**路由层设计原则**：
- 路由层保持结构完整，正常分支调用 Impl 或 ImplV2
- OM2实现层（ImplV2）负责返回不支持错误码
- OM实现层（Impl）正常实现功能逻辑
- 后续支持新功能只需修改 ImplV2 函数，无需修改路由层

---

## 一、关键类设计（分）

### 1.1 AclResourceManagerV2 类

#### 1.1.1 角色定义

- OM2专属资源管理器：仅管理OM2格式模型的 Om2ModelExecutor
- 解耦核心组件：实现OM2路径与GE图库完全解耦
- 路由判断提供者：提供 IsOm2ModelById/IsOm2BundleById 接口

#### 1.1.2 类定义

```cpp
// api/acl/acl_model/model/acl_resource_manager_v2.h

#ifndef ASCEND_ACL_RESOURCE_MANAGER_V2_H
#define ASCEND_ACL_RESOURCE_MANAGER_V2_H

#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <atomic>
#include "acl/acl_base.h"
#include "model_desc_internal.h"
#include "framework/runtime/om2_model_executor.h"

namespace acl {

class ACL_MDL_V2_API AclResourceManagerV2 {
public:
    ~AclResourceManagerV2();
    static AclResourceManagerV2 &GetInstance();

    // OM2 Executor管理
    void AddOm2Executor(uint32_t &modelId,
                        std::unique_ptr<gert::Om2ModelExecutor> &&executor,
                        const std::shared_ptr<gert::RtSession> &rtSession = nullptr);
    std::shared_ptr<gert::Om2ModelExecutor> GetOm2Executor(const uint32_t modelId);
    aclError DeleteOm2Executor(const uint32_t modelId);
    bool IsOm2ModelById(const uint32_t modelId) const;

    // Bundle管理
    void AddBundleSubmodelId(const uint32_t bundleId, uint32_t modelId);
    void DeleteBundleSubmodelId(const uint32_t bundleId, uint32_t modelId);
    aclError SetBundleInfo(const uint32_t bundleId, const BundleModelInfo &bundleInfos);
    aclError GetBundleInfo(const uint32_t bundleId, BundleModelInfo &bundleInfos);
    void DeleteBundleInfo(const uint32_t bundleId);
    bool IsBundleInnerId(const uint32_t modelId) const;
    bool IsOm2BundleById(const uint32_t bundleId) const;

    // RtSession管理
    std::shared_ptr<gert::RtSession> CreateRtSession();
    std::shared_ptr<gert::RtSession> GetRtSession(const uint64_t rtSessionId);

private:
    AclResourceManagerV2();

private:
    std::unordered_map<uint32_t, std::shared_ptr<gert::Om2ModelExecutor>> om2ExecutorMap_{{0U, nullptr}};
    std::atomic_uint32_t modelIdGenerator_{std::numeric_limits<uint32_t>::max() / 2U};
    std::unordered_map<uint32_t, BundleModelInfo> bundleInfos_;
    std::unordered_set<uint32_t> bundleInnerIds_;
    std::atomic_uint64_t sessionIdGenerator_{std::numeric_limits<uint64_t>::max() / 2U};
    std::map<uint64_t, std::shared_ptr<gert::RtSession>> rtSessionMap_;
    std::mutex mutex_;
};

} // namespace acl

#endif // ASCEND_ACL_RESOURCE_MANAGER_V2_H
```

#### 1.1.3 关键方法实现

**AddOm2Executor**：
```cpp
void AclResourceManagerV2::AddOm2Executor(uint32_t &modelId,
                                          std::unique_ptr<gert::Om2ModelExecutor> &&executor,
                                          const std::shared_ptr<gert::RtSession> &rtSession) {
    const std::lock_guard<std::mutex> locker(mutex_);
    ++modelIdGenerator_;
    modelId = modelIdGenerator_.load();
    om2ExecutorMap_[modelId] = std::move(executor);
    rtSessionMap_[modelId] = rtSession;
}
```

**GetOm2Executor**：
```cpp
std::shared_ptr<gert::Om2ModelExecutor> AclResourceManagerV2::GetOm2Executor(const uint32_t modelId) {
    const std::lock_guard<std::mutex> locker(mutex_);
    const auto iter = om2ExecutorMap_.find(modelId);
    if (iter == om2ExecutorMap_.end()) {
        return nullptr;
    }
    return iter->second;
}
```

**DeleteOm2Executor**：
```cpp
aclError AclResourceManagerV2::DeleteOm2Executor(const uint32_t modelId) {
    const std::lock_guard<std::mutex> locker(mutex_);
    const auto iter = om2ExecutorMap_.find(modelId);
    if (iter == om2ExecutorMap_.end()) {
        ACL_LOG_ERROR("model is not loaded, modelId is %u", modelId);
        return ACL_ERROR_GE_EXEC_MODEL_ID_INVALID;
    }
    (void)om2ExecutorMap_.erase(iter);

    const auto it = rtSessionMap_.find(modelId);
    if (it == rtSessionMap_.end()) {
        ACL_LOG_ERROR("model is not loaded, modelId is %u", modelId);
        return ACL_ERROR_GE_EXEC_MODEL_ID_INVALID;
    }
    (void)rtSessionMap_.erase(it);
    return ACL_SUCCESS;
}
```

**IsOm2ModelById**：
```cpp
bool AclResourceManagerV2::IsOm2ModelById(const uint32_t modelId) const {
    const std::lock_guard<std::mutex> locker(mutex_);
    return (modelId != 0U) && (om2ExecutorMap_.count(modelId) > 0U);
}
```

#### 1.1.4 与 AclResourceManager 差异对比

| 项目 | AclResourceManager | AclResourceManagerV2 |
|-----|--------------------|-----------------------|
| 适用路径 | OM模型 + OM2模型混合 | 仅OM2模型 |
| Executor存储 | ModelV2Executor + Om2ModelExecutor | 仅Om2ModelExecutor |
| Bundle信息 | BundleModelInfo（公共） | BundleModelInfo（公共） |
| Allocator管理 | ✅ 支持 | ❌ 不支持 |
| RuntimeV2环境变量 | ✅ 支持 | ❌ 不支持 |
| Stream/Device回调 | ✅ 支持 | ❌ 不支持 |
| 底层依赖 | graph, gert, ge_executor_shared, om2_executor | 仅om2_executor, c_sec, runtime |

#### 1.1.5 实现文件位置

```
api/acl/acl_model/model/
├── acl_resource_manager.h        # OM专属
├── acl_resource_manager.cpp      # OM实现
├── acl_resource_manager_v2.h     # OM2专属（新增）
├── acl_resource_manager_v2.cpp   # OM2实现（新增）
├── model_desc_internal.h         # 公共数据结构
```

### 1.2 Om2TensorDesc 类

#### 1.2.1 角色定义

- 轻量级张量描述类：仅存储基本属性（dataType, format, shape, name）
- 解耦替���方案：替代 ge::TensorDesc，实现OM2路径与GE图库解耦
- 简化设计：移除 GeShape、AttrHolder、originShape 等复杂逻辑

#### 1.2.2 类定义

```cpp
// api/acl/acl_model/types/om2_tensor_desc.h

#ifndef ACL_OM2_TENSOR_DESC_H
#define ACL_OM2_TENSOR_DESC_H

#include <vector>
#include <string>
#include <utility>
#include "acl/acl_base.h"

namespace acl {

class Om2TensorDesc {
public:
    Om2TensorDesc();
    ~Om2TensorDesc();

    // 属性设置接口
    void SetDataType(aclDataType dataType);
    void SetFormat(aclFormat format);
    void SetShape(const std::vector<int64_t> &dims);
    void SetName(const std::string &name);
    void SetShapeRange(const std::vector<std::pair<int64_t, int64_t>> &range);

    // 属性获取接口
    aclDataType GetDataType() const;
    aclFormat GetFormat() const;
    const std::vector<int64_t>& GetShape() const;
    const std::string& GetName() const;
    const std::vector<std::pair<int64_t, int64_t>>& GetShapeRange() const;

    // 计算接口
    size_t GetElementNum() const;
    size_t GetByteSize() const;

private:
    aclDataType dataType_;
    aclFormat format_;
    std::vector<int64_t> dims_;
    std::string name_;
    std::vector<std::pair<int64_t, int64_t>> shapeRange_;
};

} // namespace acl

#endif // ACL_OM2_TENSOR_DESC_H
```

#### 1.2.3 关键方法实现

**GetElementNum**：
```cpp
size_t Om2TensorDesc::GetElementNum() const {
    if (dims_.empty()) {
        return 0U;
    }
    size_t elementNum = 1U;
    for (const auto &dim : dims_) {
        if (dim < 0) {
            return 0U;  // 动态维度返回0
        }
        elementNum *= static_cast<size_t>(dim);
    }
    return elementNum;
}
```

**GetByteSize**：
```cpp
size_t Om2TensorDesc::GetByteSize() const {
    const size_t elementNum = GetElementNum();
    if (elementNum == 0U) {
        return 0U;
    }

    size_t dataSize = 0U;
    switch (dataType_) {
        case ACL_FLOAT:
        case ACL_INT32:
        case ACL_UINT32:
            dataSize = 4U;
            break;
        case ACL_FLOAT16:
        case ACL_INT16:
        case ACL_UINT16:
            dataSize = 2U;
            break;
        case ACL_INT8:
        case ACL_UINT8:
            dataSize = 1U;
            break;
        case ACL_INT64:
        case ACL_UINT64:
        case ACL_DOUBLE:
            dataSize = 8U;
            break;
        default:
            return 0U;
    }

    return elementNum * dataSize;
}
```

#### 1.2.4 与 ge::TensorDesc 差异对比

| 项目 | ge::TensorDesc | Om2TensorDesc |
|-----|----------------|---------------|
| Shape存储 | GeShape（依赖graph） | std::vector<int64_t> |
| 属性管理 | AttrHolder继承 | ❌ 不支持 |
| origin属性 | originShape/originFormat/originDataType | ❌ 不支持 |
| Proto支持 | 支持proto序列化 | ❌ 不支持 |
| 底层依赖 | graph, buffer, AttrHolder, proto | 仅acl_base.h |

#### 1.2.5 实现文件位置

```
api/acl/acl_model/types/
├── om2_tensor_desc.h     # OM2专属（新增）
├── om2_tensor_desc.cpp   # OM2实现（新增）
```

---

## 二、加载执行类接口适配（module1）

### 2.1 接口列表

**✅ 已完成适配的接口（16个）**：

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

**⏳ 待适配的Queue模式接口（3个）**：

| 序号 | 接口名称 | OM2适配状态 | 路由方式 | 处理策略 |
|-----|---------|-----------|---------|---------|
| 17 | aclmdlLoadFromFileWithQ | ⏳ 待适配 | IsOm2ModelByPath(path) | 路由正常，ImplV2返回不支持 |
| 18 | aclmdlLoadFromMemWithQ | ⏳ 待适配 | IsOm2ModelByData(data, size) | 路由正常，ImplV2返回不支持 |
| 19 | aclmdlLoadWithConfig | ⏳ 待适配 | IsOm2ModelByConfig(handle) | 路由正常，ImplV2返回不支持 |

### 2.2 核心实现文件位置

所有已完成接口的实现分布在以下文件：

- **acl接口实现层**：`api/acl/acl_model/model/model.cpp`（路由层）
  - 实现：aclmdlLoadFromFile、aclmdlUnload、aclmdlExecute 等16个接口
  - 路由逻辑：接口函数内部调用 IsOm2ModelByPath/Data/ById 判断模型类型，分支调用 Impl 或 ImplV2

- **OM实现层**：`api/acl/acl_model/model/model.cpp`（同文件）
  - 实现：aclmdlLoadFromFileImpl、aclmdlUnloadImpl、aclmdlExecuteImpl 等 Impl 函数
  - OM逻辑：调用 ModelV2Executor、AclResourceManager 等OM组件

- **OM2实现层**：`api/acl/acl_model/model/model_v2.cpp`
  - 实现：aclmdlLoadFromFileImplV2、aclmdlUnloadImplV2、aclmdlExecuteImplV2 等16个 ImplV2 函数
  - OM2逻辑：调用 Om2ModelExecutor、AclResourceManagerV2 等OM2专属组件

- **公共辅助函数**：`api/acl/acl_model/model/model_common.cpp`
  - 实现：IsOm2ModelByPath、IsOm2ModelByData、IsOm2ModelById、IsOm2BundleById
  - 路由判断：检查模型文件 magic 头标识（"OM2\0"）判断模型类型

### 2.3 路由判断逻辑示例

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

### 2.4 OM2实现层核心流程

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

### 2.5 待适配Queue接口处理策略

**当前处理策略**：

对于待适配的3个Queue接口，采用以下策略：

- **路由层（acl接口实现层）**：正常进行路由判断，根据 isOm2Model 分支调用 Impl 或 ImplV2
- **OM2实现层（ImplV2函数）**：在 ImplV2 函数内部返回 `ACL_ERROR_API_NOT_SUPPORT`
- **OM实现层（Impl函数）**：正常实现Queue加载逻辑

**设计优势**：
- 保持路由层结构完整性，后续无需修改路由代码
- 只需修改 OM2 实现层的 ImplV2 函数即可支持 Queue 模式
- OM 和 OM2 路径的分支逻辑在路由层统一处理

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

---

## 三、AIPP接口适配（module2）

### 3.1 接口列表

**⏳ 待适配接口（4个）**：

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 1 | aclmdlGetAippType | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 2 | aclmdlGetFirstAippInfo | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 3 | aclmdlSetInputAIPP | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 4 | aclmdlSetAIPPByInputIndex | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

### 3.2 OM与OM2的AIPP差异

| 项目 | OM格式 | OM2格式 | 差异说明 |
|-----|--------|---------|---------|
| **AIPP存储位置** | 模型结构内嵌 | model_meta.json | OM2将AIPP信息存储在元数据JSON中 |
| **AIPP类型** | 静态/动态 AIPP | 仅静态 AIPP | OM2暂不支持动态AIPP |
| **参数传递方式** | GeTensorDesc附加属性 | Om2TensorDesc独立字段 | 数据结构差异 |
| **配置时机** | 加载前配置 | 加载后配置 | OM2支持执行前配置AIPP参数 |
| **底层依赖** | graph::AippInfo | om2_executor内部 | OM2不依赖graph库 |

### 3.3 路由实现示例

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

## 四、Bundle接口适配（module3）

### 4.1 接口列表

**⏳ 待适配接口（14个）**：

Bundle接口共14个，分为三类：

#### 4.1.1 Bundle整体加载类（6个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 1 | aclmdlBundleLoadFromFile | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 2 | aclmdlBundleLoadFromMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 3 | aclmdlBundleInitFromFile | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 4 | aclmdlBundleInitFromMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 5 | aclmdlBundleQueryInfoFromFile | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 6 | aclmdlBundleQueryInfoFromMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

#### 4.1.2 Bundle子模型管理类（6个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 7 | aclmdlBundleUnload | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 8 | aclmdlBundleLoadModel | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 9 | aclmdlBundleUnloadModel | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 10 | aclmdlBundleGetWeightSize | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 11 | aclmdlBundleGetModelId | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 12 | aclmdlBundleGetModelName | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

#### 4.1.3 Bundle内存管理类（2个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 13 | aclmdlBundleLoadFromFileWithMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 14 | aclmdlBundleLoadFromMemWithMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

### 4.2 Bundle模型概念

Bundle模型是一种容器模型，包含多个子模型和共享权重。用户可以按需加载Bundle内的子模型，节省内存占用。

### 4.3 OM与OM2 Bundle差异

| 项目 | OM Bundle | OM2 Bundle |
|-----|----------|-----------|
| **Bundle格式** | 单文件（.om） | 单文件（.om2）或目录结构 |
| **子模型标识** | 子模型索引 | 子模型名称或索引 |
| **Bundle信息存储** | 模型结构内嵌 | bundle_meta.json |
| **共享权重管理** | BundleManager（graph库） | Om2BundleManager（独立实现） |
| **底层依赖** | graph, gert | om2_executor（轻量级） |

### 4.4 Bundle与普通模型的差异

| 项目 | 普通模型 | Bundle模型 |
|-----|---------|-----------|
| **结构** | 单个模型 | 容器 + 多个子模型 |
| **加载方式** | aclmdlLoadFromFile | aclmdlBundleLoadFromFile + aclmdlBundleLoadModel |
| **内存管理** | 模型独立内存 | Bundle共享权重 + 子模型独立内存 |
| **执行方式** | aclmdlExecute | aclmdlExecute（子模型ID） |
| **卸载方式** | aclmdlUnload | aclmdlBundleUnloadModel + aclmdlBundleUnload |

### 4.5 路由实现示例

```cpp
aclError aclmdlBundleLoadFromFile(const char *bundlePath, uint32_t *bundleId) {
    bool isOm2Bundle = false;
    aclError ret = IsOm2ModelByPath(bundlePath, &isOm2Bundle);
    if (ret != ACL_SUCCESS) {
        return ret;
    }

    if (isOm2Bundle) {
        return aclmdlBundleLoadFromFileImplV2(bundlePath, bundleId);
    } else {
        return aclmdlBundleLoadFromFileImpl(bundlePath, bundleId);
    }
}

aclError aclmdlBundleUnload(uint32_t bundleId) {
    auto &resource_manager_v2 = acl::AclResourceManagerV2::GetInstance();
    bool isOm2Bundle = resource_manager_v2.IsOm2BundleById(bundleId);

    if (isOm2Bundle) {
        return aclmdlBundleUnloadImplV2(bundleId);
    } else {
        return aclmdlBundleUnloadImpl(bundleId);
    }
}

// 其他Bundle接口同理...
```

**OM2实现层（返回不支持）**：
```cpp
aclError aclmdlBundleLoadFromFileImplV2(const char *bundlePath, uint32_t *bundleId) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] Bundle interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}

aclError aclmdlBundleUnloadImplV2(uint32_t bundleId) {
    GELOGE(ACL_ERROR_API_NOT_SUPPORT,
           "[OM2] Bundle interface not support for OM2 model.");
    return ACL_ERROR_API_NOT_SUPPORT;
}

// 所有其他Bundle接口ImplV2函数同理...
```

---

## 五、动态档位及其他接口适配（module4）

### 5.1 动态档位接口（待适配3个）

**接口列表**：

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 1 | aclmdlSetDynamicBatchSize | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 2 | aclmdlSetDynamicHWSize | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 3 | aclmdlSetInputDynamicDims | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

**处理策略**：
- OM2动态档位在编译时固定，不支持运行时动态设置
- 路由层：正常路由判断
- OM2实现层（ImplV2）：返回 ACL_ERROR_NOT_SUPPORTED（编译时固定）
- OM实现层（Impl）：正常实现动态档位设置逻辑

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

### 5.2 其他接口（已完成3个，待适配1个）

**已完成接口（3个）**：

| 序号 | 接口名称 | 当前状态 | 实现位置 |
|-----|---------|---------|---------|
| 1 | aclmdlCreateAndGetOpDesc | ✅ 已完成 | aclmdlCreateAndGetOpDescImplV2（model_v2.cpp） |
| 2 | aclmdlGetCurOutputDims | ✅ 已完成 | aclmdlGetCurOutputDimsImplV2（model_v2.cpp） |
| 3 | aclmdlGetOpAttr | ✅ 已完成 | aclmdlGetOpAttrImplV2（model_v2.cpp） |

**待适配接口（1个）**：

| 序号 | 接口名称 | 当前状态 | 处理策略 |
|-----|---------|---------|---------|
| 4 | aclRecoverAllHcclTasks | ⏳ 待适配 | 无需路由，OM和OM2都调用（双路径调用） |

**aclRecoverAllHcclTasks处理策略**（双路径调用）：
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


## 八、总结

### 8.1 核心设计思想

**解耦设计**：
- OM2路径完全不依赖graph库，使用轻量级 Om2TensorDesc 替代 ge::TensorDesc
- OM2专属资源管理器 AclResourceManagerV2 独立管理 Om2ModelExecutor
- 路由层统一处理分支逻辑，保持架构完整性

**分层架构**：
- acl接口实现层：负责路由判断
- OM实现层：调用 graph/gert 依赖库
- OM2实现层：调用 om2_executor 轻量级依赖

**扩展性设计**：
- 待适配接口采用"路由正常，ImplV2返回不支持"策略
- 后续支持新功能只需修改 ImplV2 函数，无需修改路由层
- 保持代码结构完整，降低维护成本

### 8.2 已完成工作

✅ 关键类设计：AclResourceManagerV2、Om2TensorDesc
✅ 16个加载执行接口完整适配
✅ 3个其他接口完整适配
✅ 统一路由架构设计
✅ 文件拆分方案设计

### 8.3 待完成工作

⏳ 3个Queue接口适配（当前返回不支持）
⏳ 4个AIPP接口适配（当前返回不支持）
⏳ 14个Bundle接口适配（当前返回不支持）
⏳ 3个动态档位接口适配（当前返回不支持）
⏳ 1个aclRecoverAllHcclTasks接口适配（双路径调用）

**适配进度**：19/44接口已完成（43%），待适配接口均已有明确的处理策略和实现方案。


### 遗留任务：
aclmdlCreateAndGetOpDesc方案设计，如何处理OM2模型的OpDesc？
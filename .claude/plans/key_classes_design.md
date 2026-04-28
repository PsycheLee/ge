# 关键类设计细化（最终版）

## 一、AclResourceManagerV2 类设计

### 1.1 设计背景与角色

**背景问题**：
- 当前 `AclResourceManager` 类混合管理 OM 和 OM2 两种模型执行器（ModelV2Executor + Om2ModelExecutor）
- AclResourceManager 依赖 GE 图相关库（graph, gert, ge_executor_shared）
- OM2 实现层（libacl_mdl_impl_v2.so）不应依赖 graph, gert 等图库

**AclResourceManagerV2 角色**：
- OM2 专属资源管理器：仅管理 OM2 格式模型的 Om2ModelExecutor
- 解耦核心组件：实现 OM2 路径与 GE 图库的完全解耦
- 路由判断提供者：提供 IsOm2ModelById/IsOm2BundleById 接口供路由层判断模型类型

**适用场景**：
- libacl_mdl_impl_v2.so 内部使用（OM2 实现层）
- aclmdl*ImplV2 函数调用（如 aclmdlLoadFromFileImplV2、aclmdlExecuteImplV2）
- OM2 Bundle 模型管理

### 1.2 接口设计

#### 1.2.1 类定义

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

// BundleModelInfo定义在model_desc_internal.h（公共文件）
// AclResourceManager和AclResourceManagerV2都使用同一个BundleModelInfo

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

    // Bundle管理（使用公共的BundleModelInfo）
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
    // OM2 Executor存储（model id 0为无效值）
    std::unordered_map<uint32_t, std::shared_ptr<gert::Om2ModelExecutor>> om2ExecutorMap_{{0U, nullptr}};
    std::atomic_uint32_t modelIdGenerator_{std::numeric_limits<uint32_t>::max() / 2U};

    // Bundle信息存储（使用公共的BundleModelInfo）
    std::unordered_map<uint32_t, BundleModelInfo> bundleInfos_;
    std::unordered_set<uint32_t> bundleInnerIds_;

    // RtSession存储
    std::atomic_uint64_t sessionIdGenerator_{std::numeric_limits<uint64_t>::max() / 2U};
    std::map<uint64_t, std::shared_ptr<gert::RtSession>> rtSessionMap_;

    std::mutex mutex_;
};

} // namespace acl

#endif // ASCEND_ACL_RESOURCE_MANAGER_V2_H
```

#### 1.2.2 接口分类

**Executor管理接口（4个）**：
- `AddOm2Executor`：添加 OM2 执行器并分配 modelId
- `GetOm2Executor`：根据 modelId 获取 OM2 执行器
- `DeleteOm2Executor`：删除 OM2 执行器和关联的 RtSession
- `IsOm2ModelById`：路由判断接口，判断 modelId 是否为 OM2 模型

**Bundle管理接口（7个）**：
- `AddBundleSubmodelId`：添加 Bundle 子模型 ID
- `DeleteBundleSubmodelId`：删除 Bundle 子模型 ID
- `SetBundleInfo`：设置 Bundle 信息
- `GetBundleInfo`：获取 Bundle 信息
- `DeleteBundleInfo`：删除 Bundle 信息
- `IsBundleInnerId`：判断 modelId 是否为 Bundle 内部子模型
- `IsOm2BundleById`：路由判断接口，判断 bundleId 是否为 OM2 Bundle

**RtSession管理接口（2个）**：
- `CreateRtSession`：创建 RtSession 并分配 sessionId
- `GetRtSession`：根据 sessionId 获取 RtSession

### 1.3 关键方法实现要点

#### 1.3.1 AddOm2Executor

```cpp
// api/acl/acl_model/model/acl_resource_manager_v2.cpp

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

**实现要点**：
- 线程安全：使用 lock_guard 保护 om2ExecutorMap_ 和 rtSessionMap_ 的并发访问
- modelId生成：从 modelIdGenerator_ 递增生成唯一 ID（初始值为 UINT32_MAX/2，避免与 OM modelId 冲突）
- Executor存储：使用 std::move 转移 executor 所有权到 om2ExecutorMap_
- RtSession关联：将 rtSession 与 modelId 关联存储到 rtSessionMap_

#### 1.3.2 GetOm2Executor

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

**实现要点**：
- 线程安全：使用 lock_guard 保护 om2ExecutorMap_ 的并发访问
- 空值处理：若 modelId 不存在，返回 nullptr（不抛异常）
- 返回值：返回 shared_ptr，允许多处共享 executor

#### 1.3.3 DeleteOm2Executor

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

**实现要点**：
- 线程安全：使用 lock_guard 保护并发删除
- 双重删除：同时删除 executorMap 和 rtSessionMap 中的记录
- 错误处理：若 modelId 不存在，记录错误日志并返回 ACL_ERROR_GE_EXEC_MODEL_ID_INVALID
- 返回值：成功返回 ACL_SUCCESS

#### 1.3.4 IsOm2ModelById（路由判断接口）

```cpp
bool AclResourceManagerV2::IsOm2ModelById(const uint32_t modelId) const {
    const std::lock_guard<std::mutex> locker(mutex_);
    // 判断modelId是否存在于om2ExecutorMap_中（且不为0）
    return (modelId != 0U) && (om2ExecutorMap_.count(modelId) > 0U);
}
```

**实现要点**：
- 线程安全：使用 lock_guard 保护并发读取
- 路由判断：检查 modelId 是否存在于 om2ExecutorMap_ 中
- 无效值处理：modelId 为 0（无效值）时返回 false
- 使用场景：libacl_mdl.so 路由层根据此接口判断是否调用 OM2 实现（aclmdl*ImplV2）

### 1.5 与 AclResourceManager 的差异对比

| 项目 | AclResourceManager | AclResourceManagerV2 |
|-----|--------------------|-----------------------|
| **适用路径** | OM模型 + OM2模型混合 | 仅OM2模型 |
| **Executor存储** | ModelV2Executor + Om2ModelExecutor | 仅Om2ModelExecutor |
| Bundle信息 | BundleModelInfo（公共） | BundleModelInfo（公共） |
| **Allocator管理** | ✅ 支持（默认+外部allocator） | ❌ 不支持（OM2路径不涉及） |
| **RuntimeV2环境变量** | ✅ 支持（enableRuntimeV2ForModel/SingleOp） | ❌ 不支持（OM2固定使用Om2Executor） |
| **Stream/Device回调** | ✅ 支持（HandleReleaseSourceByStream/Device） | ❌ 不支持（简化设计） |
| **底层依赖** | graph, gert, ge_executor_shared, om2_executor | 仅om2_executor, c_sec, runtime |
| 使用位置 | aclmdl*Impl函数中（OM路径） | aclmdl*ImplV2函数中（OM2路径） |

### 1.5 实现文件位置

```
api/acl/acl_model/model/
├── acl_resource_manager.h        # OM专属（libacl_mdl_impl.so）
├── acl_resource_manager.cpp      # OM实现（依赖graph, gert）
├── acl_resource_manager_v2.h     # OM2专属（新增，libacl_mdl_impl_v2.so）
├── acl_resource_manager_v2.cpp   # OM2实现（新增，仅依赖om2_executor）
├── model_desc_internal.h         # 公共数据结构（libacl_mdl_impl_v2.so）
│   └── BundleSubModelInfo定义
```

**编译依赖关系**：
- acl_resource_manager_v2.h/cpp：仅依赖 om2_executor（不依赖 graph, gert）
- acl_resource_manager.h/cpp：依赖 graph, gert, ge_executor_shared, om2_executor（混合依赖）

---

## 二、Om2TensorDesc 类设计

### 2.1 设计背景与角色

**背景问题**：
- aclmdlGetDesc 返回的 aclTensorDesc 内部使用 ge::TensorDesc
- ge::TensorDesc 依赖 GE 图库（graph, gert），包含复杂的 GeShape、AttrHolder 等设计
- OM2 实现层不应依赖 graph, gert 等图库

**Om2TensorDesc 角色**：
- 轻量级张量描述类：仅存储基本属性（dataType, format, shape, name）
- 解耦替代方案：替代 ge::TensorDesc，实现 OM2 路径与 GE 图库解耦
- 简化设计：移除 GeShape、AttrHolder、originShape 等复杂逻辑

**适用场景**：
- Om2ModelExecutor::GetModelDescInfo 接口参数（替代 ge::TensorDesc）
- aclmdlGetDesc OM2 实现中填充 aclTensorDesc
- libacl_mdl_impl_v2.so 内部使用（OM2 实现层）

### 2.2 接口设计

#### 2.2.1 类定义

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

#### 2.2.2 接口分类

**属性设置接口（5个）**：
- `SetDataType`：设置数据类型（ACL_FLOAT, ACL_INT32 等）
- `SetFormat`：设置格式（ACL_FORMAT_NCHW, ACL_FORMAT_ND 等）
- `SetShape`：设置维度信息（如 [batch, channel, height, width]）
- `SetName`：设置张量名称
- `SetShapeRange`：设置动态维度范围（动态 Shape 场景）

**属性获取接口（5个）**：
- `GetDataType`：获取数据类型
- `GetFormat`：获取格式
- `GetShape`：获取维度信息
- `GetName`：获取张量名称
- `GetShapeRange`：获取动态维度范围

**计算接口（2个）**：
- `GetElementNum`：计算张量元素数量
- `GetByteSize`：计算张量字节大小（考虑 dataType）

### 2.3 关键方法实现要点

#### 2.3.1 构造函数与析构函数

```cpp
// api/acl/acl_model/types/om2_tensor_desc.cpp

namespace acl {

Om2TensorDesc::Om2TensorDesc()
    : dataType_(ACL_DT_UNDEFINED),
      format_(ACL_FORMAT_UNDEFINED),
      dims_(),
      name_(),
      shapeRange_() {}

Om2TensorDesc::~Om2TensorDesc() = default;
```

**实现要点**：
- 成员初始化：dataType_ 初始化为 ACL_DT_UNDEFINED，format_ 初始化为 ACL_FORMAT_UNDEFINED
- 简化设计：使用默认析构函数，无需手动释放资源

#### 2.3.2 SetShape

```cpp
void Om2TensorDesc::SetShape(const std::vector<int64_t> &dims) {
    dims_ = dims;
}
```

**实现要点**：
- 直接赋值：std::vector 支持拷贝，直接赋值即可
- 无复杂逻辑：不涉及 GeShape 等复杂类型，直接存储维度向量

#### 2.3.3 GetElementNum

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

**实现要点**：
- 空维度处理：dims_ 为空时返回 0
- 动态维度处理：若某维度 < 0（动态维度），返回 0
- 计算逻辑：累乘所有维度值

#### 2.3.4 GetByteSize

```cpp
size_t Om2TensorDesc::GetByteSize() const {
    const size_t elementNum = GetElementNum();
    if (elementNum == 0U) {
        return 0U;
    }

    // 根据 dataType 计算每个元素的字节大小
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
            return 0U;  // 未定义类型返回0
    }

    return elementNum * dataSize;
}
```

**实现要点**：
- 元素数量获取：调用 GetElementNum() 计算元素数量
- dataType映射：根据 ACL dataType 定义计算每个元素的字节大小
- 错误处理：未定义 dataType 或动态维度返回 0

### 2.4 与 ge::TensorDesc 的差异对比

| 项目 | ge::TensorDesc（OM路径） | Om2TensorDesc（OM2路径） |
|-----|-------------------------|-------------------------|
| Shape存储 | GeShape（依赖graph，复杂Impl） | std::vector<int64_t>（简单） |
| 属性管理 | AttrHolder继承（支持attr存储） | ❌ 不支持（仅基本属性） |
| origin属性 | originShape/originFormat/originDataType | ❌ 不支持（简化设计） |
| ShapeRange | 支持valueRange/shapeRange/originShapeRange | 仅支持shapeRange |
| Proto支持 | 支持proto序列化 | ❌ 不支持（无proto依赖） |
| 底层依赖 | graph, buffer, AttrHolder, proto | 仅acl_base.h（无依赖） |
| 适用场景 | OM模型 | OM2模型 |

### 2.5 实现文件位置

```
api/acl/acl_model/types/
├── om2_tensor_desc.h     # OM2专属（新增，libacl_mdl_impl_v2.so）
├── om2_tensor_desc.cpp   # OM2实现（新增，仅依赖acl_base.h）
```

**编译依赖关系**：
- om2_tensor_desc.h/cpp：仅依赖 acl_base.h（不依赖 graph, gert）
- ge_tensor.h：依赖 graph, buffer, AttrHolder, proto（复杂依赖）

---

## 三、Om2ModelExecutor 接口修改

### 3.1 接口修改

```cpp
// inc/framework/runtime/om2_model_executor.h

#include "api/acl/acl_model/types/om2_tensor_desc.h"

ge::Status GetModelDescInfo(std::vector<acl::Om2TensorDesc> &input_desc,
                            std::vector<acl::Om2TensorDesc> &output_desc,
                            bool new_model_desc = false) const;
```

### 3.2 实现要点

```cpp
// runtime/om2/om2_model_executor.cpp

ge::Status Om2ModelExecutor::Impl::GetModelDescInfo(
    std::vector<acl::Om2TensorDesc> &input_desc,
    std::vector<acl::Om2TensorDesc> &output_desc,
    bool new_model_desc) const {

    // 直接从OM2模型解析Tensor信息
    std::vector<Om2TensorInfo> om2_input_infos;
    std::vector<Om2TensorInfo> om2_output_infos;
    ParseOm2ModelDescInfo(model_data_, om2_input_infos, om2_output_infos);

    // 直接填充Om2TensorDesc（无需转换）
    for (const auto &om2_info : om2_input_infos) {
        acl::Om2TensorDesc desc;
        desc.SetDataType(om2_info.data_type);
        desc.SetFormat(om2_info.format);
        desc.SetShape(om2_info.dims);
        desc.SetName(om2_info.name);
        desc.SetShapeRange(om2_info.shape_range);
        input_desc.push_back(desc);
    }

    // 输出同理
    for (const auto &om2_info : om2_output_infos) {
        acl::Om2TensorDesc desc;
        desc.SetDataType(om2_info.data_type);
        desc.SetFormat(om2_info.format);
        desc.SetShape(om2_info.dims);
        desc.SetName(om2_info.name);
        desc.SetShapeRange(om2_info.shape_range);
        output_desc.push_back(desc);
    }

    return ge::SUCCESS;
}
```

### 3.3 文件清单

```
inc/framework/runtime/
├── om2_model_executor.h          # 修改：GetModelDescInfo接口参数

runtime/om2/
├── om2_model_executor.cpp        # 修改：Impl实现
├── om2_model_parser.h            # 新增：OM2模型解析接口
├── om2_model_parser.cpp          # 新增：解析实现

api/acl/acl_model/types/
├── om2_tensor_desc.h             # 新增：Om2TensorDesc定义
├── om2_tensor_desc.cpp           # 新增：Om2TensorDesc实现
```

---

## 四、aclmdlGetDesc 接口实现

### 4.1 OM路径实现

```cpp
// api/acl/acl_model/model/model.cpp（原有逻辑不变）

aclError aclmdlGetDesc(aclmdlDesc *modelDesc, uint32_t modelId) {
    auto executor = AclResourceManager::GetInstance().GetExecutor(modelId);
    if (executor == nullptr) {
        return ACL_ERROR_GE_EXEC_MODEL_ID_INVALID;
    }

    std::vector<ge::TensorDesc> input_descs;
    std::vector<ge::TensorDesc> output_descs;
    executor->GetModelDescInfo(input_descs, output_descs);

    return PopulateAclmdlDescFromTensorDescs(modelDesc, input_descs, output_descs);
}
```

### 4.2 OM2路径实现

```cpp
// api/acl/acl_model/model/model_v2.cpp（新增）

aclError aclmdlGetDesc(aclmdlDesc *modelDesc, uint32_t modelId) {
    auto executor = AclResourceManagerV2::GetInstance().GetOm2Executor(modelId);
    if (executor == nullptr) {
        return ACL_ERROR_GE_EXEC_MODEL_ID_INVALID;
    }

    std::vector<acl::Om2TensorDesc> input_descs;
    std::vector<acl::Om2TensorDesc> output_descs;
    executor->GetModelDescInfo(input_descs, output_descs);

    return PopulateAclmdlDescFromOm2TensorDescs(modelDesc, input_descs, output_descs);
}
```

---

## 五、编译策略

### 5.1 libacl_mdl_impl_v2.so

```cmake
add_library(acl_mdl_impl_v2 SHARED
    model/acl_resource_manager_v2.cpp
    model/model_v2.cpp
    types/om2_tensor_desc.cpp
)

target_link_libraries(acl_mdl_impl_v2 PRIVATE
    om2_executor
    c_sec
    runtime
)
```

### 5.2 libacl_mdl_impl.so

```cmake
add_library(acl_mdl_impl SHARED
    model/acl_resource_manager.cpp
    model/model.cpp
)

target_link_libraries(acl_mdl_impl PRIVATE
    acl_mdl_impl_v2
    graph
    gert
    ge_executor_shared
    runtime
)
```

---

## 六、关键改动清单

| 改动项 | 文件位置 | 改动类型 |
|--------|---------|---------|
| AclResourceManagerV2 | model/acl_resource_manager_v2.h/cpp | 新增 |
| Om2TensorDesc | types/om2_tensor_desc.h/cpp | 新增 |
| Om2ModelExecutor::GetModelDescInfo | inc/framework/runtime/om2_model_executor.h | 修改 |
| OM2模型解析模块 | runtime/om2/om2_model_parser.h/cpp | 新增 |
| aclmdlGetDesc OM2实现 | model/model_v2.cpp | 新增 |

---

## 七、工作量估算

| 工作项 | 估算工作量 |
|--------|-----------|
| AclResourceManagerV2 | 0.5人天 |
| Om2TensorDesc | 0.8人天 |
| Om2ModelExecutor接口修改 | 0.3人天 |
| OM2模型解析模块 | 0.5人天 |
| aclmdlGetDesc OM2实现 | 0.2人天 |
| **合计** | **2.3人天** |
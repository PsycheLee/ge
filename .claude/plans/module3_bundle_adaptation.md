# Bundle 接口模块详细适配方案

## 一、模块概述

### 1.1 Bundle 模型概念

Bundle模型是一种容器模型，包含多个子模型和共享权重。用户可以按需加载Bundle内的子模型，节省内存占用。

### 1.2 Bundle 与普通模型的差异

| 项目 | 普通模型 | Bundle模型 |
|-----|---------|-----------|
| **结构** | 单个模型 | 容器 + 多个子模型 |
| **加载方式** | aclmdlLoadFromFile | aclmdlBundleLoadFromFile + aclmdlBundleLoadModel |
| **内存管理** | 模型独立内存 | Bundle共享权重 + 子模型独立内存 |
| **执行方式** | aclmdlExecute | aclmdlExecute（子模型ID） |
| **卸载方式** | aclmdlUnload | aclmdlBundleUnloadModel + aclmdlBundleUnload |

### 1.3 OM 与 OM2 Bundle 差异

| 项目 | OM Bundle | OM2 Bundle |
|-----|----------|-----------|
| **Bundle格式** | 单文件（.om） | 单文件（.om2）或目录结构 |
| **子模型标识** | 子模型索引 | 子模型名称或索引 |
| **Bundle信息存储** | 模型结构内嵌 | bundle_meta.json |
| **共享权重管理** | BundleManager（graph库） | Om2BundleManager（独立实现） |
| **底层依赖** | graph, gert | om2_executor（轻量级） |

---

## 二、接口列表

**⏳ 待适配接口（14个）**

Bundle接口共14个，分为三类：

### 2.1 Bundle整体加载类（6个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 1 | aclmdlBundleLoadFromFile | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 2 | aclmdlBundleLoadFromMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 3 | aclmdlBundleInitFromFile | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 4 | aclmdlBundleInitFromMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 5 | aclmdlBundleQueryInfoFromFile | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 6 | aclmdlBundleQueryInfoFromMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

### 2.2 Bundle子模型管理类（6个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 7 | aclmdlBundleUnload | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 8 | aclmdlBundleLoadModel | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 9 | aclmdlBundleUnloadModel | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 10 | aclmdlBundleGetWeightSize | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 11 | aclmdlBundleGetModelId | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 12 | aclmdlBundleGetModelName | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

### 2.3 Bundle内存管理类（2个）

| 序号 | 接口名称 | 当前状态 | 路由层处理 | OM2实现层 | OM实现层 |
|-----|---------|---------|-----------|----------|---------|
| 13 | aclmdlBundleLoadFromFileWithMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |
| 14 | aclmdlBundleLoadFromMemWithMem | ⏳ 待适配 | 正常路由判断 | ImplV2返回不支持 | Impl正常逻辑 |

---

## 三、当前处理策略

所有Bundle接口采用相同的处理策略：路由层正常判断，OM2实现层返回不支持。

### 3.1 路由实现示例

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

### 3.2 OM2实现层（返回不支持）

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

## 四、总结

### 4.1 待适配接口统计

| 接口类别 | 待适配数量 | 处理策略 |
|---------|-----------|---------|
| **Bundle整体加载类** | 6个 | ImplV2返回不支持 |
| **Bundle子模型管理类** | 6个 | ImplV2返回不支持 |
| **Bundle内存管理类** | 2个 | ImplV2返回不支持 |
| **总计** | **14个** | 路由层正常分支，ImplV2返回ACL_ERROR_API_NOT_SUPPORT |

### 4.2 测试要点

- ✅ 路由判断准确性（OM/OM2 Bundle区分）
- ✅ OM2场景返回不支持错误码（ACL_ERROR_API_NOT_SUPPORT）
- ✅ OM场景正常执行Bundle管理逻辑
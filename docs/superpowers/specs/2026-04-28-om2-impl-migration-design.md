# OM2 实现迁移设计方案

**日期**: 2026-04-28
**模块**: api/acl/acl_model
**目标**: 将已实现的 OM2 逻辑从 model.cpp 迁移到 model_v2.cpp，实现 OM 和 OM2 实现层解耦

---

## 一、背景与现状

### 1.1 当前架构问题

**代码混合**：model.cpp (3941行) 包含 OM 和 OM2 混合逻辑
**组织方式**：函数内分支模式（在 Impl 函数内部通过 if 判断 OM2）
**实现进度**：19/44 接口已完成 OM2 适配（43%）

**已实现的 OM2 逻辑分布**：
- 16 个接口在 model.cpp 的 Impl 函数中包含 OM2 分支
- OM2 辅助函数定义为 static 函数（如 Om2ModelLoadFromFileWithMem）
- AclResourceManager 混合管理 OM 和 OM2 资源

### 1.2 设计文档参考

- `business/acl_mdl模块支持OM2需求设计方案细化汇总.md`
- `business/acl_mdl模块支持OM2需求设计.md`

### 1.3 目标架构

将函数内分支模式转换为清晰的分层架构：

```
acl_model.cpp (路由层)
  ├─ 调用 IsOm2ModelByPath/Data/ById 判断
  ├─ if (isOm2) → xxxImplV2 (model_v2.cpp)
  └─ else       → xxxImpl (model.cpp)

model.cpp (OM 实现层)
  ├─ xxxImpl 函数仅实现 OM/RuntimeV2 逻辑
  └─ 移除所有 OM2 分支和辅助函数

model_v2.cpp (OM2 实现层)
  ├─ xxxImplV2 函数实现 OM2 逻辑
  ├─ OM2 辅助函数迁移到此文件
  └─ 使用 AclResourceManagerV2
```

---

## 二、设计方案

### 2.1 需要迁移的接口清单

**16 个已实现 OM2 逻辑的接口**：

| 序号 | 接口名称 | 当前位置 | 迁移模式 |
|-----|---------|---------|---------|
| 1 | aclmdlLoadFromFile | model.cpp:2503 | 模式A (IsOm2判断+独立分支) |
| 2 | aclmdlLoadFromFileWithMem | model.cpp:2541 | 模式A |
| 3 | aclmdlLoadFromMem | model.cpp:2574 | 模式A |
| 4 | aclmdlLoadFromMemWithMem | model.cpp:2839 | 模式A |
| 5 | aclmdlExecute | model.cpp:2920 | 模式B (GetOm2Executor判断) |
| 6 | aclmdlExecuteV2 | model.cpp:2941 | 模式B |
| 7 | aclmdlExecuteAsync | model.cpp:2989 | 模式B |
| 8 | aclmdlUnload | model.cpp:3012 | 特殊 (间接处理) |
| 9 | aclmdlGetDesc | model.cpp:1787 | 模式C (混合+公共逻辑) |
| 10 | aclmdlGetDescFromFile | model.cpp:2090 | 模式C |
| 11 | aclmdlGetDescFromMem | model.cpp:2122 | 模式C |
| 12 | aclmdlQuerySize | model.cpp:3050 | 模式A |
| 13 | aclmdlQuerySizeFromMem | model.cpp:3079 | 模式A |
| 14 | aclmdlGetCurOutputDims | model.cpp:3303 | 模式C |
| 15 | aclmdlGetOpAttr | 实施时定位分析 | 待分析 |
| 16 | aclmdlCreateAndGetOpDesc | 实施时定位分析 | 待分析 |

**说明**：序号 15-16 的接口需要在实施阶段通过代码分析定位其 OM2 逻辑位置。

### 2.2 三种迁移模式

**模式 A: IsOm2 判断 + 独立分支**（适用于加载类接口）

```cpp
// 迁移前 model.cpp
aclError aclmdlLoadFromFileImpl(...) {
    bool isSupportOm2 = false;
    ACL_REQUIRES_OK(gert::IsOm2Model(modelPath, isSupportOm2));

    if (isSupportOm2) {
        // OM2 分支（约10-20行）
        gert::Om2ModelLoadArg loadArgs;
        ConstructOm2ModelLoadArg(...);
        return Om2ModelLoadFromFileWithMem(...);
    }

    // OM 逻辑（继续原有处理）
    // ...
}

// 迁移后 model.cpp (清理)
aclError aclmdlLoadFromFileImpl(...) {
    // 仅保留 OM/RuntimeV2 逻辑
    bool isSupportRT2 = false;
    ACL_REQUIRES_OK(acl::IsSupportRuntimeV2WithModelPath(...));
    if (isSupportRT2) {
        return acl::RuntimeV2ModelLoadFromFileWithMem(...);
    }
    return acl::ModelLoadFromFileWithMem(...);
}

// 迁移后 model_v2.cpp (新建)
aclError aclmdlLoadFromFileImplV2(...) {
    gert::Om2ModelLoadArg loadArgs;
    ACL_REQUIRES_OK(ConstructOm2ModelLoadArg(...));
    return Om2ModelLoadFromFileWithMem(...);
}
```

**模式 B: GetOm2Executor 判断 + 条件分支**（适用于执行类接口）

```cpp
// 迁移前 model.cpp
aclError aclmdlExecuteImpl(...) {
    if (GetOm2Executor(modelId) != nullptr) {
        return acl::Om2ModelExecute(...);
    } else if (IsRuntimeV2 && GetExecutor != nullptr) {
        return RuntimeV2ModelExecute(...);
    } else {
        return ModelExecute(...);
    }
}

// 迁移后 model.cpp (清理)
aclError aclmdlExecuteImpl(...) {
    if (IsRuntimeV2 && GetExecutor != nullptr) {
        return RuntimeV2ModelExecute(...);
    }
    return ModelExecute(...);
}

// 迁移后 model_v2.cpp (新建)
aclError aclmdlExecuteImplV2(...) {
    return Om2ModelExecute(...);
}
```

**模式 C: GetOm2Executor 判断 + 混合处理**（适用于描述类接口）

```cpp
// 迁移前 model.cpp - 有大量公共逻辑
aclError aclmdlGetDescImpl(...) {
    auto om2Executor = GetOm2Executor(modelId);
    if (om2Executor != nullptr) {
        om2Executor->GetModelDescInfo(inputDesc, outputDesc);
    } else {
        executor.GetModelDescInfo(modelId, inputDesc, outputDesc);
    }

    // 公共处理逻辑（约100行）
    // OM 和 OM2 共用
}

// 迁移方案：提取公共辅助函数
aclError aclmdlGetDescImpl(...) {
    GeExecutor executor;
    executor.GetModelDescInfo(...);
    return FillModelDescFromTensorDescs(...);  // 公共函数
}

aclError aclmdlGetDescImplV2(...) {
    auto executor = AclResourceManagerV2::GetInstance().GetOm2Executor(modelId);
    executor->GetModelDescInfo(...);
    return FillModelDescFromTensorDescs(...);  // 公共函数
}
```

### 2.3 公共逻辑提取

**需要新建的公共辅助函数**（放在 model_common.cpp）：

| 函数名 | 功能 | 使用位置 |
|-------|------|---------|
| FillModelDescFromTensorDescs | 填充 aclmdlDesc | model.cpp + model_v2.cpp |
| ConvertDatasetToTensors | Dataset 转 Tensor | model.cpp + model_v2.cpp |

### 2.4 需要迁移的辅助函数

从 model.cpp 迁移到 model_v2.cpp：

| 函数名 | 当前位置 | 改名建议 |
|-------|---------|---------|
| Om2ModelLoadFromFileWithMem | model.cpp:475 | 保持命名或使用命名空间 |
| Om2ModelLoadFromMemWithMem | model.cpp:504, 510 | 合并为一个函数 |
| Om2ModelExecute | 需定位 | 保持命名 |
| ConstructOm2ModelLoadArg | 需定位 | 保持 static 或移到 model_common.cpp |
| UnloadModelInner OM2分支 | 需定位 | Om2ModelUnloadInner |

### 2.5 资源管理器切换

**目标**：
- OM 路径：使用 AclResourceManager（已存在）
- OM2 路径：使用 AclResourceManagerV2（已存在）

**切换点**：model_v2.cpp 中的 ImplV2 函数使用 V2 资源管理器

**清理**：AclResourceManager 移除 OM2 相关方法（GetOm2Executor/AddOm2Executor/DeleteOm2Executor）

---

## 三、实施步骤

### 3.1 阶段划分

**阶段一：准备工作**（0.5天）
- 补充 acl_model_impl_v2.h 导出声明
- 识别并提取公共辅助函数
- 清理 model_v2.cpp 中不必要的 stub

**阶段二：OM2 实现迁移**（2天）

**第一批：简单模式接口（8个）**
1. aclmdlLoadFromFile
2. aclmdlLoadFromFileWithMem
3. aclmdlLoadFromMem
4. aclmdlLoadFromMemWithMem
5. aclmdlExecute
6. aclmdlExecuteV2
7. aclmdlExecuteAsync
8. aclmdlUnload

**第二批：复杂模式接口（6个）**
9. aclmdlGetDesc
10. aclmdlGetDescFromFile
11. aclmdlGetDescFromMem
12. aclmdlQuerySize
13. aclmdlQuerySizeFromMem
14. aclmdlGetCurOutputDims

**第三批：待确认接口（2个）**
15. aclmdlGetOpAttr
16. aclmdlCreateAndGetOpDesc

**阶段三：路由层改造**（1天）
修改 acl_model.cpp 中 16 个接口的路由逻辑

**阶段四：model.cpp 清理**（0.5天）
- 移除所有 OM2 分支
- 移除 OM2 static 辅助函数
- 保留 OM 和 RuntimeV2 逻辑

**阶段五：验证测试**（1天）
- 编译验证
- 功能测试
- UT/ST 测试

### 3.2 工作量估算

| 任务 | 工作量 | 优先级 |
|-----|-------|-------|
| 准备工作 | 0.5 天 | 高 |
| 第一批简单接口迁移（8个） | 1.5 天 | 高 |
| 第二批复杂接口迁移（6个） | 2 天 | 高 |
| 第三批待确认接口（2个） | 0.5 天 | 中 |
| 路由层改造（16个） | 1 天 | 高 |
| model.cpp 清理 | 0.5 天 | 高 |
| 验证测试 | 1 天 | 高 |
| **总���** | **6.5 天** | - |

---

## 四、验证标准

### 4.1 功能验收

- ✅ 编译成功：三个 so 无编译错误、无符号冲突
- ✅ OM 模型执行：原有 OM 模型加载、执行、卸载流程正常
- ✅ OM2 模型执行：OM2 模型加载、执行、卸载流程正常
- ✅ 路由准确性：OM2 模型正确路由到 ImplV2，OM 模型路由到 Impl
- ✅ 符号导出：aclmdl*ImplV2 函数正确导出到 libacl_mdl_impl_v2.so

### 4.2 架构验收

- ✅ 解耦成功：model.cpp 不包含 OM2 分支逻辑（核心目标）
- ✅ 代码分离：OM2 实现逻辑完整迁移到 model_v2.cpp
- ✅ 资源隔离：AclResourceManager 不管理 OM2 资源，AclResourceManagerV2 独立管理
- ⚠️ **依赖分离（放宽）**：libacl_mdl_impl.so 可以依赖 om2_executor（不严格要求）
- ✅ 路由清晰：路由层统一处理分支，架构符合设计文档

### 4.3 代码质量验收

- ✅ 无重复代码：公共逻辑提取为辅助函数
- ✅ 命名规范：函数命名符合 Impl 和 ImplV2 后缀约定
- ✅ 日志完整：迁移的函数保留原有日志，增加 OM2 标识
- ✅ 错误处理：保持原有的 ACL_REQUIRES_OK 等错误检查

---

## 五、风险控制

### 5.1 风险识别

**风险 1：公共逻辑重复**
- 影响：维护成本增加
- 应对：提取公共辅助函数到 model_common.cpp
- 优先级：高

**风险 2：UnloadModelInner 逻辑复杂**
- 影响：卸载逻辑难以解耦
- 应对：分析并拆分为 OM 和 OM2 两个版本
- 优先级：高

**风险 3：路由层遗漏**
- 影响：OM2 模型无法正确路由
- 应对：逐个检查 acl_model.cpp 接口函数
- 优先级：高

**风险 4：资源管理器切换遗漏**
- 影响：运行时错误、资源泄漏
- 应对：grep 搜索所有 GetOm2Executor 调用点
- 优先级：中

### 5.2 回滚策略

**方案 A：代码回退**（推荐）
- 保留 model.cpp 原始备份（git commit）
- git reset 回退到迁移前版本
- 恢复时间：< 1 小时

---

## 六、测试计划

### 6.1 单元测试

使用 ge-dt-runner skill 运行现有 UT 用例：
- aclmdlLoadFromFile UT（OM 和 OM2）
- aclmdlExecute UT（OM 和 OM2）
- aclmdlGetDesc UT（描述信息正确性）
- aclmdlUnload UT（资源释放完整性）

### 6.2 系统测试

- OM 模型完整流程：加载 → 执行 → 卸载
- OM2 模型完整流程：加载 → 执行 → 卸载
- 混合场景：交叉加载 OM 和 OM2 模型

---

## 七、附录

### 7.1 文件组织结构

```
api/acl/acl_model/
├── model/
│   ├── acl_model.cpp          # 路由层（修改：添加路由判断）
│   ├── model.cpp              # OM 实现（清理：移除 OM2 分支）
│   ├── model_v2.cpp           # OM2 实现（充实：实现 ImplV2）
│   ├── model_common.cpp       # 公共路由判断（已实现）
│   ├── acl_resource_manager.h    # OM 资源管理
│   ├── acl_resource_manager_v2.h # OM2 资源管理（已存在）
│   ├── acl_model_impl.h       # OM 导出声明
│   └── acl_model_impl_v2.h    # OM2 导出声明（补充）
└── CMakeLists.txt             # 已配置（无需调整）
```

### 7.2 路由层改造示例

```cpp
// acl_model.cpp 中添加路由判断
aclError aclmdlLoadFromFile(const char *modelPath, uint32_t *modelId) {
    bool isOm2 = false;
    ACL_REQUIRES_OK(IsOm2ModelByPath(modelPath, &isOm2));

    if (isOm2) {
        return aclmdlLoadFromFileImplV2(modelPath, modelId);
    }
    return aclmdlLoadFromFileImpl(modelPath, modelId);
}
```
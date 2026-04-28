# GE Stream Task Dump接口设计文档（统一版）

## 1. 概述

### 1.1 文档目的

本文档旨在设计一个统一的Stream Task执行序列Dump接口，支持离线和在线两种场景，以解决多流Task执行序列可能导致的死锁问题。该接口通过获取GE内部创建的DavinciModel运行时对象的rtmodel句柄，生成包含Stream Task执行序列信息的JSON文件，供后续死锁检测工具进行分析。

### 1.2 背景

MT客户现场遇到多流并发场景，通信算子卡死问题，定位过程缓慢，客户易用性差，需要提供检测通信算子卡死能力。GE需要提供统一的JSON Dump接口，用于Dump Stream Task执行序列，支持离线和在线两种场景。

无论是离线OM模型还是在线构建的模型，GE内部都会创建DavinciModel运行时对象，该对象包含了模型执行所需的所有信息，包括Stream Task执行序列和rtmodel句柄。本接口设计旨在提供一种机制，通过统一的设计思路，分别支持ACL接口（离线场景）和Session接口（在线场景）调用，内部均获取DavinciModel的rtmodel，然后调用aclmdlRIDebugJsonPrint生成JSON文件。

### 1.3 范围

本接口设计主要包括以下内容：
- 离线模型加载与Dump接口
- 在线模型加载与Dump接口
- 统一的接口设计思路
- 接口内部实现机制
- 使用示例
- 注意事项

## 2. 模型加载与DavinciModel创建

### 2.1 离线模型加载与DavinciModel创建

离线OM模型加载过程中，GE内部会创建DavinciModel运行时对象，完整流程如下：

```
┌─────────────────────────────────────────────────────────┐
│                     开始加载OM模型                     │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│                 aclmdlLoadFromFile                    │
│  - 从文件读取OM模型数据                                 │
│  - 调用GE接口解析模型结构                               │
│  - 分配设备内存                                        │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               GE内部处理流程                            │
│  - 创建ComputeGraph对象                                │
│  - 解析模型结构和权重                                  │
│  - 优化计算图                                          │
│  - 分配Stream资源                                       │
│  - 生成Task执行序列                                    │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               创建DavinciModel对象                     │
│  - 封装优化后的计算图                                  │
│  - 保存Task执行序列                                    │
│  - 保存Stream分配信息                                  │
│  - 保存设备资源句柄                                    │
│  - 初始化rtmodel句柄                                   │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               模型加载完成                              │
│  - 返回模型ID供后续调用                                 │
│  - DavinciModel对象存储在ModelManager中                 │
└─────────────────────────────────────────────────────────┘
```

### 2.2 在线模型加载与DavinciModel创建

在线模型加载过程中，GE内部同样会创建DavinciModel运行时对象，完整流程如下：

```
┌─────────────────────────────────────────────────────────┐
│                     创建Session                        │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│                     添加Graph                           │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│                     编译Graph                           │
│  - 优化计算图                                          │
│  - 生成Task执行序列                                    │
│  - 创建GeRootModel对象                                  │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│                     加载Graph                           │
│  - 调用Session::LoadGraph                              │
│  - 获取GraphNode对象                                    │
│  - 从GraphNode获取GeRootModel                          │
│  - 调用Executor::LoadGraph                             │
│  - 创建DavinciModel对象                                │
│  - 分配Stream资源                                       │
│  - 加载权重数据                                        │
│  - 初始化rtmodel句柄                                   │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               GeRootModel对象使用                       │
│  - Stream Task执行序列已加载                           │
│  - 可通过Session接口执行推理                            │
│  - DavinciModel对象关联到GeRootModel                   │
└─────────────────────────────────────────────────────────┘
```

### 2.3 DavinciModel数据结构

DavinciModel是GE内部的核心运行时对象，包含以下关键信息：

| 字段名 | 类型 | 描述 |
|--------|------|------|
| model_id | uint32_t | 模型/图唯一标识 |
| session_id | uint64_t | 会话ID（在线场景） |
| rt_model_handle_ | rtModel_t | 运行时模型句柄 |
| task_list_ | std::vector<TaskInfoPtr> | Task执行序列 |
| stream_list_ | std::vector<rtStream_t> | Stream资源列表 |
| device_id_ | uint32_t | 设备ID |
| weight_ptr | void* | 权重内存指针 |
| weight_size | size_t | 权重内存大小 |

## 3. Stream Task Dump接口设计

### 3.1 离线场景ACL接口定义

```cpp
/**
 * @brief Dump Stream Task执行序列到JSON文件（离线场景）
 * @param modelId 模型ID
 * @param path 输出JSON文件路径
 * @param flags 控制Dump行为的标志位，预留扩展，当前设为0
 * @return ACL_SUCCESS表示成功，其他错误码表示失败
 */
aclerror aclmdlDumpDebugJSONPrint(uint32_t modelId, const char *path, uint32_t flags);
```

### 3.2 在线场景Session接口定义

```cpp
/**
 * @brief Dump Stream Task执行序列到JSON文件（在线场景）
 * @param graph_id 图ID
 * @param path 输出JSON文件路径
 * @param flags 控制Dump行为的标志位，预留扩展，当前设为0
 * @return SUCCESS表示成功，其他错误码表示失败
 */
Status Session::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags) const;
```

### 3.3 在线场景C接口定义

```cpp
/**
 * @brief Dump Stream Task执行序列到JSON文件（在线场景C接口）
 * @param session Session对象引用
 * @param graph_id 图ID
 * @param path 输出JSON文件路径
 * @param flags 控制Dump行为的标志位，预留扩展，当前设为0
 * @return SUCCESS表示成功，其他错误码表示失败
 */
ge::Status GeSessionDumpDebugJSONPrint(ge::Session &session, uint32_t graph_id, const char *path, uint32_t flags);
```

### 3.4 参数说明

| 参数名 | 类型 | 描述 | 取值范围 | 是否必填 | 场景 |
|--------|------|------|----------|----------|------|
| modelId | uint32_t | 模型ID | 有效的模型ID | 是 | 离线 |
| session | ge::Session& | Session对象引用 | 有效的Session对象 | 是 | 在线 |
| graph_id | uint32_t | 图ID | 有效的图ID | 是 | 在线 |
| path | const char* | 输出JSON文件路径 | 有效的文件路径 | 是 | 通用 |
| flags | uint32_t | 控制Dump行为的标志位 | 0 | 否 | 通用 |

### 3.5 返回值说明

#### 离线场景返回值

| 返回值 | 描述 |
|--------|------|
| ACL_SUCCESS | 成功 |
| ACL_ERROR_INVALID_PARAM | 参数无效 |
| ACL_ERROR_GE_EXEC_NOT_INIT | 执行器未初始化 |
| ACL_ERROR_GE_EXEC_MODEL_NOT_EXIST | 模型不存在 |
| ACL_ERROR_GE_EXEC_MEMORY_ALLOCATION | 内存分配失败 |
| ACL_ERROR_GE_EXEC_FILE_OPERATION | 文件操作失败 |

#### 在线场景返回值

| 返回值 | 描述 |
|--------|------|
| SUCCESS | 成功 |
| GE_CLI_GE_NOT_INITIALIZED | GE未初始化 |
| GE_GRAPH_NOT_EXIST | 图不存在 |
| GE_GRAPH_NOT_BUILT | 图未编译 |
| GE_GRAPH_NOT_LOADED | 图未加载 |
| GE_PARAM_INVALID | 参数无效 |
| GE_MEMORY_ALLOCATION | 内存分配失败 |
| GE_FILE_OPERATION | 文件操作失败 |

## 4. 接口内部实现机制

### 4.1 统一实现思路

无论是离线场景还是在线场景，Dump接口的核心实现思路都是：
1. 接收用户传入的标识（模型ID或图ID）
2. 根据标识获取对应的DavinciModel对象
3. 从DavinciModel对象中获取rtmodel句柄
4. 调用aclmdlRIDebugJsonPrint生成JSON文件
5. 返回执行结果

### 4.2 离线场景实现流程图

```
┌─────────────────────────────────────────────────────────┐
│                  aclmdlDumpDebugJSONPrint              │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               参数有效性检查                            │
│  - 检查modelId是否有效                                  │
│  - 检查path是否有效                                     │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取DavinciModel对象                      │
│  - 调用ModelManager::GetInstance().GetModel(modelId)    │
│  - 验证返回的DavinciModel指针                           │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取rtmodel句柄                           │
│  - 调用davinciModel->GetRtModelHandle()                 │
│  - 验证rtmodel句柄有效性                                │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               调用aclmdlRIDebugJsonPrint               │
│  - 传入rtmodel句柄                                      │
│  - 传入输出路径path                                     │
│  - 传入控制标志flags                                    │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               返回执行结果                              │
└─────────────────────────────────────────────────────────┘
```

### 4.3 在线场景实现流程图

```
┌─────────────────────────────────────────────────────────┐
│                  Session::DumpDebugJSONPrint           │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               参数有效性检查                            │
│  - 检查GE是否初始化                                     │
│  - 检查graph_id是否有效                                 │
│  - 检查path是否有效                                     │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取UserGraphsManager                     │
│  - 调用g_session_manager->GetUserGraphsManager(sessionId_)│
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               调用UserGraphsManager::DumpDebugJSONPrint │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取GraphNode对象                         │
│  - 根据graph_id获取对应的GraphNode                      │
│  - 检查图是否已加载                                     │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取GeRootModel对象                       │
│  - 从GraphNode中获取GeRootModel                         │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取DavinciModel对象                      │
│  - 从GeRootModel中获取关联的DavinciModel                │
│  - 验证返回的DavinciModel指针                           │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               获取rtmodel句柄                           │
│  - 调用davinciModel->GetRtModelHandle()                 │
│  - 验证rtmodel句柄有效性                                │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               调用aclmdlRIDebugJsonPrint               │
│  - 传入rtmodel句柄                                      │
│  - 传入输出路径path                                     │
│  - 传入控制标志flags                                    │
└─────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────┐
│               返回执行结果                              │
└─────────────────────────────────────────────────────────┘
```

### 4.4 关键实现代码

#### 离线场景实现

```cpp
aclerror aclmdlDumpDebugJSONPrint(uint32_t modelId, const char *path, uint32_t flags) {
    // 1. 参数有效性检查
    if (path == nullptr || strlen(path) == 0) {
        ACL_LOG_ERROR("Invalid path parameter");
        return ACL_ERROR_INVALID_PARAM;
    }
    
    // 2. 获取DavinciModel对象
    DavinciModel *model = ModelManager::GetInstance().GetModel(modelId);
    if (model == nullptr) {
        ACL_LOG_ERROR("Model %u not found", modelId);
        return ACL_ERROR_GE_EXEC_MODEL_NOT_EXIST;
    }
    
    // 3. 获取rtmodel句柄
    rtModel_t rtmodel = model->GetRtModelHandle();
    if (rtmodel == nullptr) {
        ACL_LOG_ERROR("Failed to get rtmodel from model %u", modelId);
        return ACL_ERROR_GE_EXEC_MEMORY_ALLOCATION;
    }
    
    // 4. 调用aclmdlRIDebugJsonPrint生成JSON文件
    aclerror ret = aclmdlRIDebugJsonPrint(rtmodel, path, flags);
    if (ret != ACL_SUCCESS) {
        ACL_LOG_ERROR("aclmdlRIDebugJsonPrint failed, ret=%d", ret);
        return ret;
    }
    
    ACL_LOG_INFO("Dump task sequence for model %u to %s success", modelId, path);
    return ACL_SUCCESS;
}
```

#### 在线场景实现（Session::DumpDebugJSONPrint）

```cpp
Status Session::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags) const {
    GELOGD("Dump debug JSON for graph, graph_id: %u, session_id: %u, path:%s .",
           graph_id, sessionId_, path);
    if (!IsGEInitialize()) {
        GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
        REPORT_INNER_ERR_MSG("E19999", "Dump failed because lack GEInitialize call before.");
        return FAILED;
    }

    // 参数有效性检查
    if (path == nullptr || strlen(path) == 0) {
        GELOGE(GE_PARAM_INVALID, "Invalid path parameter");
        REPORT_INNER_ERR_MSG("E19999", "Dump failed because of invalid path parameter.");
        return GE_PARAM_INVALID;
    }

    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Dump failed, session_id:%lu.", sessionId_);
    
    Status ret = user_graphs_manager->DumpDebugJSONPrint(graph_id, path, flags);
    GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED,
                           "Dump failed, error code:%u, session_id:%lu, graph_id:%u",
                           ret, sessionId_, graph_id);

    return ret;
}
```

#### 在线场景实现（UserGraphsManager::DumpDebugJSONPrint）

```cpp
Status UserGraphsManager::DumpDebugJSONPrint(const uint32_t user_graph_id, const char *path, uint32_t flags) {
    if (!EnableSliceSchedule()) {
        return inner_session_.DumpDebugJSONPrint(user_graph_id, path, flags);
    }
    
    UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
    GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
    
    return user_graph_control->DumpDebugJSONPrint(path, flags);
}
```

#### 在线场景实现（InnerSession::DumpDebugJSONPrint）

```cpp
Status InnerSession::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags) {
    GELOGI("[InnerSession] Dump debug JSON by graph_id=%u", graph_id);
    
    GraphNodePtr graph_node = nullptr;
    GE_ASSERT_SUCCESS(graph_manager_.GetGraphNode(graph_id, graph_node), "get graph failed, graph_id:%u.", graph_id);
    GE_ASSERT_NOTNULL(graph_node, "graph_node is nullptr, graph_id:%u.", graph_id);

    if (!graph_node->GetCompiledFlag()) {
        REPORT_INNER_ERR_MSG("E19999", "Graph must be compiled before dump, graph_id = %u", graph_id);
        GELOGE(GE_GRAPH_NOT_BUILT, "[Check][CompileFlag] Graph must be compiled before dump, graph_id = %u", graph_id);
        return GE_GRAPH_NOT_BUILT;
    }

    if (!graph_node->GetLoadFlag()) {
        REPORT_INNER_ERR_MSG("E19999", "Graph must be loaded before dump, graph_id = %u", graph_id);
        GELOGE(GE_GRAPH_NOT_LOADED, "[Check][LoadFlag] Graph must be loaded before dump, graph_id = %u", graph_id);
        return GE_GRAPH_NOT_LOADED;
    }

    GeRootModelPtr ge_root_model = graph_node->GetGeRootModel();
    GE_CHECK_NOTNULL(ge_root_model);
    
    // 获取DavinciModel对象
    DavinciModel *davinci_model = ge_root_model->GetDavinciModel();
    if (davinci_model == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get DavinciModel from graph %u", graph_id);
        REPORT_INNER_ERR_MSG("E19999", "Failed to get DavinciModel from graph %u", graph_id);
        return GE_MEMORY_ALLOCATION;
    }
    
    // 获取rtmodel句柄
    rtModel_t rtmodel = davinci_model->GetRtModelHandle();
    if (rtmodel == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get rtmodel from graph %u", graph_id);
        REPORT_INNER_ERR_MSG("E19999", "Failed to get rtmodel from graph %u", graph_id);
        return GE_MEMORY_ALLOCATION;
    }
    
    // 调用aclmdlRIDebugJsonPrint生成JSON文件
    aclerror ret = aclmdlRIDebugJsonPrint(rtmodel, path, flags);
    if (ret != ACL_SUCCESS) {
        GELOGE(ret, "aclmdlRIDebugJsonPrint failed, ret=%d", ret);
        REPORT_INNER_ERR_MSG("E19999", "aclmdlRIDebugJsonPrint failed, ret=%d", ret);
        return static_cast<Status>(ret);
    }
    
    GE_LOG_INFO("Dump task sequence for graph %u to %s success", graph_id, path);
    return SUCCESS;
}
```

## 5. 接口使用示例

### 5.1 离线场景使用示例

```cpp
// 初始化GE
aclerror ret = aclInit(nullptr);
if (ret != ACL_SUCCESS) {
    printf("aclInit failed: %d\n", ret);
    return -1;
}

// 加载离线OM模型
uint32_t modelId;
ret = aclmdlLoadFromFile("resnet50.om", &modelId);
if (ret != ACL_SUCCESS) {
    printf("Failed to load model: %d\n", ret);
    aclFinalize();
    return -1;
}

// Dump Stream Task执行序列到JSON文件
ret = aclmdlDumpDebugJSONPrint(modelId, "offline_task_sequence.json", 0);
if (ret != ACL_SUCCESS) {
    printf("Failed to dump task sequence: %d\n", ret);
    aclmdlUnload(modelId);
    aclFinalize();
    return -1;
}

// 使用模型进行推理
// ...

// 卸载模型
ret = aclmdlUnload(modelId);
if (ret != ACL_SUCCESS) {
    printf("Failed to unload model: %d\n", ret);
    aclFinalize();
    return -1;
}

// 最终化GE
ret = aclFinalize();
if (ret != ACL_SUCCESS) {
    printf("aclFinalize failed: %d\n", ret);
    return -1;
}

printf("Model inference completed successfully\n");
return 0;
```

### 5.2 在线场景使用示例

```cpp
// 初始化GE
ge::Status ret = ge::GEInitialize();
if (ret != ge::SUCCESS) {
    printf("GEInitialize failed: %u\n", ret);
    return -1;
}

// 创建Session
ge::Session session;
ret = ge::CreateSession(session);
if (ret != ge::SUCCESS) {
    printf("CreateSession failed: %u\n", ret);
    ge::GEFinalize();
    return -1;
}

// 添加Graph、编译Graph等步骤...
// ...

// 加载Graph
uint32_t graph_id = 1;
ret = session.LoadGraph(graph_id, {}, nullptr);
if (ret != ge::SUCCESS) {
    printf("LoadGraph failed: %u\n", ret);
    ge::DestroySession(session);
    ge::GEFinalize();
    return -1;
}

// Dump Stream Task执行序列到JSON文件
ret = session.DumpDebugJSONPrint(graph_id, "online_task_sequence.json", 0);
if (ret != ge::SUCCESS) {
    printf("DumpDebugJSONPrint failed: %u\n", ret);
    // 继续执行或处理错误
}

// 使用模型进行推理
// ...

// 卸载Graph
ret = session.UnloadGraph(graph_id);
if (ret != ge::SUCCESS) {
    printf("UnloadGraph failed: %u\n", ret);
    // 继续执行或处理错误
}

// 销毁Session
ret = ge::DestroySession(session);
if (ret != ge::SUCCESS) {
    printf("DestroySession failed: %u\n", ret);
}

// 最终化GE
ret = ge::GEFinalize();
if (ret != ge::SUCCESS) {
    printf("GEFinalize failed: %u\n", ret);
}

return 0;
```

## 6. 注意事项

1. **接口调用时机**：接口必须在模型/图加载完成后、卸载前调用
2. **性能影响**：Dump操作可能会对性能产生一定影响，建议仅在调试和测试环境中使用
3. **文件路径权限**：确保指定的输出路径具有可写权限
4. **内存消耗**：Dump详细信息时可能会消耗较多内存，建议根据实际需求选择合适的标志位
5. **版本兼容性**：接口设计考虑了向后兼容性，新增功能通过标志位扩展
6. **线程安全**：接口实现需要保证线程安全，支持多线程同时调用
7. **DavinciModel生命周期**：确保在Dump过程中DavinciModel对象不被销毁
8. **错误处理**：建议对接口返回值进行检查和处理，确保操作成功
9. **在线场景特有**：确保Session对象有效且未被销毁，确保Graph已编译且已加载
10. **离线场景特有**：确保模型ID有效且模型已加载

## 7. 总结

本接口设计提供了一种统一的机制，通过ACL接口（离线场景）和Session接口（在线场景）Dump Stream Task执行序列到JSON文件，为解决多流Task执行序列死锁问题提供了有力的支持。

无论离线还是在线场景，接口内部均通过以下核心流程实现：
1. 接收用户传入的标识（模型ID或图ID）
2. 根据标识获取对应的DavinciModel对象
3. 调用DavinciModel的GetRtModelHandle()方法获取rtmodel句柄
4. 调用aclmdlRIDebugJsonPrint生成JSON文件

该设计符合GE的模型管理机制，能够安全、高效地获取Task执行序列信息，为后续的死锁检测工具提供分析数据。
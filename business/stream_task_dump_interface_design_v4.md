# GE Stream Task Dump接口设计文档（统一版V4）

## 1. 概述

### 1.1 文档目的

本文档旨在设计一个统一的Stream Task执行序列Dump接口，支持两种核心能力：1）在GE DUMPGraph时自动调用aclmdlRIDebugJsonPrint生成JSON；2）在线场景提供Session接口支持生成Json。该接口通过获取GE内部创建的DavinciModel运行时对象的rtmodel句柄，生成包含Stream Task执行序列信息的JSON文件，供后续死锁检测工具进行分析。

### 1.2 背景

MT客户现场遇到多流并发场景，通信算子卡死问题，定位过程缓慢，客户易用性差，需要提供检测通信算子卡死能力。GE需要提供统一的JSON Dump接口，用于Dump Stream Task执行序列，支持在线场景和GE内部DUMPGraph流程。

在线构建的模型在GE内部会创建DavinciModel运行时对象，该对象包含了模型执行所需的所有信息，包括Stream Task执行序列和rtmodel句柄。本接口设计旨在提供两种机制：1）在GE DUMPGraph时自动生成JSON；2）提供Session接口供用户显式调用生成JSON。两种机制内部均获取DavinciModel的rtmodel，然后调用aclmdlRIDebugJsonPrint生成JSON文件。

### 1.3 范围

本接口设计主要包括以下内容：
- 在线场景Session接口定义
- GE DUMPGraph时自动生成JSON机制
- 统一的接口设计思路
- 接口内部实现机制
- 使用示例
- 注意事项

## 2. 模型加载与DavinciModel创建

### 2.1 在线模型加载与DavinciModel创建时序图

```mermaid
sequenceDiagram
    participant User as 用户应用
    participant Session as Session接口
    participant UserGraphsManager as UserGraphsManager
    participant GraphManager as GraphManager
    participant Executor as Executor
    
    User->>Session: CreateSession(session)
    User->>Session: AddGraph(graph_id, graph)
    User->>Session: CompileGraph(graph_id, inputs)
    Session->>GraphManager: 创建并优化ComputeGraph
    GraphManager->>GraphManager: 创建GeRootModel对象
    GraphManager->>GraphManager: 保存优化后的计算图到GeRootModel
    GraphManager->>GraphManager: 保存Task执行序列到GeRootModel
    GraphManager->>GraphManager: 创建GraphNode并关联GeRootModel
    GraphManager-->>Session: 返回编译结果
    
    User->>Session: LoadGraph(graph_id, options, stream)
    Session->>UserGraphsManager: 获取UserGraphsManager
    UserGraphsManager->>GraphManager: 获取GraphNode及关联的GeRootModel
    GraphManager-->>UserGraphsManager: 返回GraphNode及GeRootModel
    UserGraphsManager->>Executor: 调用LoadGraph
    Executor->>Executor: 创建DavinciModel对象
    Executor->>Executor: 分配Stream资源
    Executor->>Executor: 加载权重数据
    Executor->>Executor: 初始化rtmodel句柄 (rt_model_handle_)
    Executor->>Executor: 关联DavinciModel到GeRootModel
    Executor-->>UserGraphsManager: 返回加载结果
    UserGraphsManager-->>Session: 返回加载结果
    Session-->>User: 返回加载结果
    User->>Session: DumpDebugJSONPrint(graph_id, path)  # 显式调用
    Session->>UserGraphsManager: 调用DumpDebugJSONPrint
    UserGraphsManager->>Executor: 获取DavinciModel
    Executor->>Executor: 从DavinciModel获取rtmodel句柄
    Executor->>ACLRT: aclmdlRIDebugJsonPrint(rtmodel, path)
    ACLRT-->>Executor: 返回JSON生成结果
    Executor-->>UserGraphsManager: 返回执行结果
    UserGraphsManager-->>Session: 返回执行结果
    Session-->>User: 返回执行结果
```

### 2.2 DavinciModel数据结构

DavinciModel是GE内部的核心运行时对象，包含以下关键信息：

| 字段名 | 类型 | 描述 |
|--------|------|------|
| model_id | uint32_t | 模型/图唯一标识 |
| session_id | uint64_t | 会话ID |
| rt_model_handle_ | rtModel_t | 运行时模型句柄（核心字段，用于调用aclmdlRIDebugJsonPrint） |
| task_list_ | std::vector<TaskInfoPtr> | Task执行序列 |
| stream_list_ | std::vector<rtStream_t> | Stream资源列表 |
| device_id_ | uint32_t | 设备ID |
| weight_ptr | void* | 权重内存指针 |
| weight_size | size_t | 权重内存大小 |

## 3. Stream Task Dump接口设计

### 3.1 在线场景Session接口定义

```cpp
/**
 * @brief Dump Stream Task执行序列到JSON文件并返回JSON字符串（在线场景）
 * @param graph_id 图ID
 * @param path 输出JSON文件路径（可为nullptr，此时仅生成临时文件并返回字符串）
 * @param flags 控制Dump行为的标志位，预留扩展，当前设为0
 * @param json_result 输出参数，用于保存JSON字符串结果（必须有效）
 * @return SUCCESS表示成功，其他错误码表示失败
 * @note 内部实现：先调用aclmdlRIDebugJsonPrint生成文件，再读取文件内容返回字符串
 */
Status Session::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags, std::string *json_result) const;
```

### 3.2 在线场景C接口定义

```cpp
/**
 * @brief Dump Stream Task执行序列到JSON文件并返回JSON字符串（在线场景C接口）
 * @param session Session对象引用
 * @param graph_id 图ID
 * @param path 输出JSON文件路径（可为nullptr，此时仅生成临时文件并返回字符串）
 * @param flags 控制Dump行为的标志位，预留扩展，当前设为0
 * @param json_result 输出参数，用于保存JSON字符串结果（必须有效）
 * @param json_result_len 输入参数，json_result的最大长度；输出参数，实际JSON字符串长度
 * @return SUCCESS表示成功，其他错误码表示失败
 * @note 内部实现：先调用aclmdlRIDebugJsonPrint生成文件，再读取文件内容返回字符串
 */
ge::Status GeSessionDumpDebugJSONPrint(ge::Session &session, uint32_t graph_id, const char *path, uint32_t flags, char *json_result, size_t *json_result_len);
```

### 3.3 参数说明

| 参数名 | 类型 | 描述 | 取值范围 | 是否必填 | 场景 |
|--------|------|------|----------|----------|------|
| session | ge::Session& | Session对象引用 | 有效的Session对象 | 是 | 在线 |
| graph_id | uint32_t | 图ID | 有效的图ID | 是 | 在线 |
| path | const char* | 输出JSON文件路径 | 有效的文件路径或nullptr | 否 | 通用 |
| flags | uint32_t | 控制Dump行为的标志位 | 0 | 否 | 通用 |
| json_result | std::string* / char* | 输出参数，用于保存JSON字符串结果 | 有效的内存地址 | 是 | 通用 |
| json_result_len | size_t* | 输入：json_result的最大长度；输出：实际JSON字符串长度 | 有效的size_t指针 | 是（仅C接口需要） | 在线 |

**说明**：
1. json_result参数必须有效，接口总是会返回JSON字符串
2. path参数可为nullptr，此时内部会生成临时文件，读取内容后删除
3. 若指定path参数，接口会同时生成JSON文件并返回字符串内容

### 3.4 返回值说明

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

本接口设计支持三种核心能力，三种能力的实现逻辑一致，都是获取DavinciModel的rtmodel句柄，然后调用aclmdlRIDebugJsonPrint生成JSON：

#### 1. GE DUMP_DEBUG_JSON宏自动生成JSON机制
通过GE_DUMP_DEBUG_JSON宏实现，受环境变量控制，适用于所有场景（在线/离线）：

**宏定义**：在`inc/graph_metadef/graph/utils/graph_utils.h`中定义
```cpp
#define GE_DUMP_DEBUG_JSON(davinci_model, suffix)                                                                     \
  do {                                                                                                                 
    ge::GraphUtils::DumpDebugJSON((davinci_model), (suffix));                                                         
  } while (false)
```

**实现位置**：`graph_metadef/graph/utils/graph_utils.cc`中的`DumpDebugJSON`方法

**触发条件**：
- 环境变量DUMP_GE_GRAPH设置为非0值
- 环境变量DUMP_GRAPH_LEVEL控制Dump哪些阶段
- 环境变量DUMP_GRAPH_PATH控制输出路径

**调用时机**：
- 在线场景：`ModelManager::LoadModelOnline`方法中，模型加载完成后调用
- 离线场景：`ModelManager::LoadModelOffline`方法中，模型加载完成后调用

#### 2. GE DUMPGraph时自动生成JSON机制
在GE编译加载流程中，当调用DUMPGraph时，会在Load Graph之后自动调用aclmdlRIDebugJsonPrint接口生成JSON信息。具体实现位置和流程：

**实现位置**：`compiler/graph/manager/graph_manager.cc`中的`InnerLoadGraph`方法，在模型加载完成后调用。

**具体流程**：
1. 用户调用Session::LoadGraph加载模型
2. GE内部创建并优化ComputeGraph，创建DavinciModel对象
3. 在`InnerLoadGraph`方法中，调用`executor_->LoadGraph`完成模型加载
4. 模型加载成功后，自动调用DumpDebugJSONPrint接口
5. 从DavinciModel对象中获取rtmodel句柄
6. 调用aclmdlRIDebugJsonPrint生成JSON文件并保存到DUMPGraph指定的目录

#### 3. 在线场景Session接口调用机制
在线场景下，提供Session接口供用户显式调用，总是会返回JSON字符串，同时可选择生成JSON文件：
1. 用户调用Session::DumpDebugJSONPrint接口，传入图ID、可选的路径和必填的JSON结果参数
2. 根据图ID获取对应的DavinciModel对象
3. 从DavinciModel对象中获取rtmodel句柄
4. 调用aclmdlRIDebugJsonPrint生成JSON文件（若指定路径则生成到该路径，否则生成临时文件）
5. 读取JSON文件内容并保存到json_result参数
6. 若使用了临时文件，则删除该临时文件
7. 返回执行结果

### 4.2 在线场景Dump执行时序图

```mermaid
sequenceDiagram
    participant User as 用户应用
    participant Session as Session::DumpDebugJSONPrint
    participant UserGraphsManager as UserGraphsManager
    participant InnerSession as InnerSession
    participant GraphManager as GraphManager
    participant ACLRT as aclmdlRIDebugJsonPrint
    
    User->>Session: session.DumpDebugJSONPrint(graph_id, path, flags)
    Session->>Session: 参数有效性检查
    Session->>Session: 检查GE是否初始化
    Session->>UserGraphsManager: g_session_manager->GetUserGraphsManager(sessionId_)
    UserGraphsManager->>InnerSession: inner_session_.DumpDebugJSONPrint(graph_id, path, flags)
    InnerSession->>GraphManager: graph_manager_.GetGraphNode(graph_id, graph_node)
    GraphManager-->>InnerSession: 返回GraphNode指针
    InnerSession->>InnerSession: 检查图是否已编译和加载
    InnerSession->>InnerSession: 从GraphNode获取GeRootModel
    InnerSession->>InnerSession: 从GeRootModel获取DavinciModel
    InnerSession->>InnerSession: 从DavinciModel获取rtmodel句柄
    InnerSession->>ACLRT: aclmdlRIDebugJsonPrint(rtmodel, path, flags)
    ACLRT-->>InnerSession: 返回JSON生成结果
    InnerSession-->>UserGraphsManager: 返回执行结果
    UserGraphsManager-->>Session: 返回执行结果
    Session-->>User: 返回执行结果
```

### 4.3 GE DUMPGraph时自动生成JSON时序图

```mermaid
sequenceDiagram
    participant User as 用户应用
    participant Session as Session::LoadGraph
    participant UserGraphsManager as UserGraphsManager
    participant GraphManager as GraphManager
    participant Executor as Executor
    participant ACLRT as aclmdlRIDebugJsonPrint
    
    User->>Session: session.LoadGraph(graph_id, options, stream)
    Session->>UserGraphsManager: 获取UserGraphsManager
    UserGraphsManager->>GraphManager: 调用LoadGraph
    GraphManager->>GraphManager: 检查模型和参数
    GraphManager->>Executor: 调用executor_->LoadGraph
    Executor->>Executor: 创建DavinciModel并初始化rtmodel
    Executor-->>GraphManager: 返回加载结果
    GraphManager->>GraphManager: 调用DumpDebugJSONPrint（自动）
    GraphManager->>GraphManager: 从GeRootModel获取DavinciModel
    GraphManager->>GraphManager: 从DavinciModel获取rtmodel句柄
    GraphManager->>ACLRT: aclmdlRIDebugJsonPrint(rtmodel, dump_path, flags)
    ACLRT-->>GraphManager: 返回JSON生成结果
    GraphManager-->>UserGraphsManager: 返回加载结果
    UserGraphsManager-->>Session: 返回加载结果
    Session-->>User: 返回加载结果
```

### 4.4 关键实现代码

#### 在线场景实现（Session::DumpDebugJSONPrint）

```cpp
Status Session::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags, std::string *json_result) const {
    GELOGD("Dump debug JSON for graph, graph_id: %u, session_id: %u, path:%s .",
           graph_id, sessionId_, path ? path : "nullptr");
    if (!IsGEInitialize()) {
        GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
        REPORT_INNER_ERR_MSG("E19999", "Dump failed because lack GEInitialize call before.");
        return FAILED;
    }

    // 参数有效性检查：json_result必须有效
    if (json_result == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result is nullptr");
        REPORT_INNER_ERR_MSG("E19999", "Dump failed because json_result is nullptr.");
        return GE_PARAM_INVALID;
    }

    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Dump failed, session_id:%lu.", sessionId_);
    
    Status ret = user_graphs_manager->DumpDebugJSONPrint(graph_id, path, flags, json_result);
    GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED,
                           "Dump failed, error code:%u, session_id:%lu, graph_id:%u",
                           ret, sessionId_, graph_id);

    return ret;
}

#### 在线场景实现（UserGraphsManager::DumpDebugJSONPrint）

```cpp
Status UserGraphsManager::DumpDebugJSONPrint(const uint32_t user_graph_id, const char *path, uint32_t flags, std::string *json_result) {
    if (!EnableSliceSchedule()) {
        return inner_session_.DumpDebugJSONPrint(user_graph_id, path, flags, json_result);
    }
    
    UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
    GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
    
    return user_graph_control->DumpDebugJSONPrint(path, flags, json_result);
}

#### 在线场景C接口实现（GeSessionDumpDebugJSONPrint）

```cpp
graphStatus GeSessionDumpDebugJSONPrint(ge::Session &session, uint32_t graph_id, const char *path, uint32_t flags, char *json_result, size_t *json_result_len) {
    // 参数有效性检查：json_result和json_result_len必须有效
    if (json_result == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result is nullptr");
        REPORT_INNER_ERR_MSG("E19999", "Dump failed because json_result is nullptr.");
        return GE_PARAM_INVALID;
    }
    
    if (json_result_len == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result_len is nullptr");
        REPORT_INNER_ERR_MSG("E19999", "Dump failed because json_result_len is nullptr.");
        return GE_PARAM_INVALID;
    }
    
    // 调用C++接口获取JSON字符串
    std::string json_str;
    Status ret = session.DumpDebugJSONPrint(graph_id, path, flags, &json_str);
    if (ret != SUCCESS) {
        return ret;
    }
    
    // 检查输出缓冲区大小
    const size_t actual_len = json_str.size();
    if (actual_len > *json_result_len) {
        GELOGE(GE_PARAM_INVALID, "json_result buffer is too small, need %zu bytes but only %zu bytes provided", 
               actual_len + 1, *json_result_len);
        // 设置实际需要的长度
        *json_result_len = actual_len + 1;
        return GE_PARAM_INVALID;
    }
    
    // 复制JSON字符串到输出缓冲区
    strncpy(json_result, json_str.c_str(), actual_len);
    json_result[actual_len] = '\0';
    *json_result_len = actual_len;
    
    return SUCCESS;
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
Status InnerSession::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags, std::string *json_result) {
    GELOGI("[InnerSession] Dump debug JSON by graph_id=%u", graph_id);
    
    // 参数有效性检查：json_result必须有效
    if (json_result == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result is nullptr");
        REPORT_INNER_ERR_MSG("E19999", "json_result is nullptr");
        return GE_PARAM_INVALID;
    }
    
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
    aclerror ret;
    std::string temp_file_path;
    bool need_remove_temp = false;
    
    // 如果没有指定路径，使用临时文件
    if (path == nullptr) {
        // 生成临时文件路径
        char temp_path[PATH_MAX] = {0};
        snprintf(temp_path, sizeof(temp_path), "/tmp/ge_json_dump_%u_%lu.json", 
                 graph_id, static_cast<uint64_t>(time(nullptr)));
        temp_file_path = temp_path;
        need_remove_temp = true;
        
        // 调用aclmdlRIDebugJsonPrint生成JSON到临时文件
        ret = aclmdlRIDebugJsonPrint(rtmodel, temp_file_path.c_str(), flags);
        if (ret != ACL_SUCCESS) {
            GELOGE(ret, "aclmdlRIDebugJsonPrint failed for temp file, ret=%d", ret);
            REPORT_INNER_ERR_MSG("E19999", "aclmdlRIDebugJsonPrint failed for temp file, ret=%d", ret);
            return static_cast<Status>(ret);
        }
        GE_LOG_INFO("Dump task sequence for graph %u to temp file %s success", graph_id, temp_file_path.c_str());
    } 
    // 如果指定了路径，直接生成到该路径
    else {
        ret = aclmdlRIDebugJsonPrint(rtmodel, path, flags);
        if (ret != ACL_SUCCESS) {
            GELOGE(ret, "aclmdlRIDebugJsonPrint failed, ret=%d", ret);
            REPORT_INNER_ERR_MSG("E19999", "aclmdlRIDebugJsonPrint failed, ret=%d", ret);
            return static_cast<Status>(ret);
        }
        GE_LOG_INFO("Dump task sequence for graph %u to %s success", graph_id, path);
        temp_file_path = path;
    }
    
    // 读取文件内容并返回JSON字符串（接口固定行为）
    // 打开文件
    std::ifstream json_file(temp_file_path);
    if (!json_file.is_open()) {
        GELOGE(GE_FILE_OPERATION, "Failed to open JSON file %s", temp_file_path.c_str());
        REPORT_INNER_ERR_MSG("E19999", "Failed to open JSON file %s", temp_file_path.c_str());
        // 如果是临时文件，尝试删除
        if (need_remove_temp) {
            (void)remove(temp_file_path.c_str());
        }
        return GE_FILE_OPERATION;
    }
    
    // 读取文件内容
    std::stringstream buffer;
    buffer << json_file.rdbuf();
    *json_result = buffer.str();
    json_file.close();
    
    // 删除临时文件
    if (need_remove_temp) {
        if (remove(temp_file_path.c_str()) != 0) {
            GE_LOGW("Failed to remove temp JSON file %s", temp_file_path.c_str());
            // 不影响主流程，仅记录警告
        }
    }
    
    GE_LOG_INFO("Get task sequence JSON for graph %u success, length=%zu", graph_id, json_result->size());
    
    return SUCCESS;
}
```

#### GE DUMPGraph自动生成JSON实现（GraphManager::InnerLoadGraph）

```cpp
Status GraphManager::InnerLoadGraph(const GeRootModelPtr &ge_root_model, const GraphNodePtr &graph_node,
                                    const rtStream_t stream) const {
    GE_CHECK_NOTNULL(graph_node);
    GELOGI("[LoadGraph] run_graph_flag[%d], graph_id[%u]", options_.run_graph_flag, graph_node->GetGraphId());
    if (!options_.run_graph_flag) {
        return SUCCESS;
    }
    GE_CHECK_NOTNULL(executor_);

    if (ge_root_model == nullptr) {
        GELOGI("model is null, no need load");
        return SUCCESS;
    }

    Status ret = executor_->LoadGraph(ge_root_model, graph_node, stream);
    if (ret != SUCCESS) {
        return ret;
    }
    
    // 在LoadGraph成功后自动调用DumpDebugJSONPrint
    if (options_.dump_graph_enabled) {  // 假设DUMPGraph使能标志
        char json_path[PATH_MAX] = {0};
        // 根据DUMPGraph的路径生成JSON文件路径
        snprintf(json_path, sizeof(json_path), "%s/graph_%u_task_sequence.json", 
                 options_.dump_graph_path, graph_node->GetGraphId());
        
        // 获取DavinciModel并调用aclmdlRIDebugJsonPrint
        DavinciModel *davinci_model = ge_root_model->GetDavinciModel();
        if (davinci_model != nullptr) {
            rtModel_t rtmodel = davinci_model->GetRtModelHandle();
            if (rtmodel != nullptr) {
                aclerror acl_ret = aclmdlRIDebugJsonPrint(rtmodel, json_path, 0);
                if (acl_ret != ACL_SUCCESS) {
                    GE_LOGW("aclmdlRIDebugJsonPrint failed, ret=%d", acl_ret);
                    // 不影响主流程，仅记录警告
                } else {
                    GE_LOGI("Dump task sequence for graph %u to %s success", 
                           graph_node->GetGraphId(), json_path);
                }
            }
        }
    }
    
    return SUCCESS;
}
```

## 5. 接口使用示例

### 5.1 在线场景显式调用示例（生成JSON文件并获取字符串）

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

// 显式调用DumpDebugJSONPrint接口，生成JSON文件并获取字符串
// 注意：json_result参数必须有效，接口总是会返回JSON字符串
std::string json_result;
ret = session.DumpDebugJSONPrint(graph_id, "online_task_sequence.json", 0, &json_result);
if (ret != ge::SUCCESS) {
    printf("DumpDebugJSONPrint failed: %u\n", ret);
    // 继续执行或处理错误
}

// 可以选择使用获取到的JSON字符串
printf("JSON result length: %zu\n", json_result.size());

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

### 5.2 在线场景显式调用示例（获取JSON字符串）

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

// 显式调用DumpDebugJSONPrint接口，获取Stream Task执行序列JSON字符串
std::string json_result;
ret = session.DumpDebugJSONPrint(graph_id, nullptr, 0, &json_result);
if (ret != ge::SUCCESS) {
    printf("DumpDebugJSONPrint failed: %u\n", ret);
    // 继续执行或处理错误
}

// 使用JSON字符串进行在线检测（如torchAIR调用）
printf("JSON result length: %zu\n", json_result.size());
// torchAIR_online_detection(json_result);  // 假设的torchAIR在线检测接口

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

### 5.3 在线场景显式调用示例（同时生成文件和字符串）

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

// 显式调用DumpDebugJSONPrint接口，同时生成JSON文件和字符串
std::string json_result;
ret = session.DumpDebugJSONPrint(graph_id, "online_task_sequence.json", 0, &json_result);
if (ret != ge::SUCCESS) {
    printf("DumpDebugJSONPrint failed: %u\n", ret);
    // 继续执行或处理错误
}

// 使用JSON字符串进行在线检测
printf("JSON result length: %zu\n", json_result.size());
// torchAIR_online_detection(json_result);  // 假设的torchAIR在线检测接口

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

### 5.2 GE DUMPGraph自动生成JSON示例

当启用GE DUMPGraph功能时，系统会在LoadGraph成功后自动生成JSON文件，无需用户显式调用接口。

```cpp
// 初始化GE，并设置DUMPGraph相关环境变量
setenv("DUMP_GRAPH_LEVEL", "1", 1);  // 启用DUMPGraph
setenv("DUMP_PATH", "./graph_dump", 1);  // 设置DUMP路径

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

// 加载Graph，此时会自动生成JSON文件
uint32_t graph_id = 1;
ret = session.LoadGraph(graph_id, {}, nullptr);
if (ret != ge::SUCCESS) {
    printf("LoadGraph failed: %u\n", ret);
    ge::DestroySession(session);
    ge::GEFinalize();
    return -1;
}

// JSON文件将自动生成在 ./graph_dump/graph_1_task_sequence.json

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

## 7. 总结

本接口设计提供了两种核心能力，用于生成Stream Task执行序列的JSON文件，为解决多流Task执行序列死锁问题提供了有力的支持：

### 1. GE DUMPGraph时自动生成JSON
当启用GE DUMPGraph功能时，系统会在LoadGraph成功后自动调用aclmdlRIDebugJsonPrint接口生成JSON信息，无需用户显式调用API。

**实现机制**：
- 在`compiler/graph/manager/graph_manager.cc`的`InnerLoadGraph`方法中实现
- 模型加载成功后，自动获取DavinciModel的rtmodel句柄
- 根据DUMPGraph的路径生成JSON文件路径
- 调用aclmdlRIDebugJsonPrint生成JSON文件

### 2. 在线场景Session接口调用
在线场景下，提供Session接口供用户根据graphid显式调用生成JSON信息：

**接口调用流程**：
1. 用户调用Session::DumpDebugJSONPrint接口，传入图ID和输出路径等参数
2. 根据图ID获取对应的GraphNode和GeRootModel
3. 从GeRootModel获取DavinciModel对象
4. 调用DavinciModel的GetRtModelHandle()方法获取rtmodel句柄
5. 调用aclmdlRIDebugJsonPrint生成JSON文件

该设计符合GE的模型管理机制，能够安全、高效地获取Task执行序列信息，为后续的死锁检测工具提供分析数据。两种机制相辅相成，既支持自动生成又支持显式调用，满足不同场景的需求。
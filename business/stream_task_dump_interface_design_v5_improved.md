# GE Stream Task Dump接口设计文档（统一版V5_完善版）

## 1. 概述

### 1.1 文档目的

本文档旨在设计一个统一的Stream Task执行序列Dump接口，支持两种核心能力：1）通过DUMP_DEBUG_JSON宏机制在模型加载成功后自动生成JSON；2）在线场景提供Session接口支持生成Json。该接口通过获取GE内部创建的DavinciModel运行时对象的rtmodel句柄，生成包含Stream Task执行序列信息的JSON文件，供后续死锁检测工具进行分析。

### 1.2 背景

MT客户现场遇到多流并发场景，通信算子卡死问题，定位过程缓慢，客户易用性差，需要提供检测通信算子卡死能力。GE需要提供统一的JSON Dump接口，用于Dump Stream Task执行序列，支持在线场景和DUMP_DEBUG_JSON宏触发的自动生成机制。

在线构建的模型在GE内部会由ModelManager管理，维护模型执行所需的所有信息，包括rtmodel句柄。本接口设计旨在提供两种机制：1）在模型加载成功后通过DUMP_DEBUG_JSON宏自动生成JSON；2）提供Session接口供用户显式调用生成JSON。两种机制内部均通过ModelManager获取rtmodel句柄，然后调用aclmdlRIDebugJsonPrint生成JSON文件。

### 1.3 范围

本接口设计主要包括以下内容：

- 在线场景Session接口定义
- DUMP_DEBUG_JSON宏自动生成JSON机制
- 统一的接口设计思路
- 接口内部实现机制
- 使用示例
- 注意事项

## 2. 模型加载与DavinciModel创建

### 2.1 在线模型加载与时序图

```mermaid
sequenceDiagram
    participant User as 用户应用
    participant Session as Session接口
    participant UserGraphsManager as UserGraphsManager
    participant InnerSession as InnerSession
    participant GraphManager as GraphManager
    participant Executor as Executor
    participant ModelManager as ModelManager
    participant RTS as RTS
  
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
    UserGraphsManager->>InnerSession: 获取InnerSession
    InnerSession->>GraphManager: 获取GraphNode及关联的GeRootModel
    GraphManager-->>InnerSession: 返回GraphNode及GeRootModel
    InnerSession->>GraphManager: 调用LoadGraph
    GraphManager->>Executor: 调用LoadGraph
    Executor->>ModelManager: 创建并管理模型
    ModelManager->>ModelManager: 创建DavinciModel对象，分配Stream资源，加载权重数据
    ModelManager->>ModelManager: 初始化rtmodel句柄
    ModelManager->>ModelManager: 模型加载成功，调用DUMP_DEBUG_JSON宏
    ModelManager->>ModelManager: 获取DavinciModel的rtmodel句柄
    ModelManager->>RTS: aclmdlRIDebugJsonPrint(rtmodel, auto_path)
    RTS-->>ModelManager: 返回JSON生成结果
    ModelManager-->>Executor: 返回model_id
    Executor-->>GraphManager: 返回LoadGraph
    GraphManager->>InnerSession: 返回LoadGraph
    InnerSession-->>UserGraphsManager: 返回加载结果
    UserGraphsManager-->>Session: 返回加载结果
    Session-->>User: 返回加载结果
  
    User->>Session: DumpDebugJSONPrint(graph_id)  # 显式调用
    Session->>UserGraphsManager: 调用DumpDebugJSONPrint
    UserGraphsManager->>InnerSession: 调用DumpDebugJSONPrint
    InnerSession->>GraphManager: 获取GraphNode
    GraphManager-->>InnerSession: 返回GraphNode
    InnerSession->>InnerSession: 检查图是否已编译和加载
   
    InnerSession->>Executor: 调用DumpDebugJSON方法，传入graph_id、flags和json_result
    Executor->>Executor: 根据graph_id获取model_id
    Executor->>ModelManager: 根据model_id获取DavinciModel
    ModelManager->>ModelManager: 获取DavinciModel对象
    ModelManager->>ModelManager: 从DavinciModel获取rtmodel句柄
    ModelManager->>RTS: aclmdlRIDebugJsonPrint(rtmodel, auto_path)
    RTS-->>ModelManager: 返回JSON生成结果
    ModelManager->>ModelManager: 读取JSON文件内容到json_result
    ModelManager-->>Executor: 返回执行结果和json_result
    Executor-->>InnerSession: 返回执行结果和json_result
    InnerSession-->>UserGraphsManager: 返回执行结果和JSON字符串
    UserGraphsManager-->>Session: 返回执行结果和JSON字符串
    Session-->>User: 返回执行结果和JSON字符串
```

### 2.2 DavinciModel数据结构

DavinciModel是GE内部的核心运行时对象，包含以下关键信息：


| 字段名           | 类型                     | 描述                                                       |
| ---------------- | ------------------------ | ---------------------------------------------------------- |
| model_id         | uint32_t                 | 模型/图唯一标识                                            |
| session_id       | uint64_t                 | 会话ID                                                     |
| rt_model_handle_ | rtModel_t                | 运行时模型句柄（核心字段，用于调用aclmdlRIDebugJsonPrint） |
| task_list_       | std::vector<TaskInfoPtr> | Task执行序列                                               |
| stream_list_     | std::vector<rtStream_t>  | Stream资源列表                                             |
| device_id_       | uint32_t                 | 设备ID                                                     |
| weight_ptr       | void*                    | 权重内存指针                                               |
| weight_size      | size_t                   | 权重内存大小                                               |

## 3. Stream Task Dump接口设计

### 3.1 在线场景Session接口定义

```cpp
/**
 * @brief Dump Stream Task执行序列并返回JSON字符串（在线场景）
 * @param graph_id 图ID
 * @param flags 控制Dump行为的标志位，预留扩展，当前设为0
 * @param json_result 输出参数，用于保存JSON字符串结果（必须有效）
 * @return SUCCESS表示成功，其他错误码表示失败
 * @note 内部实现：
 *       1. 中间过程生成的文件目录从环境变量DUMP_GRAPH_PATH获取，如果为空则保存在当前目录
 *       2. 通过Executor获取DavinciModel和rtmodel句柄
 *       3. 调用Executor::DumpDebugJSON方法，由Executor委托ModelManager调用aclmdlRIDebugJsonPrint生成文件
 *       4. 读取文件内容返回字符串
 */
Status Session::DumpDebugJSONPrint(const uint32_t graph_id, uint32_t flags, std::string *json_result) const;
```

### 3.3 参数说明


| 参数名          | 类型                 | 描述                                    | 取值范围       | 是否必填    |
| --------------- | -------------------- | --------------------------------------- | -------------- | ----------- |
| graph_id        | uint32_t             | 图ID                                    | 有效的图ID     | 是          |
| flags           | uint32_t             | 控制Dump行为的标志位,为兼容RTS接口参数  | 0              | 否          |
| json_result     | std::string* / char* | 输出参数，用于保存JSON字符串结果        | 有效的内存地址 | 是          |

**说明**：

1. json_result参数必须有效，接口总是会返回JSON字符串
2. 中间过程生成的文件路径由环境变量DUMP_GRAPH_PATH控制，若未设置则使用当前目录
3. 生成的JSON文件名格式：ge_graph_{graph_id}_DebugJsonPrint_{timestamp}.json

### 3.4 返回值说明


| 返回值                    | 描述         |
| ------------------------- | ------------ |
| SUCCESS                   | 成功         |
| GE_CLI_GE_NOT_INITIALIZED | GE未初始化   |
| GE_GRAPH_NOT_EXIST        | 图不存在     |
| GE_GRAPH_NOT_BUILT        | 图未编译     |
| GE_GRAPH_NOT_LOADED       | 图未加载     |
| GE_PARAM_INVALID          | 参数无效     |
| GE_MEMORY_ALLOCATION      | 内存分配失败 |
| GE_FILE_OPERATION         | 文件操作失败 |

### 3.5 类图

```mermaid
classDiagram
    class User {
        +应用程序代码
    }
  
    class Session {
        +DumpDebugJSONPrint(graph_id, flags, json_result) Status
    }
  
    class UserGraphsManager {
        +DumpDebugJSONPrint(graph_id, flags, json_result) Status
        -inner_session_ InnerSession
    }
  
    class InnerSession {
        +DumpDebugJSONPrint(graph_id, flags, json_result) Status
        -graph_manager_ GraphManager
    }
  
    class GraphManager {
        +GetGraphNode(graph_id) GraphNode
        +AssociateModelIdWithGraphNode(graph_id, model_id) Status
        +DumpDebugJSON(graph_id, flags, json_result) Status
        -executor_ Executor
        -graph_nodes_map_ map<uint32_t, GraphNodePtr>
    }
  
    class Executor {
        +LoadGraph(ge_root_model, graph_node, stream) Status
        +DumpDebugJSON(graph_id, flags, json_result) Status
        -model_manager_ ModelManager
        -graph_model_map_ map<uint32_t, uint32_t> // graph_id到model_id的映射
    }
  
    class ModelManager {
        +GetInstance() ModelManager
        +LoadModelOnline(model_id, ge_root_model, graph_node, device_id, stream) Status
        +LoadModelOffline(model, model_param, model_id, rt_session) Status
        +GetModel(model_id) std::shared_ptr<DavinciModel>
        +Unload(model_id) Status
        +DumpDebugJSON(model_id, flags,json_result) Status
        -models_ map<uint32_t, std::shared_ptr<DavinciModel>>
    }
  
    class DavinciModel {
        +GetModelId() uint32_t
        +GetRtModelHandle() rtModel_t
        -rt_model_handle_ rtModel_t
        -model_id_ uint32_t
    }
  
    class GraphNode {
        +GetGeRootModel() GeRootModel
        +GetCompiledFlag() bool
        +GetLoadFlag() bool
        +GetModelId() uint32_t
        +SetModelId(model_id) void
        -model_id_ uint32_t
    }
  
    class GeRootModel {
        +GetModelId() uint32_t
        -model_id_ uint32_t
    }
  
    class GraphUtils {
        +DumpDebugJSON(davinci_model, suffix) Status
    }
  
    class RTS {
        +aclmdlRIDebugJsonPrint(rtmodel, path, flags) aclerror
    }
  
    User --> Session
    Session --> UserGraphsManager
    UserGraphsManager --> InnerSession
    InnerSession --> GraphManager
    GraphManager --> Executor
    Executor --> ModelManager
    ModelManager --> DavinciModel
    ModelManager --> RTS
    GraphManager --> GraphNode
    GraphNode --> GeRootModel
    GraphUtils --> ModelManager
    Executor --> DavinciModel
    ModelManager "1" --> "*" DavinciModel : manages
```


### 3.6 离线场景DUMP接口定义

```cpp
Status GraphUtils::DumpDebugJSON(DavinciModel *davinci_model, const std::string &suffix)
```

## 4. 接口内部实现机制

### 4.1 统一实现思路

本接口设计支持两种核心能力，两种能力的实现逻辑一致，都是获取DavinciModel的rtmodel句柄，然后调用aclmdlRIDebugJsonPrint生成JSON：

#### 1. DUMP_DEBUG_JSON宏自动生成JSON机制

通过GE_DUMP_DEBUG_JSON宏实现，受环境变量控制，适用于所有场景（在线/离线）：

**宏定义**：在`inc/graph_metadef/graph/utils/graph_utils.h`中定义

```cpp
#define GE_DUMP_DEBUG_JSON(davinci_model, suffix)                                                                     \
  do {                                                                                                              \
    ge::GraphUtils::DumpDebugJSON((davinci_model), (suffix));                                                       \
  } while (false)
```

**实现位置**：`graph_metadef/graph/utils/graph_utils.cc`中的`DumpDebugJSON`方法

**触发条件**：

- 环境变量DUMP_GE_GRAPH设置为非0值
- 环境变量DUMP_GRAPH_LEVEL控制Dump哪些阶段
- 环境变量DUMP_GRAPH_PATH控制输出路径（为空时使用当前目录）

**调用时机**：

- 在线场景：`ModelManager::LoadModelOnline`方法中，模型加载完成后调用
- 离线场景：`ModelManager::LoadModelOffline`方法中，模型加载完成后调用

**自动调用流程**：

1. 模型加载成功后，获取DavinciModel对象
2. 从DavinciModel对象中获取rtmodel句柄
3. 根据环境变量DUMP_GRAPH_PATH确定输出目录（为空时使用当前目录）
4. 生成唯一的JSON文件名
5. 调用aclmdlRIDebugJsonPrint生成JSON文件

#### 2. 在线场景Session接口调用机制

在线场景下，提供Session接口供用户显式调用，总是会返回JSON字符串：

1. 用户调用Session::DumpDebugJSONPrint接口，传入图ID和必填的JSON结果参数
2. 根据图ID获取对应的GraphNode对象
3. 检查图是否已编译和加载
4. 调用Executor::DumpDebugJSON方法，传入graph_id、flags和json_result
5. Executor内部通过ModelManager获取DavinciModel对象
6. 从DavinciModel对象中获取rtmodel句柄
7. 调用aclmdlRIDebugJsonPrint生成JSON文件
8. 在ModelManager内部读取JSON文件内容并保存到json_result参数
9. 返回执行结果

### 4.2 在线场景Dump执行时序图

```mermaid
sequenceDiagram
    participant User as 用户应用
    participant Session as Session::DumpDebugJSONPrint
    participant UserGraphsManager as UserGraphsManager
    participant InnerSession as InnerSession
    participant GraphManager as GraphManager
    participant Executor as Executor
    participant ModelManager as ModelManager
    participant RTS as RTS

    User->>Session: DumpDebugJSONPrint(graph_id)  # 显式调用
    Session->>UserGraphsManager: 调用DumpDebugJSONPrint
    UserGraphsManager->>InnerSession: 调用DumpDebugJSONPrint
    InnerSession->>GraphManager: 获取GraphNode
    GraphManager-->>InnerSession: 返回GraphNode
    InnerSession->>InnerSession: 检查图是否已编译和加载

    InnerSession->>Executor: 调用DumpDebugJSON方法，传入graph_id、flags和json_result
    Executor->>Executor: 根据graph_id获取model_id
    Executor->>ModelManager: 根据model_id获取DavinciModel
    ModelManager->>ModelManager: 获取DavinciModel对象
    ModelManager->>ModelManager: 从DavinciModel获取rtmodel句柄
    ModelManager->>RTS: aclmdlRIDebugJsonPrint(rtmodel, auto_path)
    RTS-->>ModelManager: 返回JSON生成结果
    ModelManager->>ModelManager: 读取JSON文件内容到json_result
    ModelManager-->>Executor: 返回执行结果和json_result
    Executor-->>InnerSession: 返回执行结果和json_result
    InnerSession-->>UserGraphsManager: 返回执行结果和JSON字符串
    UserGraphsManager-->>Session: 返回执行结果和JSON字符串
    Session-->>User: 返回执行结果和JSON字符串
```

### 4.3 DUMP_DEBUG_JSON自动生成JSON时序图

```mermaid
sequenceDiagram
    participant User as 用户应用
    participant Session as Session::LoadGraph
    participant UserGraphsManager as UserGraphsManager
    participant InnerSession as InnerSession
    participant GraphManager as GraphManager
    participant Executor as Executor
    participant ModelManager as ModelManager
    participant RTS as RTS
  
    User->>Session: session.LoadGraph(graph_id, options, stream)
    Session->>UserGraphsManager: 获取UserGraphsManager
    UserGraphsManager->>InnerSession: 获取InnerSession
    InnerSession->>GraphManager: 调用LoadGraph
    GraphManager->>GraphManager: 检查模型和参数
    GraphManager->>Executor: 调用executor_->LoadGraph
    Executor->>ModelManager: 调用LoadModelOnline
    ModelManager->>ModelManager: 创建DavinciModel并初始化rtmodel
    ModelManager->>ModelManager: 模型加载成功
    ModelManager->>ModelManager: 检查DUMP_DEBUG_JSON宏条件
    ModelManager->>ModelManager: 根据环境变量确定输出目录
    ModelManager->>ModelManager: 生成唯一JSON文件名
    ModelManager->>ModelManager: 获取DavinciModel的rtmodel句柄
    ModelManager->>RTS: aclmdlRIDebugJsonPrint(rtmodel, auto_path)
    RTS-->>ModelManager: 返回JSON生成结果
    ModelManager-->>Executor: 返回model_id
    Executor-->>GraphManager: 返回model_id和加载结果
    GraphManager->>GraphManager: 关联model_id到GraphNode
    GraphManager-->>InnerSession: 返回加载结果
    InnerSession-->>UserGraphsManager: 返回加载结果
    UserGraphsManager-->>Session: 返回加载结果
    Session-->>User: 返回加载结果
```

### 4.4 关键实现代码

#### 在线场景实现（Session::DumpDebugJSONPrint）

```cpp
Status Session::DumpDebugJSONPrint(const uint32_t graph_id, uint32_t flags, std::string *json_result) const {
    GELOGD("Dump debug JSON for graph, graph_id: %u, session_id: %u.", graph_id, sessionId_);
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
  
    Status ret = user_graphs_manager->DumpDebugJSONPrint(graph_id, flags, json_result);
    GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED,
                           "Dump failed, error code:%u, session_id:%lu, graph_id:%u",
                           ret, sessionId_, graph_id);

    return ret;
}
```

#### 在线场景实现（UserGraphsManager::DumpDebugJSONPrint）

```cpp
Status UserGraphsManager::DumpDebugJSONPrint(const uint32_t user_graph_id, uint32_t flags, std::string *json_result) {
    if (!EnableSliceSchedule()) {
        return inner_session_.DumpDebugJSONPrint(user_graph_id, flags, json_result);
    }
  
    UserGraphControl *user_graph_control = GetUserGraphControl(user_graph_id);
    GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
  
    return user_graph_control->DumpDebugJSONPrint(flags, json_result);
}
```

#### 在线场景实现（InnerSession::DumpDebugJSONPrint）

```cpp
Status InnerSession::DumpDebugJSONPrint(const uint32_t graph_id, uint32_t flags, std::string *json_result) {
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

  
    // GraphManager内部会完成JSON文件生成和读取，并将结果写入json_result
    Status ret = graph_manager_.DumpDebugJSON(graph_id, flags, json_result);
    if (ret != SUCCESS) {
        GELOGE(ret, "GraphManager::DumpDebugJSON failed, ret=%u", ret);
        REPORT_INNER_ERR_MSG("E19999", "GraphManager::DumpDebugJSON failed, ret=%u", ret);
        return ret;
    }
  
    GE_LOG_INFO("Get task sequence JSON for graph %u success, length=%zu", graph_id, json_result->size());
  
    return SUCCESS;
}
```

#### 在线场景实现（GraphManager::DumpDebugJSON实现）

```cpp
Status GraphManager::DumpDebugJSON(uint32_t graph_id, uint32_t flags, std::string *json_result) {
    GELOGI("[GraphManager] Dump debug JSON for graph_id=%u", graph_id);
  
    // 参数有效性检查：json_result必须有效
    if (json_result == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result is nullptr");
        return GE_PARAM_INVALID;
    }
  
    // 调用Executor的DumpDebugJSON方法
    Status ret = executor_->DumpDebugJSON(graph_id, flags, json_result);
    if (ret != SUCCESS) {
        GELOGE(ret, "Executor::DumpDebugJSON failed, ret=%u", ret);
        return ret;
    }
  
    return SUCCESS;
}
```

#### 在线场景实现（Executor::DumpDebugJSON实现）

```cpp
Status Executor::DumpDebugJSON(uint32_t graph_id, uint32_t flags, std::string *json_result) {
    GELOGI("[Executor] Dump debug JSON for graph_id=%u", graph_id);
  
    if (json_result == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result is nullptr");
        return GE_PARAM_INVALID;
    }
  
    // 根据graph_id获取model_id
    uint32_t model_id = 0;
    auto graph_model_iter = graph_model_map_.find(graph_id);
    if (graph_model_iter == graph_model_map_.end()) {
        GELOGE(GE_GRAPH_NOT_LOADED, "Failed to find model_id for graph_id %u", graph_id);
        return GE_GRAPH_NOT_LOADED;
    }
    model_id = graph_model_iter->second;
    GELOGD("Found model_id %u for graph_id %u", model_id, graph_id);
  
    // 根据model_id获取DavinciModel
    std::shared_ptr<DavinciModel> davinci_model = model_manager_.GetModel(model_id);
    if (davinci_model == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get DavinciModel from model_id %u", model_id);
        return GE_MEMORY_ALLOCATION;
    }
  
    // 从DavinciModel获取rtmodel句柄
    rtModel_t rtmodel = davinci_model->GetRtModelHandle();
    if (rtmodel == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get rtmodel handle from DavinciModel");
        return GE_MEMORY_ALLOCATION;
    }
  
    // 调用ModelManager的DumpDebugJSON方法生成JSON文件
    Status ret = model_manager_.DumpDebugJSON(model_id, flags, json_result);
    if (ret != SUCCESS) {
        GELOGE(ret, "ModelManager::DumpDebugJSON failed, ret=%u", ret);
        return ret;
    }
   
    GE_LOG_INFO("Executor::DumpDebugJSON success, graph_id=%u, json_length=%zu", graph_id, json_result->size());
    return SUCCESS;
}
```

#### 在线场景实现（ModelManager::DumpDebugJSON实现）

```cpp
Status ModelManager::DumpDebugJSON(uint32_t model_id, uint32_t flags, std::string *json_result) {
    GELOGI("[ModelManager] Dump debug JSON for model_id=%u", model_id);
  
    if (json_result == nullptr) {
        GELOGE(GE_PARAM_INVALID, "json_result is nullptr");
        return GE_PARAM_INVALID;
    }
  
    // 根据model_id获取DavinciModel
    std::shared_ptr<DavinciModel> davinci_model = GetModel(model_id);
    if (davinci_model == nullptr) {
        GELOGE(GE_GRAPH_NOT_LOADED, "Failed to get DavinciModel for model_id %u", model_id);
        return GE_GRAPH_NOT_LOADED;
    }
  
    // 从DavinciModel获取rtmodel句柄
    rtModel_t rtmodel = davinci_model->GetRtModelHandle();
    if (rtmodel == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get rtmodel handle from DavinciModel");
        return GE_MEMORY_ALLOCATION;
    }
  
    // 从环境变量获取输出目录
    const char *dump_graph_path = getenv("DUMP_GRAPH_PATH");
    std::string output_dir;
    if (dump_graph_path != nullptr && dump_graph_path[0] != '\0') {
        output_dir = dump_graph_path;
    } else {
        output_dir = ".";
    }
  
    // 生成唯一的JSON文件名
    char json_path[PATH_MAX] = {0};
    snprintf(json_path, sizeof(json_path), "%s/graph_%u_task_sequence_%lu.json", 
             output_dir.c_str(), model_id, static_cast<uint64_t>(time(nullptr)));
  
    // 调用aclmdlRIDebugJsonPrint生成JSON文件
    aclerror ret = aclmdlRIDebugJsonPrint(rtmodel, json_path, flags);
    if (ret != ACL_SUCCESS) {
        GELOGE(ret, "aclmdlRIDebugJsonPrint failed, ret=%d", ret);
        return static_cast<Status>(ret);
    }
  
    // 读取JSON文件内容并写入json_result
    std::ifstream json_file(json_path);
    if (!json_file.is_open()) {
        GELOGE(GE_FILE_OPERATION, "Failed to open JSON file: %s", json_path);
        return GE_FILE_OPERATION;
    }
  
    std::stringstream buffer;
    buffer << json_file.rdbuf();
    *json_result = buffer.str();
    json_file.close();
  
    GE_LOG_INFO("ModelManager::DumpDebugJSON success, path=%s, json_length=%zu", json_path, json_result->size());
    return SUCCESS;
}
```

#### DUMP_DEBUG_JSON宏自动生成JSON实现（ModelManager::LoadModelOnline）

```cpp
Status ModelManager::LoadModelOnline(const ModelLoadInfo &model_load_info, DavinciModel *davinci_model) {
    // 模型加载逻辑...
  
    // 模型加载成功后，调用DUMP_DEBUG_JSON宏
    GE_DUMP_DEBUG_JSON(davinci_model, "online");
  
    return SUCCESS;
}
```

#### DUMP_DEBUG_JSON宏实现（GraphUtils::DumpDebugJSON）

```cpp
Status GraphUtils::DumpDebugJSON(DavinciModel *davinci_model, const std::string &suffix) {
    if (davinci_model == nullptr) {
        GELOGE(GE_PARAM_INVALID, "davinci_model is nullptr");
        return GE_PARAM_INVALID;
    }
  
    // 获取rtmodel句柄
    rtModel_t rtmodel = davinci_model->GetRtModelHandle();
    if (rtmodel == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get rtmodel");
        return GE_MEMORY_ALLOCATION;
    }
  
    // 从环境变量获取输出目录
    const char *dump_graph_path = getenv("DUMP_GRAPH_PATH");
    std::string output_dir;
    if (dump_graph_path != nullptr && dump_graph_path[0] != '\0') {
        output_dir = dump_graph_path;
    } else {
        output_dir = ".";
    }
  
    // 生成唯一的JSON文件名
    char json_path[PATH_MAX] = {0};
    uint32_t model_id = davinci_model->GetModelId();
    snprintf(json_path, sizeof(json_path), "%s/model_%u_task_sequence_%s_%lu.json", 
             output_dir.c_str(), model_id, suffix.c_str(), static_cast<uint64_t>(time(nullptr)));
  
    // 调用aclmdlRIDebugJsonPrint生成JSON文件
    aclerror ret = aclmdlRIDebugJsonPrint(rtmodel, json_path, 0);
    if (ret != ACL_SUCCESS) {
        GELOGE(ret, "aclmdlRIDebugJsonPrint failed, ret=%d", ret);
        return static_cast<Status>(ret);
    }
  
    GE_LOGI("Dump task sequence for model %u to %s success", model_id, json_path);
    return SUCCESS;
}
```



## 5. 接口使用示例

### 5.1 在线场景显式调用示例（获取JSON字符串）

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
// 注意：json_result参数必须有效，接口总是会返回JSON字符串
// 中间过程生成的文件目录从环境变量DUMP_GRAPH_PATH获取，为空则保存在当前目录
std::string json_result;
ret = session.DumpDebugJSONPrint(graph_id, 0, &json_result);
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


### 5.2 DUMP_DEBUG_JSON宏自动生成JSON示例

当启用DUMP_DEBUG_JSON宏功能时，系统会在模型加载成功后自动生成JSON文件，无需用户显式调用接口。

```cpp
// 初始化GE，并设置DUMP_DEBUG_JSON相关环境变量
setenv("DUMP_GE_GRAPH", "1", 1);  // 启用DUMP_DEBUG_JSON
setenv("DUMP_GRAPH_PATH", "./graph_dump", 1);  // 设置输出路径（可选，默认当前目录）
setenv("DUMP_GRAPH_LEVEL", "1", 1);  // 控制Dump阶段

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

// JSON文件将自动生成，路径由DUMP_GRAPH_PATH环境变量控制
// 格式：graph_1_task_sequence_online_<timestamp>.json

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
3. **文件路径权限**：确保输出目录具有可写权限
4. **内存消耗**：Dump详细信息时可能会消耗较多内存，建议根据实际需求选择合适的标志位
5. **版本兼容性**：接口设计考虑了向后兼容性，新增功能通过标志位扩展
6. **线程安全**：接口实现需要保证线程安全，支持多线程同时调用
7. **DavinciModel生命周期**：确保在Dump过程中DavinciModel对象不被销毁
8. **错误处理**：建议对接口返回值进行检查和处理，确保操作成功
9. **在线场景特有**：确保Session对象有效且未被销毁，确保Graph已编译且已加载
10. **环境变量配置**：DUMP_GRAPH_PATH环境变量用于控制JSON文件的输出目录，为空时默认使用当前目录
11. **C接口缓冲区**：使用C接口时，确保提供足够大的缓冲区来存储JSON字符串

## 7. 总结

本接口设计提供了两种核心能力，用于生成Stream Task执行序列的JSON文件，为解决多流Task执行序列死锁问题提供了有力的支持：

### 1. DUMP_DEBUG_JSON宏自动生成JSON

当启用DUMP_DEBUG_JSON宏功能时，系统会在模型加载成功后自动调用aclmdlRIDebugJsonPrint接口生成JSON信息，无需用户显式调用API。

**实现机制**：

- 在`model_manager.cc`的`LoadModelOnline`和`LoadModelOffline`方法中实现
- 模型加载成功后，获取DavinciModel对象
- 从DavinciModel对象中获取rtmodel句柄
- 根据环境变量DUMP_GRAPH_PATH确定输出目录（为空时使用当前目录）
- 生成唯一的JSON文件名
- 调用aclmdlRIDebugJsonPrint生成JSON文件

### 2. 在线场景Session接口调用

在线场景下，提供Session接口和C接口供用户根据graphid显式调用生成JSON信息：

**接口调用流程**：

1. 用户调用Session::DumpDebugJSONPrint或GeSessionDumpDebugJSONPrint接口，传入图ID和JSON结果参数
2. 根据图ID获取对应的GraphNode对象
3. 从GraphNode获取关联的model_id
4. 根据环境变量DUMP_GRAPH_PATH确定输出目录（为空时使用当前目录）
5. 生成唯一的JSON文件名
6. InnerSession调用Executor::DumpDebugJSON方法，传入model_id、path、flags和json_result
7. Executor内部通过ModelManager获取DavinciModel对象
8. 从DavinciModel对象中获取rtmodel句柄
9. 调用aclmdlRIDebugJsonPrint生成JSON文件
10. ModelManager内部读取JSON文件内容并写入json_result参数
11. 返回JSON字符串给用户

该设计符合GE的模型管理机制，能够安全、高效地获取Task执行序列信息，为后续的死锁检测工具提供分析数据。两种机制相辅相成，既支持自动生成又支持显式调用，满足不同场景的需求。

# Stream Task Dump JSON文件名生成接口设计

## 1. 设计背景

在GE的Stream Task Dump接口设计中，需要一个统一的JSON文件名生成机制，用于：
1. DUMP_DEBUG_JSON宏自动生成JSON文件时的文件名生成
2. 在线场景Session接口调用时的中间文件生成
3. 确保生成的文件名唯一、规范且符合GE的现有命名约定

## 2. 参考现有实现

参考GE现有文件`graph_metadef/graph/utils/graph_utils.cc`中的`GenDumpTxtFileName`和`GetDumpRealPath`函数设计模式。

### 现有核心实现

```cpp
// GenDumpTxtFileName接口
graphStatus GraphUtils::GenDumpTxtFileName(const ComputeGraphPtr &compute_graph, const std::string &suffix,
                                          const std::string &user_graph_name, std::string &real_path_name) {
  // 使用原子计数器确保文件名唯一
  static std::atomic<int64_t> atomic_file_index(0);
  const auto file_index = atomic_file_index.fetch_add(1);
  
  // 检查dump数量限制
  if (CheckDumpGraphNum(file_index) != GRAPH_SUCCESS) {
    return FAILED;
  }
  
  // 构建文件名
  std::stringstream stream_file_name;
  std::string single_op = "";
  if (IsSingleOpScene(compute_graph)) {
    single_op = "aclop_";
  }
  stream_file_name << single_op << "graph_" << compute_graph->GetGraphID() << "_" << suffix;
  
  // 获取真实路径
  auto const ret = GetDumpRealPath(file_index, stream_file_name.str(), user_graph_name, real_path_name);
  return ret;
}

// GetDumpRealPath实现
graphStatus GetDumpRealPath(const int64_t file_index, const std::string &suffix,
                           const std::string &user_graph_name, std::string &real_path_name, 
                           const std::string &prefix = "ge_proto_") {
  // 构建相对路径
  std::string relative_path;
  if (user_graph_name.empty()) {
    // 自动生成文件名
    std::stringstream stream_file_name;
    {
      static std::mutex mutex;
      const std::lock_guard<std::mutex> lock(mutex);
      GetDumpGraphPrefix(stream_file_name);  // 获取环境变量配置的路径
      // 创建目录（如果不存在）
      if (mmAccess2(stream_file_name.str().c_str(), M_F_OK) != EN_OK) {
        if (CreateDir(stream_file_name.str()) != 0) {
          GELOGW("[DumpGraph][CreateDir] Create dump graph dir failed");
          stream_file_name.str("./");
        }
      }
    }
    // 生成完整文件名：前缀 + 序号 + 后缀 + .txt
    stream_file_name << prefix << std::setw(kDumpGraphIndexWidth) << std::setfill('0') << file_index;
    stream_file_name << "_" << GetSanitizedName(suffix) << ".txt";
    relative_path = stream_file_name.str();
  } else {
    // 使用用户指定的文件名
    // ...处理用户指定路径
  }
  
  // 获取绝对路径
  char_t real_path[MMPA_MAX_PATH] = {};
  auto const ret = mmRealPath(relative_path.c_str(), &(real_path[0]), MMPA_MAX_PATH);
  real_path_name = real_path;
  return GRAPH_SUCCESS;
}
```

## 3. JSON文件名生成接口设计

### 3.1 接口声明（在graph_utils.h中添加）

```cpp
/**
 * @brief 生成Stream Task Dump的JSON文件名
 * @param davinci_model DavinciModel对象指针，包含模型信息
 * @param suffix 文件名后缀
 * @param user_file_name 用户指定的文件名（可选，为空则自动生成）
 * @param real_path_name 输出参数，生成的完整文件路径
 * @return GRAPH_SUCCESS表示成功，其他错误码表示失败
 */
GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY graphStatus
GraphUtils::GenDumpJsonFileName(DavinciModel *davinci_model, const std::string &suffix,
                               const std::string &user_file_name, std::string &real_path_name);
```

### 3.2 接口实现（在graph_utils.cc中添加）

```cpp
GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY graphStatus
GraphUtils::GenDumpJsonFileName(DavinciModel *davinci_model, const std::string &suffix,
                               const std::string &user_file_name, std::string &real_path_name) {
#ifdef FMK_SUPPORT_DUMP
  // 参数有效性检查
  if (davinci_model == nullptr) {
    GELOGE(GRAPH_PARAM_INVALID, "davinci_model is nullptr");
    return GRAPH_PARAM_INVALID;
  }
  
  // 使用原子计数器确保文件名唯一
  static std::atomic<int64_t> atomic_file_index(0);
  const auto file_index = atomic_file_index.fetch_add(1);
  GELOGD("Start to dump task sequence JSON: %" PRId64, file_index);
  
  // 检查dump数量限制
  if (CheckDumpGraphNum(file_index) != GRAPH_SUCCESS) {
    return FAILED;
  }
  
  // 构建文件名
  std::stringstream stream_file_name;
  
  // 添加模型ID信息
  uint32_t model_id = davinci_model->GetModelId();
  stream_file_name << "model_" << model_id << "_task_sequence_" << suffix;
  
  // 获取真实路径，指定JSON格式的前缀和扩展名
  auto const ret = GetDumpJsonRealPath(file_index, stream_file_name.str(), user_file_name, real_path_name);
  if (ret != GRAPH_SUCCESS) {
    GELOGW("[Get][JsonRealPath] realpath invalid.");
    return FAILED;
  }
  
  return GRAPH_SUCCESS;
#else
  (void)davinci_model;
  (void)suffix;
  (void)user_file_name;
  (void)real_path_name;
  GELOGW("[Gen][JsonFileName] Need to define FMK_SUPPORT_DUMP for dump graph.");
  return FAILED;
#endif
}
```

### 3.3 JSON专用路径生成函数

```cpp
/**
 * @brief 获取JSON dump的真实路径
 * @param file_index 文件序号
 * @param suffix 文件名后缀
 * @param user_file_name 用户指定的文件名
 * @param real_path_name 输出参数，生成的完整文件路径
 * @return GRAPH_SUCCESS表示成功，其他错误码表示失败
 */
graphStatus GetDumpJsonRealPath(const int64_t file_index, const std::string &suffix,
                               const std::string &user_file_name, std::string &real_path_name) {
  std::string relative_path;
  if (user_file_name.empty()) {
    std::stringstream stream_file_name;
    {
      static std::mutex mutex;
      const std::lock_guard<std::mutex> lock(mutex);
      // 获取环境变量配置的路径（与txt文件使用相同路径）
      GetDumpGraphPrefix(stream_file_name);
      // 创建目录（如果不存在）
      if (mmAccess2(stream_file_name.str().c_str(), M_F_OK) != EN_OK) {
        if (CreateDir(stream_file_name.str()) != 0) {
          GELOGW("[DumpJson][CreateDir] Create dump json dir failed, path:%s", stream_file_name.str().c_str());
          stream_file_name.str("./");
        }
      }
    }
    
    // 生成JSON文件名：
     + 序号 + _ + 后缀 + .json
    // 前缀使用"ge_json_"以区分JSON文件和其他类型的dump文件
    stream_file_name << "ge_json_" << std::setw(kDumpGraphIndexWidth) << std::setfill('0') << file_index;
    stream_file_name << "_" << GetSanitizedName(suffix) << ".json";
    relative_path = stream_file_name.str();
  } else {
    // 处理用户指定的文件名
    const auto sep = user_file_name.rfind(MMPA_PATH_SEPARATOR_STR);
    if (sep == std::string::npos) {
      // 只有文件名，没有路径
      (void)relative_path.append("./");
      (void)relative_path.append(user_file_name);
      // 确保文件扩展名为.json
      if (relative_path.rfind(".json") != relative_path.length() - 5) {
        relative_path.append(".json");
      }
    } else {
      // 包含路径
      const std::string file_name = user_file_name.substr(sep + 1UL, user_file_name.length());
      std::string path_dir = user_file_name.substr(0UL, sep + 1UL);
      if ((file_name.length() == 0UL) || (path_dir.length() == 0UL)) {
        GELOGW("[Invalid]path or name invalid.user_file_name:%s", user_file_name.c_str());
        return GRAPH_PARAM_INVALID;
      }
      
      // 创建目录（如果不存在）
      if ((mmAccess2(path_dir.c_str(), M_F_OK) != EN_OK) && (CreateDir(path_dir) != 0)) {
        GELOGW("[DumpJson][CreateDir] Create dump json dir failed, path:%s", path_dir.c_str());
        path_dir = "./";
      }
      
      // 构建完整路径
      (void)relative_path.append(path_dir);
      (void)relative_path.append(file_name);
      // 确保文件扩展名为.json
      if (relative_path.rfind(".json") != relative_path.length() - 5) {
        relative_path.append(".json");
      }
    }
  }
  
  // 获取绝对路径
  char_t real_path[MMPA_MAX_PATH] = {};
  auto const ret = mmRealPath(relative_path.c_str(), &(real_path[0]), MMPA_MAX_PATH);
  if (ret != EN_OK) {
    GELOGD("[Get][JsonRealPath] file does not exist, it will be create. ret:%d", ret);
  }
  
  real_path_name = real_path;
  GELOGD("Get dump json real_path_name:%s", real_path_name.c_str());
  return GRAPH_SUCCESS;
}
```

## 4. 接口使用示例

### 4.1 在DUMP_DEBUG_JSON宏中使用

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
  
    // 生成JSON文件名
    std::string json_path;
    Status ret = GenDumpJsonFileName(davinci_model, suffix, "", json_path);
    if (ret != GRAPH_SUCCESS) {
        GELOGE(ret, "GenDumpJsonFileName failed");
        return ret;
    }
  
    // 调用aclmdlRIDebugJsonPrint生成JSON文件
    aclerror acl_ret = aclmdlRIDebugJsonPrint(rtmodel, json_path.c_str(), 0);
    if (acl_ret != ACL_SUCCESS) {
        GELOGE(acl_ret, "aclmdlRIDebugJsonPrint failed, ret=%d", acl_ret);
        return static_cast<Status>(acl_ret);
    }
  
    GE_LOGI("Dump task sequence for model %u to %s success", davinci_model->GetModelId(), json_path.c_str());
    return SUCCESS;
}
```

### 4.2 在在线场景中使用

```cpp
Status ModelManager::DumpDebugJSON(uint32_t model_id, uint32_t flags, std::string *json_result) {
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
    
    // 获取rtmodel句柄
    rtModel_t rtmodel = davinci_model->GetRtModelHandle();
    if (rtmodel == nullptr) {
        GELOGE(GE_MEMORY_ALLOCATION, "Failed to get rtmodel handle from DavinciModel");
        return GE_MEMORY_ALLOCATION;
    }
    
    // 生成JSON文件名
    std::string json_path;
    Status ret = GraphUtils::GenDumpJsonFileName(davinci_model.get(), "online", "", json_path);
    if (ret != GRAPH_SUCCESS) {
        GELOGE(ret, "GenDumpJsonFileName failed");
        return ret;
    }
    
    // 调用aclmdlRIDebugJsonPrint生成JSON文件
    aclerror acl_ret = aclmdlRIDebugJsonPrint(rtmodel, json_path.c_str(), flags);
    if (acl_ret != ACL_SUCCESS) {
        GELOGE(acl_ret, "aclmdlRIDebugJsonPrint failed, ret=%d", acl_ret);
        return static_cast<Status>(acl_ret);
    }
    
    // 读取JSON文件内容并写入json_result
    std::ifstream json_file(json_path);
    if (!json_file.is_open()) {
        GELOGE(GE_FILE_OPERATION, "Failed to open JSON file: %s", json_path.c_str());
        return GE_FILE_OPERATION;
    }
    
    std::stringstream buffer;
    buffer << json_file.rdbuf();
    *json_result = buffer.str();
    json_file.close();
    
    GE_LOG_INFO("ModelManager::DumpDebugJSON success, path=%s, json_length=%zu", json_path.c_str(), json_result->size());
    return SUCCESS;
}
```

## 5. 设计特点

1. **一致性**：与GE现有dump文件名生成机制保持一致
2. **唯一性**：使用原子计数器确保文件名唯一
3. **可配置性**：支持从环境变量读取输出路径
4. **灵活性**：支持自动生成和用户指定文件名两种模式
5. **完整性**：自动创建目录、处理路径转换
6. **区分性**：使用"ge_json_"前缀和".json"扩展名明确区分JSON文件
7. **可扩展性**：支持后续功能扩展（如添加时间戳等）

## 6. 文件名格式

生成的JSON文件名格式如下：

**自动生成模式**：
`[DUMP_GRAPH_PATH]/ge_json_xxxxxx_task_sequence_[suffix].json`

**示例**：
`./graph_dump/ge_json_000001_task_sequence_online.json`

**用户指定模式**：
`[user_file_name].json`（自动添加.json扩展名）

**示例**：
`./custom_path/my_dump.json`

## 7. 注意事项

1. 确保FMK_SUPPORT_DUMP宏已定义，否则接口将返回失败
2. 环境变量DUMP_GRAPH_PATH用于控制输出路径，为空时默认使用当前目录
3. 生成的文件名会自动进行安全处理（通过GetSanitizedName函数）
4. 支持单算子场景的文件名生成（通过DavinciModel内部信息判断）
5. 文件名序号使用6位数字，确保排序清晰

## 8. 与现有接口的关系

- 复用现有`GetDumpGraphPrefix`和`CreateDir`等辅助函数
- 参考`GenDumpTxtFileName`的接口设计模式
- 使用与txt文件相同的目录结构和配置机制
- 保持与现有dump系统的一致性和兼容性
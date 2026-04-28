# 离线模型加载过程分析

## 1. 概述

本文详细分析GE（Graph Engine）中离线模型加载的完整流程，重点介绍`GeExecutor::LoadModelFromData`和`GeExecutor::LoadDataFromFile`的调用链及各个关键步骤的实现细节。

## 2. 核心方法定义

### 2.1 GeExecutor::LoadDataFromFile

从文件加载模型数据到内存中：

```cpp
Status GeExecutor::LoadDataFromFile(const std::string &path, ModelData &model_data)
```

参数：
- `path`：离线模型文件路径
- `model_data`：输出参数，包含加载的模型数据

返回值：
- `SUCCESS`：加载成功
- 其他错误码：加载失败

### 2.2 GeExecutor::LoadModelFromData

从内存数据加载模型到执行器：

```cpp
Status GeExecutor::LoadModelFromData(uint32_t &model_id, const ModelData &model_data, void *const dev_ptr, 
                                     const size_t mem_size, void *const weight_ptr, const size_t weight_size)
```

参数：
- `model_id`：输出参数，模型加载后的唯一标识
- `model_data`：输入参数，包含模型数据的内存结构
- `dev_ptr`：设备内存起始地址
- `mem_size`：设备内存长度
- `weight_ptr`：权重内存起始地址
- `weight_size`：权重内存长度

返回值：
- `SUCCESS`：加载成功
- 其他错误码：加载失败

## 3. 完整调用链分析

### 3.1 LoadDataFromFile调用链

```
GeExecutor::LoadDataFromFile
├── 检查GeExecutor是否初始化
├── 检查文件路径有效性
└── ModelParserBase::LoadFromFile
    ├── 检查文件路径
    ├── 获取文件长度
    ├── 打开文件
    ├── 分配内存
    ├── 读取文件内容到内存
    └── 返回ModelData结构
```

### 3.2 LoadModelFromData调用链

```
GeExecutor::LoadModelFromData
├── 检查GeExecutor是否初始化
├── 构造ModelParam
└── GraphLoader::LoadModelFromData
    └── ModelManager::GetInstance().LoadModelOffline
        ├── 生成model_id
        ├── 创建ModelHelper
        ├── ModelHelper::LoadRootModel
        │   ├── 检查是否已加载
        │   ├── 获取模型文件头
        │   ├── ModelParserBase::ParseModelContent
        │   ├── 初始化OmFileLoadHelper
        │   ├── ModelHelper::GenerateGeRootModel
        │   │   ├── 创建GeRootModel
        │   │   └── 处理动态/非动态形状模型
        │   │       └── ModelHelper::GenerateGeModel
        │   │           ├── 创建GeModel
        │   │           ├── LoadModelData
        │   │           ├── LoadWeights
        │   │           ├── LoadTask
        │   │           ├── LoadTBEKernelStore
        │   │           └── LoadCustAICPUKernelStore
        │   ├── 设置权重目录
        │   └── 检查OS和CPU信息
        ├── 初始化设备SO
        └── 加载模型到设备
```

## 4. 关键步骤详解

### 4.1 模型数据加载

ModelParserBase::LoadFromFile负责从磁盘文件读取模型数据：

```cpp
Status ModelParserBase::LoadFromFile(const char_t *const model_path, const int32_t priority, ModelData &model_data) {
    // 检查文件路径
    const std::string real_path = RealPath(model_path);
    if (real_path.empty()) {
        // 错误处理
    }
    
    // 获取文件长度
    const int64_t length = GetFileLength(model_path);
    if (length == -1) {
        // 错误处理
    }
    
    // 打开文件
    std::ifstream fs(real_path.c_str(), std::ifstream::binary);
    if (!fs.is_open()) {
        // 错误处理
    }
    
    // 分配内存并读取文件内容
    char_t *const data = new (std::nothrow) char_t[len];
    if (data == nullptr) {
        // 错误处理
    }
    (void)fs.read(data, static_cast<std::streamsize>(len));
    
    // 设置ModelData
    model_data.model_data = data;
    model_data.model_len = len;
    model_data.priority = priority;
    
    return SUCCESS;
}
```

### 4.2 模型解析与构建

ModelHelper::LoadRootModel负责解析模型并构建GeRootModel：

```cpp
Status ModelHelper::LoadRootModel(const ge::ModelData &model_data) {
    // 检查是否已加载
    if (is_assign_model_) {
        return ACL_ERROR_GE_EXEC_LOAD_MODEL_REPEATED;
    }
    
    // 获取模型文件头
    GE_CHK_STATUS_RET(GetModelFileHead(model_data, file_header_), "[Get][ModelFileHead] failed.");
    
    // 检查模型类型
    GE_ASSERT_TRUE(file_header_->modeltype != static_cast<uint8_t>(MODEL_TYPE_BUNDLE_MODEL),
                   "The bundle model does not support loading through non-bundle interfaces.");
    
    // 判断是否为动态形状模型
    is_unknown_shape_model_ = ModelParserBase::IsDynamicModel(*file_header_);
    
    // 解析模型内容
    uint8_t *model_data_addr = nullptr;
    uint64_t model_data_size = 0UL;
    Status status = ModelParserBase::ParseModelContent(model_data, model_data_addr, model_data_size);
    if (status != SUCCESS) {
        return ACL_ERROR_GE_PARAM_INVALID;
    }
    
    // 初始化OmFileLoadHelper
    OmFileLoadHelper om_load_helper;
    if (is_unknown_shape_model_) {
        status = om_load_helper.Init(model_data_addr, model_data_size, file_header_->model_num, file_header_);
    } else {
        status = om_load_helper.Init(model_data_addr, model_data_size, file_header_);
    }
    
    // 生成GeRootModel
    GE_ASSERT_SUCCESS(GenerateGeRootModel(om_load_helper, model_data));
    
    // 设置权重目录
    std::string file_constant_weight_dir;
    GE_ASSERT_SUCCESS(FileConstantUtils::GetExternalWeightDir(model_data, file_constant_weight_dir));
    root_model_->SetFileConstantWeightDir(file_constant_weight_dir);
    
    // 标记模型已加载
    is_assign_model_ = true;
    
    return SUCCESS;
}
```

### 4.3 GeModel生成

ModelHelper::GenerateGeModel负责生成GeModel并加载各组件：

```cpp
Status ModelHelper::GenerateGeModel(const OmFileLoadHelper &om_load_helper, GeModelPtr &cur_model,
                                    GeModelPtr &first_ge_model, const size_t mode_index,
                                    const bool is_dyn_root) const {
    // 创建GeModel
    cur_model = MakeShared<GeModel>();
    GE_CHECK_NOTNULL(cur_model);
    
    // 加载模型数据
    Status ret = LoadModelData(om_load_helper, cur_model, first_ge_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_MODEL_PARTITION_FAILED;
    }
    
    // 加载权重
    ret = LoadWeights(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_WEIGHT_PARTITION_FAILED;
    }
    
    // 加载任务
    ret = LoadTask(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_TASK_PARTITION_FAILED;
    }
    
    // 加载TBE内核
    ret = LoadTBEKernelStore(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_KERNEL_PARTITION_FAILED;
    }
    
    // 加载自定义AICPU内核
    ret = LoadCustAICPUKernelStore(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_KERNEL_PARTITION_FAILED;
    }
    
    return SUCCESS;
}
```

## 5. 离线模型加载流程图

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        开始加载离线模型                               │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        GeExecutor::LoadDataFromFile                    │
│  - 检查GeExecutor是否初始化                                          │
│  - 检查文件路径有效性                                              │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       ModelParserBase::LoadFromFile                    │
│  - 检查文件路径                                                    │
│  - 获取文件长度                                                    │
│  - 打开文件                                                        │
│  - 分配内存                                                        │
│  - 读取文件内容到内存                                              │
│  - 返回ModelData结构                                              │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       GeExecutor::LoadModelFromData                    │
│  - 检查GeExecutor是否初始化                                          │
│  - 构造ModelParam                                                   │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      GraphLoader::LoadModelFromData                    │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                  ModelManager::GetInstance().LoadModelOffline           │
│  - 生成model_id                                                     │
│  - 创建ModelHelper                                                   │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          ModelHelper::LoadRootModel                    │
│  - 检查是否已加载                                                    │
│  - 获取模型文件头                                                    │
│  - ModelParserBase::ParseModelContent                                 │
│  - 初始化OmFileLoadHelper                                            │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        ModelHelper::GenerateGeRootModel                │
│  - 创建GeRootModel                                                  │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        ModelHelper::GenerateGeModel                    │
│  - 创建GeModel                                                      │
│  - LoadModelData                                                    │
│  - LoadWeights                                                      │
│  - LoadTask                                                         │
│  - LoadTBEKernelStore                                               │
│  - LoadCustAICPUKernelStore                                         │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        ModelHelper::LoadRootModel (续)                  │
│  - 设置权重目录                                                    │
│  - 检查OS和CPU信息                                                │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                  ModelManager::GetInstance().LoadModelOffline (续)        │
│  - 初始化设备SO                                                     │
│  - 加载模型到设备                                                    │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          模型加载完成                                │
└─────────────────────────────────────────────────────────────────────────┘
```

## 6. 总结

离线模型加载过程是GE执行器的核心功能之一，主要包括以下几个关键阶段：

1. **模型数据加载**：从文件系统读取模型文件到内存
2. **模型解析**：解析模型文件格式，获取文件头和模型内容
3. **模型构建**：构建GeRootModel和GeModel对象
4. **组件加载**：加载模型数据、权重、任务、内核等组件
5. **设备加载**：将模型加载到昇腾设备上，准备执行

整个流程通过模块化设计，将不同功能分离到不同的类和方法中，提高了代码的可维护性和扩展性。同时，通过严格的错误检查和处理，确保了模型加载过程的稳定性和可靠性。
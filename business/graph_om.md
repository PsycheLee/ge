# GE Compile离线场景调用链与OM文件生成分析

## 一、Session::CompileGraph到OM文件生成的完整调用链

### 1. 入口层
- **Session::CompileGraph** - API入口函数
- **InnerSession::CompileGraph** (`./api/session/session/inner_session.cc:991`) - 实际实现，检查是否使用dflow_session_impl_，否则调用graph_manager_.CompileGraph

### 2. 图管理层
- **GraphManager::CompileGraph** (`./compiler/graph/manager/graph_manager.cc:4691`) - 检查图的构建状态，获取计算图，构造输入张量，调用PreRun
- **GraphManager::PreRun** (`./compiler/graph/manager/graph_manager.cc:1179`) - 执行图的预处理和优化流程，调用BuildModel
- **GraphManager::BuildModel** (`./compiler/graph/manager/graph_manager.cc:1212`) - 初始化模型缓存，尝试从缓存加载模型，否则调用DoBuildModel
- **GraphManager::DoBuildModel** (`./compiler/graph/manager/graph_manager.cc:1286`) - 保存原始通信节点，优化图结构，调用BuildGraph
- **GraphManager::BuildGraph** (`./compiler/graph/manager/graph_manager.cc:1298`) - 构建图结构，生成模型

### 3. 图构建层
- **GraphBuilder::Build** (`./compiler/graph/build/graph_builder.cc:278`) - 根据图类型选择构建方法
  - **GraphBuilder::BuildForKnownShapeGraph** - 处理已知形状的图
  - **GraphBuilder::BuildForDynamicShapeGraph** - 处理动态形状的图
- **GraphBuilder::BuildForKnownShapeGraph** (`./compiler/graph/build/graph_builder.cc:316`) - 创建ModelBuilder，执行预构建、参数计算、任务生成等步骤

### 4. 模型构建层
- **ModelBuilder::PreBuildModel** - 预构建模型准备工作
- **ModelBuilder::CalcOpParam** - 计算操作参数
- **ModelBuilder::BuildModelForGetTask** - 构建模型以获取任务信息
- **ModelBuilder::GetTaskInfo** - 获取任务信息
- **ModelBuilder::BuildModelDefForStream** - 为流构建模型定义
- **ModelBuilder::SaveDataToModel** (`./compiler/graph/build/model_builder.cc:937`) - 保存模型数据到GeModel对象，生成OM文件

## 二、关键中间步骤

1. **图优化**：在GraphManager::DoBuildModel中调用OptimizeGraph，执行各种图优化策略
2. **内存分配**：GraphMemoryAssigner::AssignVarMemory为变量分配内存
3. **任务生成**：TaskGenerator生成执行任务
4. **流分配**：StreamAllocator为任务分配流资源
5. **内核保存**：SaveDataToModel中保存TBE内核和AICPU内核到模型中

## 三、ModelBuilder::SaveDataToModel工作过程详解

### 1. OM文件基本结构

OM文件是华为Ascend AI处理器的模型文件格式，主要包含以下几个核心部分：
- **模型定义**：图结构、节点信息、属性等
- **权重数据**：模型的参数权重
- **TBE内核**：AI Core执行的自定义算子内核
- **AICPU内核**：AI CPU执行的自定义算子内核
- **任务定义**：模型执行的任务序列和依赖关系

### 2. SaveDataToModel工作流程

#### 2.1 保存权重数据
```cpp
// Add weight
ge_model.SetWeight(weight_buffer_);
```
- 将预编译好的权重数据保存到GeModel对象中
- 权重数据在之前的编译过程中已经被收集和优化

#### 2.2 收集和保存内核信息

```cpp
// Add TBE Kernels and custom aicpu op bin
std::set<std::string> aicpu_name_set;
std::set<std::string> aicpu_op_types;
std::set<std::string> aicpu_tf_op_types;
for (const auto &node : compute_graph_->GetNodes(compute_graph_->GetGraphUnknownFlag())) {
  const auto node_op_desc = node->GetOpDesc();
  // 收集AICPU操作类型
  CollectCheckAicpuAttr(node_op_desc, aicpu_op_types, aicpu_tf_op_types);
  // 保存各种类型的内核
  GE_CHK_STATUS_RET_NOLOG(SaveNormalTBEKernel(node_op_desc));
  GE_CHK_STATUS_RET_NOLOG(SaveCustAiCpuKernel(node_op_desc, aicpu_name_set));
  GE_CHK_STATUS_RET_NOLOG(SaveFftsPlusTBEKernel(node_op_desc));
  GE_CHK_STATUS_RET(SaveAtomicTBEKernel(node_op_desc), ...);
  GE_CHK_STATUS_RET(SavaAtomicWorkspace(node_op_desc), ...);
  
  // 处理子图节点的内核
  if (...) {
    // For dynamic FFTS-Plus subgraph node.
    if (...) {
      const auto sgt_graph = compute_graph_->GetSubgraph(...);
      for (const auto &sgt_node : sgt_graph->GetAllNodes()) {
        const auto sgt_op_desc = sgt_node->GetOpDesc();
        // 保存子图节点的各种内核
        ...
      }
    }
  }
}
```

这部分代码：
- 遍历计算图中的所有节点
- 收集AICPU操作类型信息
- 保存多种类型的内核：
  - 普通TBE内核
  - 自定义AICPU内核
  - FFTS-Plus TBE内核
  - 原子操作TBE内核
  - 原子操作工作空间
- 特殊处理子图节点的内核信息

#### 2.3 设置模型的AICPU属性
```cpp
SetModelCheckAicpuAttr(model, aicpu_op_types, aicpu_tf_op_types);
```
- 将收集到的AICPU操作类型设置到模型属性中

#### 2.4 构建和保存内核存储
```cpp
if (!tbe_kernel_store_.Build()) {
  GELOGE(FAILED, "[Call][Build] TBE Kernels store build failed!");
  return FAILED;
}
if (!cust_aicpu_kernel_store_.Build()) {
  GELOGE(FAILED, "[Call][Build] custom AICPU kernels store build failed!");
  return FAILED;
}
ge_model.SetTBEKernelStore(tbe_kernel_store_);
ge_model.SetCustAICPUKernelStore(cust_aicpu_kernel_store_);
```
- 构建TBE内核存储
- 构建自定义AICPU内核存储
- 将构建好的内核存储保存到GeModel对象中

#### 2.5 删除重复属性
```cpp
DelNodeRepeatSaveAttr();
```
- 删除节点上不再需要的重复属性，如内核缓冲区等
- 优化模型大小，避免重复数据

#### 2.6 保存任务定义
```cpp
// Add task
Buffer task_def_bytes;
if (!AttrUtils::GetZeroCopyBytes(model, MODEL_ATTR_TASKS, task_def_bytes)) {
  ...
  return INTERNAL_ERROR;
}
int32_t byte_size = static_cast<int32_t>(task_def_bytes.GetSize());
std::shared_ptr<domi::ModelTaskDef> task = ge::MakeShared<domi::ModelTaskDef>();
GE_CHECK_NOTNULL(task);
GE_CHK_BOOL_EXEC(ReadProtoFromArray(task_def_bytes.GetData(), byte_size, task.get()), ...);
ge_model.SetModelTaskDef(task);
```
- 从模型中获取任务定义的二进制数据
- 将二进制数据解析为ModelTaskDef对象
- 将任务定义保存到GeModel对象中

#### 2.7 保存图结构和属性
```cpp
// Add graph
ge_model.SetName(model.GetName());
ge_model.SetGraph(model.GetGraph());
ge_model.SetVersion(model.GetVersion());
ge_model.SetPlatformVersion(model.GetPlatformVersion());
ge_model.SetPlatformType(platform_type_);
ge_model.SetAttrMap(model.MutableAttrMap());
```
- 保存模型名称
- 保存完整的图结构
- 保存模型版本信息
- 保存平台版本和类型
- 保存所有属性映射

#### 2.8 调试信息输出
```cpp
if (IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)) {
  // 输出模型各部分大小信息
  ...
  GELOGD(
      "Print model total size:%zu, model def size:%zu, weight data size:%zu, "
      "tbe kernel size:%zu, cust aicpu kernel size:%zu, task info size:%zu",
      total_size, model_buff_size, weight_size, tbe_kernelstore_size, aicpu_kernelstore_size, task_size);
}
```
- 在调试模式下，输出OM文件各组成部分的大小信息
- 帮助开发者了解模型各部分的内存占用情况

## 四、OM文件生成的完整流程

SaveDataToModel是OM文件生成的最后一步，它依赖于前面的多个编译步骤：

1. **图优化**：对输入的计算图进行各种优化
2. **内存分配**：为节点的输入输出分配内存
3. **流分配**：为任务分配执行流
4. **任务生成**：生成模型执行的任务序列
5. **内核编译**：编译TBE和AICPU内核
6. **权重优化**：优化和组织权重数据

最终，SaveDataToModel将所有这些信息整合到一个GeModel对象中，形成完整的OM文件结构。

## 五、OM文件的使用

生成的OM文件可以被Ascend AI处理器加载和执行。在运行时，系统会：
1. 解析OM文件的各个部分
2. 加载权重数据到设备内存
3. 加载TBE和AICPU内核到设备
4. 根据任务定义执行模型计算

通过这种方式，OM文件实现了模型的完整封装，包含了在Ascend设备上执行所需的所有信息。

## 六、离线模型运行流程与OM调用链

### 1. 模型加载流程

#### 1.1 API层调用
```
aclmdlLoadFromFile -> aclmdlLoadFromFileImpl
aclmdlLoadFromMem -> aclmdlLoadFromMemImpl
```

#### 1.2 加载实现
```cpp
aclError aclmdlLoadFromFileImpl(const char *modelPath, uint32_t *modelId) {
    // 检查是否支持RuntimeV2
    bool isSupportRT2 = false;
    ACL_REQUIRES_OK(acl::IsSupportRuntimeV2WithModelPath(modelPath, isSupportRT2));
    
    if (isSupportRT2) {
        // 使用RuntimeV2加载模型
        return acl::RuntimeV2ModelLoadFromFileWithMem(modelPath, modelId, nullptr, 0U, 0);
    } else {
        // 使用传统方式加载模型
        ge::ModelLoadArg loadArgs{};
        return acl::ModelLoadFromFileWithMem(modelPath, modelId, loadArgs, 0);
    }
}
```

#### 1.3 加载核心步骤
1. 解析OM文件格式
2. 检查模型兼容性
3. 分配设备内存
4. 加载权重数据到设备
5. 加载内核到设备
6. 创建模型执行器
7. 返回模型ID供后续使用

### 1.4 ModelHelper::LoadRootModel详细分析

ModelHelper::LoadRootModel是OM文件加载的核心实现，以下是其详细执行流程：

#### 1.4.1 主要执行步骤

```cpp
Status ModelHelper::LoadRootModel(const ge::ModelData &model_data) {
    // 1. 检查模型是否已加载
    if (is_assign_model_) {
        return ACL_ERROR_GE_EXEC_LOAD_MODEL_REPEATED;
    }
    
    // 2. 获取模型文件头信息
    GE_CHK_STATUS_RET(GetModelFileHead(model_data, file_header_), "[Get][ModelFileHead] failed.");
    
    // 3. 检查模型类型，不支持bundle模型
    GE_ASSERT_TRUE(file_header_->modeltype != static_cast<uint8_t>(MODEL_TYPE_BUNDLE_MODEL),
                   "The bundle model does not support loading through non-bundle interfaces.");
    
    // 4. 判断是否为动态形状模型
    is_unknown_shape_model_ = ModelParserBase::IsDynamicModel(*file_header_);
    
    // 5. 解析模型内容，获取模型数据地址和大小
    Status status = ModelParserBase::ParseModelContent(model_data, model_data_addr, model_data_size);
    if (status != SUCCESS) {
        return ACL_ERROR_GE_PARAM_INVALID;
    }
    
    // 6. 初始化OmFileLoadHelper
    OmFileLoadHelper om_load_helper;
    if (is_unknown_shape_model_) {
        status = om_load_helper.Init(model_data_addr, model_data_size, file_header_->model_num, file_header_);
    } else {
        status = om_load_helper.Init(model_data_addr, model_data_size, file_header_);
    }
    
    // 7. 生成GeRootModel对象
    GE_ASSERT_SUCCESS(GenerateGeRootModel(om_load_helper, model_data));
    
    // 8. 检查权重路径有效性并设置外部权重目录
    GE_ASSERT_SUCCESS(CheckIfWeightPathValid(root_model_->GetRootGraph(), model_data));
    GE_ASSERT_SUCCESS(FileConstantUtils::GetExternalWeightDir(model_data, file_constant_weight_dir));
    root_model_->SetFileConstantWeightDir(file_constant_weight_dir);
    
    // 9. 标记模型已加载
    is_assign_model_ = true;
    
    // 10. 检查OS和CPU信息与OPP版本兼容性
    if (CheckOsCpuInfoAndOppVersion() != SUCCESS) {
        return FAILED;
    }
    
    return SUCCESS;
}
```

#### 1.4.2 核心方法调用链

1. **GetModelFileHead** - 获取OM文件头信息
2. **ModelParserBase::IsDynamicModel** - 判断是否为动态形状模型
3. **ModelParserBase::ParseModelContent** - 解析模型内容
4. **OmFileLoadHelper::Init** - 初始化OM文件加载助手
5. **GenerateGeRootModel** - 生成根模型
6. **CheckIfWeightPathValid** - 检查权重路径有效性
7. **FileConstantUtils::GetExternalWeightDir** - 获取外部权重目录
8. **CheckOsCpuInfoAndOppVersion** - 检查OS和CPU信息与OPP版本兼容性

#### 1.4.3 GenerateGeRootModel实现分析

```cpp
Status ModelHelper::GenerateGeRootModel(const OmFileLoadHelper &om_load_helper, const ModelData &model_data) {
    // 创建GeRootModel对象
    root_model_ = MakeShared<GeRootModel>();
    
    GeModelPtr first_ge_model = nullptr;
    
    if (!is_unknown_shape_model_) {
        // 非动态形状模型，生成一个GeModel
        GE_CHK_STATUS_RET(GenerateGeModel(om_load_helper, model_, first_ge_model, 0U, false),
                          "[Generate][GERootModel]Failed");
        
        // 初始化根模型
        GE_ASSERT_SUCCESS(root_model_->Initialize(model_->GetGraph()));
        root_model_->SetModelName(model_->GetName());
        
        // 加载操作SO二进制文件和tiling数据
        GE_CHK_STATUS_RET(LoadOpSoBin(om_load_helper, root_model_), "[Generate][LoadOpSoBin]Failed");
        GE_CHK_STATUS_RET(LoadTilingData(om_load_helper, root_model_), "[Generate][LoadTilingData]Failed");
        
        // 设置子图实例名称到模型映射
        root_model_->SetSubgraphInstanceNameToModel(model_->GetGraph()->GetName(), model_);
    } else {
        // 动态形状模型，生成多个GeModel
        for (size_t mode_index = 0U; mode_index < file_header_->model_num; ++mode_index) {
            GeModelPtr cur_model;
            GE_CHK_STATUS_RET_NOLOG(GenerateGeModel(om_load_helper, cur_model, first_ge_model, mode_index, mode_index == 0U));
            
            if (mode_index == 0U) {
                // 初始化根模型
                GE_ASSERT_SUCCESS(root_model_->Initialize(cur_model->GetGraph()));
                root_model_->SetModelName(cur_model->GetName());
                model_ = cur_model;
                
                // 加载操作SO二进制文件和tiling数据
                GE_CHK_STATUS_RET(LoadOpSoBin(om_load_helper, root_model_), "[Generate][LoadOpSoBin]Failed");
                GE_CHK_STATUS_RET(LoadTilingData(om_load_helper, root_model_), "[Generate][LoadTilingData]Failed");
                
                // 处理分区图
                if (IsPartitionedGraph(cur_model)) {
                    if (!gert::GraphUnfolder::IsGraphNeedUnfold(cur_model->GetGraph())) {
                        root_model_->SetSubgraphInstanceNameToModel(cur_model->GetGraph()->GetName(), cur_model);
                    }
                    continue;
                }
            }
            
            cur_model->SetOmName(model_data.om_name);
            root_model_->SetSubgraphInstanceNameToModel(cur_model->GetGraph()->GetName(), cur_model);
        }
        
        // 修改子模型的所有者图
        GE_ASSERT_SUCCESS(root_model_->ModifyOwnerGraphForSubModels());
    }
    
    return SUCCESS;
}
```

#### 1.4.4 GenerateGeModel实现分析

```cpp
Status ModelHelper::GenerateGeModel(const OmFileLoadHelper &om_load_helper, GeModelPtr &cur_model,
                                    GeModelPtr &first_ge_model, const size_t mode_index,
                                    const bool is_dyn_root) const {
    // 创建GeModel对象
    cur_model = MakeShared<GeModel>();
    
    // 加载模型数据
    Status ret = LoadModelData(om_load_helper, cur_model, first_ge_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_MODEL_PARTITION_FAILED;
    }
    
    // 处理动态形状分区场景
    if (is_dyn_root && IsPartitionedGraph(cur_model)) {
        first_ge_model = MakeShared<GeModel>();
        first_ge_model->SetGraph(cur_model->GetGraph());
        first_ge_model->SetName(cur_model->GetName());
        first_ge_model->SetVersion(cur_model->GetVersion());
        first_ge_model->SetPlatformVersion(cur_model->GetPlatformVersion());
        first_ge_model->SetAttrMap(cur_model->MutableAttrMap());
        
        if (gert::GraphUnfolder::IsGraphNeedUnfold(cur_model->GetGraph())) {
            return SUCCESS;
        }
    }
    
    // 加载权重数据
    ret = LoadWeights(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_WEIGHT_PARTITION_FAILED;
    }
    
    // 加载任务定义
    ret = LoadTask(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_TASK_PARTITION_FAILED;
    }
    
    // 加载TBE内核存储
    ret = LoadTBEKernelStore(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_KERNEL_PARTITION_FAILED;
    }
    
    // 加载自定义AICPU内核存储
    ret = LoadCustAICPUKernelStore(om_load_helper, cur_model, mode_index);
    if (ret != SUCCESS) {
        return ACL_ERROR_GE_EXEC_LOAD_KERNEL_PARTITION_FAILED;
    }
    
    return SUCCESS;
}
```

#### 1.4.5 OM文件加载完整流程总结

1. **文件头解析**：读取并解析OM文件头，获取模型基本信息
2. **模型类型检查**：确保模型类型支持当前加载方式
3. **动态形状判断**：确定模型是否为动态形状模型
4. **模型内容解析**：解析模型主体内容
5. **加载助手初始化**：初始化OM文件加载助手
6. **根模型生成**：创建并初始化GeRootModel对象
7. **子模型生成**：为每个模型分区生成GeModel对象
8. **模型数据加载**：加载模型定义、权重、任务、内核等数据
9. **兼容性检查**：确保模型与当前环境兼容
10. **权重路径处理**：设置外部权重目录
11. **模型加载完成**：标记模型加载状态并返回结果

这个过程涵盖了从OM文件读取到模型在内存中构建完成的整个流程，为后续的模型执行奠定了基础。

### 2. 模型执行流程

#### 2.1 API层调用
```
aclmdlExecute -> aclmdlExecuteImpl
aclmdlExecuteAsync -> aclmdlExecuteAsyncImpl
```

#### 2.2 执行实现
```cpp
aclError aclmdlExecuteImpl(uint32_t modelId, const aclmdlDataset *input, aclmdlDataset *output) {
    aclError ret = ACL_SUCCESS;
    
    // 检查是否启用RuntimeV2且获取到执行器
    if ((acl::AclResourceManager::GetInstance().IsRuntimeV2Enable(true)) &&
        (acl::AclResourceManager::GetInstance().GetExecutor(modelId) != nullptr)) {
        // 使用RuntimeV2执行模型
        ret = acl::RuntimeV2ModelExecute(modelId, input, output, false, nullptr);
    } else {
        // 使用传统方式执行模型
        ret = acl::ModelExecute(modelId, input, output, false, nullptr);
    }
    
    return ret;
}
```

#### 2.3 RuntimeV2执行流程
```cpp
static aclError RuntimeV2ModelExecute(const uint32_t modelId, const aclmdlDataset *const input, 
                                      aclmdlDataset *const output, const bool isAsync, const aclrtStream stream) {
    // 获取模型执行器
    auto executor = acl::AclResourceManager::GetInstance().GetExecutor(modelId);
    
    // 转换输入数据格式
    std::vector<gert::Tensor> inputTensor;
    std::vector<gert::Tensor *> inputVec;
    // ... 输入数据转换代码 ...
    
    // 转换输出数据格式
    std::vector<gert::Tensor> outputTensor;
    std::vector<gert::Tensor *> outputVec;
    // ... 输出数据转换代码 ...
    
    // 执行模型
    if (isAsync) {
        gert::ModelExecuteArg arg;
        arg.stream = stream;
        ret = executor->Execute(arg, inputVec.data(), inputTensor.size(), outputVec.data(), outputTensor.size());
    } else {
        ret = executor->ExecuteSync(inputVec.data(), inputTensor.size(), outputVec.data(), outputTensor.size());
    }
    
    // 处理输出结果
    // ...
    
    return ACL_SUCCESS;
}
```

#### 2.4 传统执行流程
```cpp
static aclError ModelExecute(const uint32_t modelId, const aclmdlDataset *const input, 
                            aclmdlDataset *const output, const bool basync, const aclrtStream stream) {
    // 构造输入数据结构
    ge::ModelData inputData;
    // ... 输入数据构造代码 ...
    
    // 构造输出数据结构
    ge::ModelData outputData;
    // ... 输出数据构造代码 ...
    
    // 调用GE执行器执行模型
    ret = executor->ExecModel(modelId, inputData, outputData, outputGeDesc, basync);
    
    // 处理输出结果
    // ...
    
    return ACL_SUCCESS;
}
```

### 3. 完整调用链总结

#### 3.1 模型加载调用链
```
aclmdfLoadFromFile
└── aclmdlLoadFromFileImpl
    ├── 检查是否支持RuntimeV2
    │   ├── 是 → RuntimeV2ModelLoadFromFileWithMem
    │   │   ├── 解析OM文件
    │   │   ├── 加载模型到RuntimeV2
    │   │   └── 返回模型ID
    │   └── 否 → ModelLoadFromFileWithMem
    │       ├── 构造ModelLoadArg
    │       ├── 调用GE接口加载模型
    │       └── 返回模型ID
    └── 返回模型加载结果
```

#### 3.2 模型执行调用链
```
aclmdfExecute
└── aclmdlExecuteImpl
    ├── 检查是否使用RuntimeV2执行器
    │   ├── 是 → RuntimeV2ModelExecute
    │   │   ├── 转换输入数据格式
    │   │   ├── 转换输出数据格式
    │   │   ├── 调用执行器.ExecuteSync/Execute
    │   │   └── 处理输出结果
    │   └── 否 → ModelExecute
    │       ├── 构造输入数据结构
    │       ├── 构造输出数据结构
    │       ├── 调用executor.ExecModel
    │       └── 处理输出结果
    └── 返回模型执行结果
```

### 4. 离线场景图执行流程

1. **模型加载阶段**
   - 解析OM文件，提取图结构、权重、内核等信息
   - 分配设备内存，加载权重数据
   - 加载TBE和AICPU内核到设备
   - 创建并初始化模型执行器

2. **输入数据准备**
   - 分配输入数据缓冲区
   - 将输入数据从主机内存拷贝到设备内存
   - 构造输入数据结构

3. **模型执行阶段**
   - 根据任务定义执行模型计算
   - 管理执行流和事件，确保任务顺序执行
   - 处理动态形状等特殊情况

4. **输出结果处理**
   - 将输出数据从设备内存拷贝到主机内存
   - 转换输出数据格式
   - 返回执行结果给用户

5. **模型卸载阶段**
   - 释放设备内存
   - 卸载模型资源
   - 清理执行环境
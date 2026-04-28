# rtModel通信算子识别分析报告

## 1. rtModel信息结构分析

### 1.1 rtModel_t定义与基本结构

rtModel_t是ACL（Ascend Computing Library）运行时库中定义的一个不透明指针类型，用于表示运行时模型对象。它包含了模型执行所需的所有关键信息，但其具体内部结构对外不可见，只能通过ACL提供的API进行访问和操作。

### 1.2 rtModel包含的核心信息

根据GE代码中的使用情况，rtModel_t包含以下核心信息：

1. **Task执行序列**：模型的所有执行任务列表，包括算子执行、数据传输、Stream管理等
2. **Stream资源**：模型使用的所有Stream资源列表
3. **设备资源句柄**：与设备相关的各类资源句柄
4. **权重数据**：模型权重数据的内存指针和大小
5. **Task依赖关系**：任务之间的依赖关系信息
6. **模型元数据**：模型名称、版本等元数据信息

### 1.3 rtModel与GE组件的关系

在GE框架中，rtModel_t与以下组件密切相关：

- **DavinciModel**：GE内部的核心运行时对象，通过rt_model_handle_字段存储rtModel_t句柄
- **GeRootModel**：封装了优化后的计算图和任务执行序列，与DavinciModel关联
- **GraphNode**：代表一个计算图实例，关联到对应的GeRootModel

## 2. 通信算子识别可行性评估

### 2.1 通信算子的标识方式

在GE框架中，通信算子通过以下方式进行标识：

1. **算子库名称**：通信算子的op_kernel_lib_name设置为"ops_kernel_info_hccl"（通过kEngineNameHccl常量定义）
2. **算子类型**：通信算子通常具有"Hcom"前缀，如HcomAllReduce、HcomBroadcast等

### 2.2 当前rtModel DUMP的局限性

通过分析aclmdlRIDebugJsonPrint接口和相关代码，发现当前rtModel DUMP存在以下局限性：

1. **算子标识信息不足**：生成的JSON文件中可能缺少算子的完整标识信息，特别是算子库名称
2. **通信算子特征缺失**：无法直接从生成的JSON文件中识别出哪些算子是通信算子
3. **算子上下文信息有限**：缺少算子的执行上下文和依赖关系的详细信息

### 2.3 直接从rtModel识别通信算子的可行性

直接从rtModel_t中识别通信算子存在一定的困难：

1. **rtModel_t是不透明类型**：无法直接访问其内部结构
2. **ACL API有限**：当前ACL提供的API不足以获取算子的详细标识信息
3. **信息丢失**：模型编译和加载过程中，部分算子标识信息可能会丢失或转换

## 3. 通信算子识别解决方案设计

### 3.1 方案一：扩展aclmdlRIDebugJsonPrint接口

**思路**：扩展ACL的aclmdlRIDebugJsonPrint接口，使其在生成JSON文件时包含通信算子的标识信息。

**实现要点**：

1. **在编译阶段保留信息**：确保通信算子的标识信息（如op_kernel_lib_name）在编译阶段被保留
2. **扩展JSON输出格式**：在生成的JSON文件中增加"kernel_lib_name"字段
3. **标识通信算子**：对于kernel_lib_name为"ops_kernel_info_hccl"的算子，在JSON中增加"is_communication_op"字段并设置为true

**优势**：
- 对用户透明，无需修改现有代码
- 生成的JSON文件直接包含通信算子标识

**劣势**：
- 需要修改ACL库，涉及跨团队协作
- 可能影响性能

### 3.2 方案二：在GE层面扩展Dump功能

**思路**：在GE层面扩展Dump功能，在调用aclmdlRIDebugJsonPrint之前，先从GE内部结构中提取通信算子信息，然后将其与JSON文件合并。

**实现要点**：

1. **在GE中识别通信算子**：通过检查op_desc->GetOpKernelLibName() == kEngineNameHccl识别通信算子
2. **记录算子映射关系**：在模型加载时记录算子ID与通信算子标识的映射关系
3. **后处理JSON文件**：调用aclmdlRIDebugJsonPrint生成JSON文件后，根据映射关系为通信算子添加标识

**实现代码示例**：

```cpp
// 模型加载时记录通信算子
Status InnerSession::DumpDebugJSONPrint(const uint32_t graph_id, const char *path, uint32_t flags) {
    // ... 现有代码 ...
    
    // 获取所有算子并记录通信算子映射
    std::map<uint32_t, bool> op_id_to_is_communication;
    for (const auto &iter : davinci_model->op_list_) {
        const OpDescPtr &op_desc = iter.second;
        if (op_desc->GetOpKernelLibName() == ge::kEngineNameHccl) {
            op_id_to_is_communication[iter.first] = true;
        }
    }
    
    // 调用aclmdlRIDebugJsonPrint生成原始JSON
    aclerror ret = aclmdlRIDebugJsonPrint(rtmodel, path, flags);
    if (ret != ACL_SUCCESS) {
        // ... 错误处理 ...
    }
    
    // 后处理JSON文件，添加通信算子标识
    if (!op_id_to_is_communication.empty()) {
        ret = AddCommunicationOpFlagToJson(path, op_id_to_is_communication);
        if (ret != ACL_SUCCESS) {
            // ... 错误处理 ...
        }
    }
    
    // ... 现有代码 ...
}

// 向JSON文件添加通信算子标识
aclerror AddCommunicationOpFlagToJson(const char *path, const std::map<uint32_t, bool> &op_id_map) {
    // 读取JSON文件
    // 遍历所有算子节点
    // 根据op_id_map添加is_communication_op字段
    // 保存修改后的JSON文件
    // ...
    return ACL_SUCCESS;
}
```

**优势**：
- 无需修改ACL库，仅在GE层面实现
- 可以灵活扩展更多自定义信息

**劣势**：
- 需要额外的JSON文件读写操作
- 增加了Dump操作的耗时

### 3.3 方案三：在算子Bin中添加标识信息

**思路**：在编译阶段，为通信算子的二进制文件添加标识信息，运行时从算子Bin中提取这些信息来识别通信算子。

**实现要点**：

1. **编译阶段添加标识**：在通信算子编译时，在二进制文件中嵌入"communication_op=true"等标识信息
2. **运行时解析标识**：在模型加载时，解析算子Bin文件，提取通信算子标识
3. **关联到rtModel**：将通信算子标识与rtModel中的任务关联

**优势**：
- 标识信息与算子Bin文件绑定，不易丢失
- 可以在运行时动态获取算子类型信息

**劣势**：
- 需要修改算子编译流程
- 实现复杂度较高

### 3.4 方案比较与选择

| 方案 | 优势 | 劣势 | 适用场景 |
|------|------|------|----------|
| 方案一 | 对用户透明，无需修改现有代码 | 需要修改ACL库，跨团队协作 | 长期解决方案 |
| 方案二 | 无需修改ACL库，实现灵活 | 额外的JSON文件操作，性能影响 | 短期快速实现 |
| 方案三 | 标识信息与算子Bin绑定，信息完整 | 实现复杂度高，需要修改编译流程 | 复杂场景，需要详细算子信息 |

**推荐方案**：方案二（在GE层面扩展Dump功能）

理由：
1. 实现简单，无需跨团队协作
2. 对现有代码改动最小
3. 可以快速验证效果
4. 后续可以无缝切换到方案一

## 4. 具体实现步骤

### 4.1 实现通信算子识别逻辑

1. 在DavinciModel中添加方法获取所有通信算子ID
2. 实现根据算子ID识别通信算子的函数

### 4.2 扩展Dump接口

1. 在Session::DumpDebugJSONPrint中添加通信算子识别逻辑
2. 实现JSON文件后处理功能

### 4.3 测试与验证

1. 创建包含通信算子的测试模型
2. 验证生成的JSON文件中包含通信算子标识
3. 测试性能影响

## 5. 预期效果

### 5.1 生成的JSON文件示例

```json
{
  "model_name": "test_model",
  "tasks": [
    {
      "task_id": 1,
      "op_id": 1001,
      "op_name": "conv2d_0",
      "kernel_lib_name": "ops_kernel_info_cpu",
      "is_communication_op": false
    },
    {
      "task_id": 2,
      "op_id": 1002,
      "op_name": "hcom_allreduce_0",
      "kernel_lib_name": "ops_kernel_info_hccl",
      "is_communication_op": true
    }
  ]
}
```

### 5.2 对用户的影响

1. **使用方式不变**：用户仍然使用相同的API调用方式
2. **输出增强**：生成的JSON文件包含通信算子标识
3. **性能影响**：增加少量JSON文件处理时间，可接受

## 6. 总结

通过对rtModel结构的分析，我们发现直接从rtModel中识别通信算子存在一定困难。推荐采用在GE层面扩展Dump功能的方案，通过在生成JSON文件后添加通信算子标识的方式解决问题。

该方案实现简单，对现有代码改动最小，可以快速验证效果，为后续的死锁检测工具提供准确的通信算子识别能力。
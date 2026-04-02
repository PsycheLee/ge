# DavinciModel 外置权重加载流程详解

## 0. 编译期简要说明

编译期 `GraphManager::Build` 做的核心工作是：

1. **ConvertConstToFileConst**：将内存 Const 节点转换为 FileConstant 节点
   - 计算权重数据的 SHA256 哈希
   - 权重数据写入磁盘：`weight_<hash>` 或 `weight_combined`
   - 设置 OpDesc 属性：`location`（文件路径）、`offset`（偏移）、`length`（长度）

2. **ChangeFilePath**：编译完成后将权重文件从临时目录移到 `<om_dir>/weight/`

3. **结果**：生成 `.om` 文件（含 FileConstant 节点属性）+ `weight/` 权重文件目录

---

## 1. OM 反序列化（加载期第一步）

**入口**：`DavinciModel::Init` → OM 文件 → 内存图

核心：Protobuf 从 OM 文件的 MODEL_DEF 分区反序列化出 ComputeGraph，各个 FileConstant 节点的属性（location、offset、length）被完整保留。

**关键结果**：内存中的每个 FileConstant OpDesc 包含编译期设置的三个属性。

---

## 2. 关键数据结构

### 2.1 运行时参数结构

```cpp
// task_info.h:183
struct RuntimeParam {
  // ★ 核心映射表：逻辑偏移 → 设备内存物理地址
  std::map<int64_t, uintptr_t> fileconstant_addr_mapping;

  // 其他字段...
  uint32_t graph_id;
  uint64_t session_id;
  // ...
};
```

**作用**：在 kernel 分发时，直接通过逻辑偏移查询设备地址。

### 2.2 DavinciModel 成员变量

```cpp
// davinci_model.h
class DavinciModel {
  // ★ file_id → 绝对路径的映射（来自运行时选项 ge.exec.value_bins）
  std::map<std::string, std::string> file_id_and_path_map_;

  // ★ 外置权重文件所在目录（如 <om_dir>/weight/）
  std::string file_constant_weight_dir_;

  // ★ 用户通过 aclmdlSetExternalWeightAddress 提供的设备内存
  // key: file_name, value: {file_name, device_addr, size}
  std::map<std::string, FileConstantMem> file_constant_user_device_mems_;

  // ★ Combined 模式下的智能指针（管理整块权重内存）
  std::unique_ptr<void, std::function<void(void*)>> external_weight_combined_mem_addr_;

  // 内存统计
  struct {
    uint64_t alloc_size;  // 已分配外置权重内存大小
  } dev_mem_statistic_;
};
```

### 2.3 VarManager 状态表

```cpp
// graph_var_manager.h (VarResource 内)
std::map<uint32_t, std::set<std::string>> var_is_instance_;
//      ↑ device_id        ↑ 已就绪的节点名集合

// 当 SetVarIsReady(node_name) 被调用时，
// node_name 被加入到 var_is_instance_[device_id]
```

**作用**：标记某个节点的数据是否已加载到设备。

---

## 3. 加载期完整流程

### 3.1 入口：DavinciModel::Init

```cpp
// davinci_model.cc:1108
Status DavinciModel::Init(const ModelParam &param) {

  // [L1151] 解析运行时选项，构建 file_id → path 映射
  GE_CHK_STATUS_RET(
      FileConstantUtils::GetFileIdToPathMapFromOption(file_id_and_path_map_)
  );
  // file_id_and_path_map_ 现在包含运行时传入的所有 file_id 映射

  // [L1171-1173] 分配其他类型的内存（权重、特征图）
  GE_CHK_STATUS_RET(InitWeightMem());
  GE_CHK_STATUS_RET(InitFeatureMapAndP2PMem());

  // [L1177] ★ 关键：处理 FileConstant 节点的内存分配和初始加载
  GE_CHK_STATUS_RET(PreProcessFileConstants(compute_graph, param));

  // [L1197] ★ 关键：多线程初始化节点（包括延迟加载 FileConstant 数据）
  GE_CHK_STATUS_RET(InitNodes(compute_graph));

  // ...
}
```

---

### 3.2 PreProcessFileConstants：分配内存和检测模式

**位置**：`davinci_model.cc:1848`

#### 阶段 1：遍历节点，检测 Combined vs Individual 模式

```cpp
Status DavinciModel::PreProcessFileConstants(
    const ComputeGraphPtr &compute_graph,
    const ModelParam &param) {

  // [L1849] 刷新相对路径为绝对路径
  SetExternalPath(compute_graph);

  bool is_weight_combined = false;
  std::string combined_weight_file;
  std::map<NodePtr, std::pair<size_t, int64_t>> node_to_offset_and_size;

  // [L1857-1860] 遍历所有节点
  for (size_t i = 0UL; i < nodes.size(); ++i) {
    // ProcessFileConstantNode：
    // ├─ 跳过非 FILECONSTANT 节点
    // ├─ 从 OpDesc 读取编译期设置的 location/offset/length
    // ├─ 检测：所有节点都指向同一文件？ → combined = true
    // │         不同节点指向不同文件？ → combined = false
    // └─ 记录 node → (offset, size) 映射
    ProcessFileConstantNode(nodes.at(i), param, ...,
                           is_weight_combined,
                           combined_weight_file,
                           node_to_offset_and_size);
  }

  // [L1862-1866] 根据模式分别处理
  if (is_weight_combined) {
    HandleCombinedWeights(node_to_offset_and_size, combined_weight_file);
  } else {
    HandleIndividualWeights(node_to_offset_and_size);
  }
}
```

#### 阶段 2a：Combined 模式 → 立即读文件

**情况**：所有 FileConstant 节点都指向同一个权重文件

```cpp
// davinci_model.cc:1750
Status DavinciModel::HandleCombinedWeights(
    const std::map<NodePtr, std::pair<size_t, int64_t>> &node_to_offset_and_size,
    const std::string &combined_weight_file) {

  // Step 1：检查用户是否提供了内存
  void *real_dev_addr = nullptr;
  bool is_user_mem = false;
  int64_t file_size = 0;

  AllocateCombinedWeightMemory(combined_weight_file, real_dev_addr, file_size, is_user_mem);

  // AllocateCombinedWeightMemory 内部：
  // ├─ if (用户提供内存):
  // │     real_dev_addr = file_constant_user_device_mems_[...].device_addr
  // │     (不读文件)
  // │
  // └─ else:
  //     ├─ MallocFileConstantMem(file_size) → HBM 分配
  //     │   使用 MemManager::MallocMemory(RT_MEMORY_HBM)
  //     │
  //     ├─ CopyOneWeightFromFileWithFilehandler()  ← ★ 立即读文件
  //     │   ├─ ifstream::open(combined_weight_file)
  //     │   ├─ ifstream::seekg(0)
  //     │   └─ loop {
  //     │       read(buffer, 10MB)
  //     │       rtMemcpy(device_addr, buffer, size, HOST_TO_DEVICE)
  //     │     }
  //     │
  //     └─ 整个文件现已在设备内存中

  // Step 2：建立地址映射
  MapNodeAddressesToCombinedWeight(
      node_to_offset_and_size,
      real_dev_addr,
      file_size,
      combined_weight_file
  );

  // MapNodeAddressesToCombinedWeight 内部：
  // ├─ for each node in node_to_offset_and_size:
  // │   ├─ weight_offset = node.first  (权重在文件中的偏移)
  // │   ├─ 逻辑偏移 = op_desc->GetOutputOffset()[0]
  // │   │
  // │   ├─ runtime_param_.fileconstant_addr_mapping[逻辑偏移]
  // │   │       = base_addr + weight_offset
  // │   │         ↑           ↑
  // │   │      设备基址   文件中的偏移
  // │   │
  // │   └─ VarManager::SetVarIsReady(node_name)  ← 标记已就绪
  // │       现在 IsVarReady 返回 true
  // │
  // └─ 结果：所有节点的地址都在 fileconstant_addr_mapping 中
  //         所有节点都标记为就绪（IsVarReady = true）

  // Step 3：保存智能指针（自动释放）
  external_weight_combined_mem_addr_ =
      std::unique_ptr<void, std::function<void(void*)>>(
          const_cast<void*>(real_dev_addr),
          [...](void* ptr) {  // deleter
            if (!is_user_mem) {
              MemManager::FreeMemory(ptr);  // 模型卸载时自动释放
            }
          }
      );
}
```

**关键点**：
- ✓ 文件已读入设备内存
- ✓ 地址映射已填充
- ✓ VarManager 标记为已就绪
- ✓ InitNodes 中会直接跳过这些节点

#### 阶段 2b：Individual 模式 → 仅分配内存

**情况**：不同 FileConstant 节点指向不同权重文件

```cpp
// davinci_model.cc:1802
Status DavinciModel::HandleIndividualWeights(
    const std::map<NodePtr, std::pair<size_t, int64_t>> &node_to_offset_and_size) {

  for (const auto &item : node_to_offset_and_size) {
    const auto &op_desc = item.first->GetOpDesc();
    const auto &tensor_desc = op_desc->GetOutputDescPtr(0U);
    int64_t weights_size = 0;
    TensorUtils::GetTensorSizeInBytes(*tensor_desc, weights_size);

    // Step 1：检查用户是否为该节点提供了内存
    void *user_device_mem = nullptr;
    GetUserDeviceMemForFileConstant(op_desc, weights_size, user_device_mem);

    if (user_device_mem != nullptr) {
      // 用户提供内存 → 直接使用，标记就绪，跳过
      runtime_param_.fileconstant_addr_mapping[v_output_offset[0]]
          = reinterpret_cast<uintptr_t>(user_device_mem);
      VarManager::Instance(session_id_)->SetVarIsReady(op_desc->GetName(), *tensor_desc, device_id_);
      continue;
    }

    // Step 2：GE 分配内存
    const auto alloc_size = item.second.second;  // 权重大小
    const uintptr_t real_dev_addr =
        static_cast<uintptr_t>(PtrToValue(
            MallocFileConstantMem(static_cast<size_t>(alloc_size))
        ));
    // MallocFileConstantMem 内部：
    // └─ MemManager::MallocMemory(purpose="fileconstant memory", size, device_id)
    //    → 从 HBM 分配独立的内存块

    if (real_dev_addr == 0U) {
      return ACL_ERROR_GE_MEMORY_ALLOCATION;
    }

    // Step 3：记录地址映射
    const int64_t orig_output_offset = v_output_offset[0];
    runtime_param_.fileconstant_addr_mapping[orig_output_offset] = real_dev_addr;

    // Step 4：更新统计
    dev_mem_statistic_.alloc_size += static_cast<uint64_t>(alloc_size);

    // ★ 关键：NOT 调用 SetVarIsReady
    // VarManager 中该节点仍为未就绪状态
    // 这决定了 InitNodes 中该节点会被处理
  }
}
```

**关键点**：
- ✓ 内存已分配
- ✓ 地址映射已填充
- ✗ VarManager 未标记为就绪（IsVarReady = false）
- ✗ 文件未读
- → InitNodes 中会处理这些节点

---

### 3.3 InitNodes：并发初始化

**位置**：`davinci_model.cc:1955`

```cpp
Status DavinciModel::InitNodes(const ComputeGraphPtr &compute_graph) {
  const auto &nodes = compute_graph->GetAllNodes();
  std::vector<NodePtr> nodes_init_by_thread;

  // Step 1：筛选需要初始化的节点
  for (const auto &node : nodes) {
    const auto &op_desc = node->GetOpDesc();
    const auto op_type = op_desc->GetType();

    if ((op_type == FILECONSTANT) || (op_type == CONSTANTOP)) {

      // ★ 检查 VarManager 状态
      if (op_type == FILECONSTANT &&
          VarManager::Instance(session_id_)->IsVarReady(
              node->GetName(),
              op_desc->GetOutputDesc(0U),
              device_id_)) {
        // Combined 模式：IsVarReady = true
        // → 数据已在设备，跳过
        continue;
      }

      // Individual 模式或其他节点类型
      // → 加入待初始化队列
      nodes_init_by_thread.emplace_back(node);
      continue;
    }

    // 其他节点类型初始化...
  }

  // Step 2：启动线程池并发处理
  ThreadPool thread_pool("ge.fileconst", kDefaultThreadNum, false);

  for (const auto &node : nodes_init_by_thread) {
    auto fut = thread_pool.commit([...] {
      const auto &op_desc = node->GetOpDesc();
      const auto op_type = op_desc->GetType();

      if (op_type == FILECONSTANT) {
        // ★ Individual 模式的文件读取在这里发生
        GE_CHK_STATUS_RET_NOLOG(InitFileConstant(node));
      } else if (op_type == CONSTANTOP) {
        // ...
      }
    });
  }

  // 等待所有线程完成
  thread_pool.wait();
}
```

#### InitFileConstant：读文件、拷贝到设备

```cpp
// davinci_model.cc:7331
Status DavinciModel::InitFileConstant(const NodePtr &node) {
  const auto &op_desc = node->GetOpDesc();

  // Step 1：再次检查是否已就绪（以防万一）
  if (VarManager::Instance(session_id_)->IsVarReady(...)) {
    // 已就绪，直接返回
    return SUCCESS;
  }

  // Step 2：从地址映射表中获取设备指针
  const auto v_output_addr = ModelUtils::GetOutputAddrs(runtime_param_, op_desc);
  //                         ↓
  // ModelUtils::GetOutputAddrs 内部：
  //   const auto iter = model_param.fileconstant_addr_mapping.find(v_output_offset[i]);
  //   if (iter != end) {
  //     return iter->second;  ← 预分配的设备地址
  //   }

  // Step 3：从 OpDesc 属性读取文件路径和偏移
  std::string file_path;
  size_t offset = 0U;
  size_t length = 0U;

  GE_CHK_STATUS_RET(
      FileConstantUtils::GetFilePath(
          op_desc,
          file_id_and_path_map_,  // 运行时选项中的 file_id 映射
          file_path,              // ← 编译期设置的路径
          offset,                 // ← 编译期设置的偏移
          length                  // ← 编译期设置的长度
      )
  );

  // GetFilePath 的三层优先级：
  // ├─ 优先级 1：location（编译期直接写入的绝对路径）
  // ├─ 优先级 2：file_path（IR 属性）
  // └─ 优先级 3：file_id（通过运行时映射表查询）

  // Step 4：★ 关键：读文件并拷贝到设备
  size_t left_size = static_cast<size_t>(weight_size);
  const size_t file_length = (length == 0U ? weight_size : length);

  GE_CHK_STATUS_RET(
      FileConstantUtils::CopyOneWeightFromFile(
          v_output_addr[0U],  // ← 预分配的设备地址
          file_path,          // ← 编译期设置的文件路径
          offset,             // ← 编译期设置的文件偏移
          file_length,        // ← 编译期设置的权重长度
          left_size
      )
  );

  // CopyOneWeightFromFile 内部：
  // ├─ const std::string real_path = RealPath(file_path);
  // ├─ std::ifstream ifs(real_path, std::ifstream::binary);
  // ├─ ifs.seekg(static_cast<int64_t>(offset), ifs.beg);
  // └─ loop {
  //     ifs.read(buffer, kBlockSize);  // 10MB per block
  //     rtMemcpy(device_addr, buffer, copy_len, RT_MEMCPY_HOST_TO_DEVICE);
  //   }

  // Step 5：标记为就绪
  VarManager::Instance(session_id_)->SetVarIsReady(
      op_desc->GetName(),
      *tensor_desc,
      device_id_
  );

  return SUCCESS;
}
```

**关键点**：
- ✓ 从 PreProcessFileConstants 分配的设备地址中读取指针
- ✓ 从 OpDesc 属性中读取编译期设置的文件路径和偏移
- ✓ 逐块读文件并 DMA 到设备
- ✓ 标记为就绪

---

### 3.4 模式对比：时间线

```
┌─ Combined 模式时间线 ────────────────────────┐
│                                             │
│ PreProcessFileConstants                     │
│ ├─ 检测出 combined = true                   │
│ ├─ HandleCombinedWeights:                   │
│ │  ├─ MallocFileConstantMem(整个文件大小)  │
│ │  ├─ CopyOneWeightFromFile() ← 读整个文件 │
│ │  ├─ 地址映射已填充                       │
│ │  └─ SetVarIsReady ✓（全部标记就绪）      │
│ │                                           │
│ InitNodes                                   │
│ └─ if IsVarReady: continue  ← 直接跳过     │
│                                             │
├─────────────────────────────────────────────┤

┌─ Individual 模式时间线 ──────────────────────┐
│                                             │
│ PreProcessFileConstants                     │
│ ├─ 检测出 combined = false                  │
│ ├─ HandleIndividualWeights:                 │
│ │  ├─ for each node:                        │
│ │  │  ├─ MallocFileConstantMem(该节点大小) │
│ │  │  ├─ 地址映射已填充                    │
│ │  │  └─ NOT SetVarIsReady（保持未就绪）   │
│ │                                          │
│ InitNodes                                  │
│ └─ ThreadPool.commit([this node] {          │
│     if !IsVarReady:                         │
│       InitFileConstant(node)               │
│         ├─ GetOutputAddrs → 预分配地址    │
│         ├─ GetFilePath → 文件路径         │
│         ├─ CopyOneWeightFromFile() ← 读   │
│         └─ SetVarIsReady ✓               │
│   });  ← 所有节点并发执行                │
│                                           │
└───────────────────────────────────────────┘
```

---

## 4. 运行时地址查询：GetOutputAddrs / GetInputDataAddrs

**位置**：`model_utils.cc:806`, `model_utils.cc:617`

kernel 分发时，需要获取输入/输出的设备地址。**FileConstant 有特殊的优先级处理**：

```cpp
// model_utils.cc:806
std::vector<void*> GetOutputAddrs(const RuntimeParam &model_param, ...) {
  for (size_t i = 0U; i < outputs_size; ++i) {
    const auto iter = model_param.fileconstant_addr_mapping.find(v_output_offset[i]);

    // ★ Step 1：优先检查 fileconstant_addr_mapping
    if (iter != model_param.fileconstant_addr_mapping.end()) {
      // 找到 → 直接返回，跳过所有其他检查
      v_output_data_addr.push_back(reinterpret_cast<void *>(iter->second));
      mem_type.push_back(kConstantMemType);
      continue;  // ← 立即返回，不检查后续
    }

    // ★ Step 2：检查 VarManager（变量）
    const bool is_check_var_manager = (...);
    if (is_check_var_manager &&
        (VarManager::Instance(session_id)->IsVarAddr(...))) {
      // 变量地址
      v_output_data_addr.push_back(variable_addr);
      mem_type.push_back(kVarMemType);
      continue;
    }

    // ★ Step 3：常规内存类型
    RefreshAddressByMemType(model_param, node_mem_info, mem_addr);
    v_output_data_addr.push_back(mem_addr);
    mem_type.push_back(memory_type);
  }
}
```

**关键点**：
- ✓ 查询时直接从 `fileconstant_addr_mapping` 取地址，一步到位
- ✓ 不涉及 VarManager 的查询（VarManager 只在加载流程中使用）
- ✓ 优先级最高，找到立即返回
- ✓ 内存类型标记为 `kConstantMemType`（只读）

---

## 5. VarManager 的真正角色

VarManager 的 `IsVarReady/SetVarIsReady` **与地址查询无关**，只是用于**流程控制**：

```
加载流程：
├─ PreProcessFileConstants
│  ├─ Combined：读文件完成 → SetVarIsReady = true
│  └─ Individual：仅分配内存 → NOT SetVarReady
│
├─ InitNodes
│  ├─ if IsVarReady = true: continue（Combined 跳过）
│  └─ else: 加入队列处理（Individual）
│
└─ InitFileConstant
   ├─ if IsVarReady: return（已就绪）
   ├─ else: 读文件 + 拷贝
   └─ SetVarIsReady = true

运行时地址查询：
└─ GetOutputAddrs/GetInputDataAddrs
   └─ fileconstant_addr_mapping.find()
      ↑ 与 VarManager 无关，直接查表
```

---

## 6. 内存管理总结

### Combined 模式

```
内存分配：PreProcessFileConstants
  └─ HandleCombinedWeights
     ├─ 用户提供 → 直接用
     └─ 否则 → MallocFileConstantMem(整个文件大小)
        → MemManager::MallocMemory(HBM)
        → 单块设备内存

地址映射：
  └─ fileconstant_addr_mapping[offset_i] = base_addr + file_offset_i
     ↑ 多个节点指向同一块内存的不同位置

文件拷贝：PreProcessFileConstants
  └─ 立即读整个文件到设备

数据就绪：
  └─ SetVarIsReady = true

释放：模型卸载
  └─ external_weight_combined_mem_addr_ 智能指针自动释放
```

### Individual 模式

```
内存分配：PreProcessFileConstants
  └─ HandleIndividualWeights
     ├─ 对每个节点：
     │  ├─ 用户提供 → 直接用，标记就绪
     │  └─ 否则 → MallocFileConstantMem(该节点大小)
     │           MemManager::MallocMemory(HBM)
     │           多个独立的设备内存块
     │
     └─ NOT SetVarIsReady

地址映射：
  └─ fileconstant_addr_mapping[offset_i] = dev_addr_i
     ↑ 每个节点的独立地址

文件拷贝：InitNodes
  └─ 多线程并发
     ├─ Thread 1: 读 node1 的文件
     ├─ Thread 2: 读 node2 的文件
     └─ Thread 3: 读 node3 的文件

数据就绪：InitFileConstant
  └─ SetVarIsReady = true（逐个完成）

释放：模型卸载
  └─ FreeFileConstantMem
     ├─ 遍历 fileconstant_addr_mapping
     ├─ 用户内存 → 跳过
     └─ GE 内存 → MemManager::FreeMemory
```

---

## 7. 关键数据流

```
编译期写入 OpDesc 属性
└─ ATTR_NAME_LOCATION = "weight_abc123"
   ATTR_NAME_OFFSET = 0
   ATTR_NAME_LENGTH = 1048576

         ↓ OM 文件落盘

加载期：OM 反序列化
└─ OpDesc 属性恢复到内存

PreProcessFileConstants
├─ GetFilePath(OpDesc) 读取三个属性
├─ ProcessFileConstantNode 检测模式
└─ HandleCombinedWeights / HandleIndividualWeights
   ├─ 分配内存
   ├─ 填充 fileconstant_addr_mapping
   └─ 有时立即读文件（Combined）

InitNodes（Individual）
├─ InitFileConstant(node)
├─ GetFilePath(OpDesc) 再次读取三个属性
├─ CopyOneWeightFromFile(file_path, offset, length)
│   ↑ 使用编译期属性定位权重数据
└─ 拷贝到设备

kernel 分发
├─ ModelUtils::GetOutputAddrs(op_desc)
├─ fileconstant_addr_mapping.find()
│   ↑ 查询预分配的设备地址（一步到位）
└─ kernel 执行时使用该地址
```

---

## 7.5 时序图：Combined 模式

```mermaid
sequenceDiagram
    participant Init as DavinciModel::Init
    participant Pre as PreProcessFileConstants
    participant Handle as HandleCombinedWeights
    participant Alloc as AllocateCombinedWeightMemory
    participant Copy as CopyOneWeightFromFile
    participant Map as MapNodeAddressesToCombinedWeight
    participant Var as VarManager
    participant InitN as InitNodes
    participant Kernel as kernel执行

    Init->>Init: [L1151] GetFileIdToPathMapFromOption
    Note over Init: file_id_and_path_map_ 已准备

    Init->>Pre: [L1177] PreProcessFileConstants
    Pre->>Pre: ProcessFileConstantNode × N
    Note over Pre: 检测：所有Node都指向同一文件<br/>is_weight_combined = true

    Pre->>Handle: HandleCombinedWeights
    Handle->>Alloc: AllocateCombinedWeightMemory

    Alloc->>Alloc: MallocFileConstantMem(整个文件大小)
    Note over Alloc: 分配: 0x100000000 (10MB)

    Alloc->>Copy: CopyOneWeightFromFile
    Copy->>Copy: ifstream::open("weight_combined")<br/>ifstream::seekg(0)<br/>loop: read(10MB) + rtMemcpy
    Note over Copy: 整个文件读入设备内存 ✓<br/>0x100000000 现在包含全部权重

    Alloc-->>Handle: real_dev_addr = 0x100000000

    Handle->>Map: MapNodeAddressesToCombinedWeight
    Map->>Map: for each node:<br/>fileconstant_addr_mapping[offset] = base + file_offset
    Note over Map: 映射表填充:<br/>Node1: [100] = 0x100000000<br/>Node2: [200] = 0x100300000<br/>Node3: [300] = 0x100700000

    Map->>Var: SetVarIsReady(Node1/2/3)
    Note over Var: IsVarReady = true (全部标记就绪)

    Handle-->>Pre: ✓ 完成
    Pre-->>Init: ✓ 完成

    Init->>InitN: [L1197] InitNodes
    InitN->>InitN: for each FileConstant node:<br/>IsVarReady = true?
    Note over InitN: 所有 FileConstant 节点:<br/>IsVarReady = true → continue(跳过)

    InitN-->>Init: ✓ 完成，所有权重在设备

    Kernel->>Kernel: kernel分发时
    Kernel->>Kernel: GetOutputAddrs(OpDesc)<br/>fileconstant_addr_mapping.find(offset)
    Note over Kernel: 直接查表得到设备地址 ✓
```

---

## 7.6 时序图：Individual 模式

```mermaid
sequenceDiagram
    participant Init as DavinciModel::Init
    participant Pre as PreProcessFileConstants
    participant Handle as HandleIndividualWeights
    participant Alloc as MallocFileConstantMem
    participant Var as VarManager
    participant InitN as InitNodes
    participant Pool as ThreadPool
    participant T1 as Thread1
    participant T2 as Thread2
    participant T3 as Thread3
    participant Copy as CopyOneWeightFromFile
    participant Kernel as kernel执行

    Init->>Init: [L1151] GetFileIdToPathMapFromOption
    Note over Init: file_id_and_path_map_ 已准备

    Init->>Pre: [L1177] PreProcessFileConstants
    Pre->>Pre: ProcessFileConstantNode × N
    Note over Pre: 检测：各Node指向不同文件<br/>is_weight_combined = false

    Pre->>Handle: HandleIndividualWeights

    Handle->>Alloc: for Node1: MallocFileConstantMem(2MB)
    Alloc-->>Handle: 0x200000000
    Handle->>Handle: fileconstant_addr_mapping[100] = 0x200000000

    Handle->>Alloc: for Node2: MallocFileConstantMem(3MB)
    Alloc-->>Handle: 0x300000000
    Handle->>Handle: fileconstant_addr_mapping[200] = 0x300000000

    Handle->>Alloc: for Node3: MallocFileConstantMem(5MB)
    Alloc-->>Handle: 0x400000000
    Handle->>Handle: fileconstant_addr_mapping[300] = 0x400000000

    Note over Handle: ★ NOT SetVarReady<br/>IsVarReady = false(保持未就绪)

    Handle-->>Pre: ✓ 完成
    Pre-->>Init: ✓ 完成

    Init->>InitN: [L1197] InitNodes
    InitN->>InitN: for each FileConstant node:<br/>IsVarReady = false?
    Note over InitN: 所有 FileConstant 节点:<br/>IsVarReady = false → 加入待处理队列

    InitN->>Pool: ThreadPool.commit(×3)

    Pool->>T1: InitFileConstant(Node1)
    Pool->>T2: InitFileConstant(Node2)
    Pool->>T3: InitFileConstant(Node3)

    par 并发执行
        T1->>T1: GetOutputAddrs → 0x200000000
        T1->>T1: GetFilePath → "weight_abc123", offset=0, length=2MB
        T1->>Copy: CopyOneWeightFromFile(2MB)
        Copy->>Copy: read + rtMemcpy → 权重写入0x200000000 ✓
        T1->>Var: SetVarIsReady(Node1)

        T2->>T2: GetOutputAddrs → 0x300000000
        T2->>T2: GetFilePath → "weight_def456", offset=0, length=3MB
        T2->>Copy: CopyOneWeightFromFile(3MB)
        Copy->>Copy: read + rtMemcpy → 权重写入0x300000000 ✓
        T2->>Var: SetVarIsReady(Node2)

        T3->>T3: GetOutputAddrs → 0x400000000
        T3->>T3: GetFilePath → "weight_ghi789", offset=0, length=5MB
        T3->>Copy: CopyOneWeightFromFile(5MB)
        Copy->>Copy: read + rtMemcpy → 权重写入0x400000000 ✓
        T3->>Var: SetVarIsReady(Node3)
    end

    Pool->>InitN: wait() - 所有线程完成
    InitN-->>Init: ✓ 完成，所有权重在设备

    Kernel->>Kernel: kernel分发时(多次)
    Kernel->>Kernel: GetOutputAddrs(OpDesc)
    Note over Kernel: 每次查表得到对应设备地址 ✓<br/>Node1 → 0x200000000<br/>Node2 → 0x300000000<br/>Node3 → 0x400000000
```

---

## 8. 快速参考表

| 时间点 | Combined 模式 | Individual 模式 |
|---|---|---|
| **PreProcessFileConstants** | 读文件 + 分配内存 + 填充映射 + SetVarReady | 仅分配内存 + 填充映射 |
| **InitNodes** | 跳过（IsVarReady=true） | 处理（IsVarReady=false） |
| **InitFileConstant** | 不执行 | 执行：读文件 + 拷贝 + SetVarReady |
| **文件读取并发** | 不涉及 | 多线程并发读多个文件 |
| **内存块数** | 1 | 每个节点 1 个 |
| **VarManager 作用** | 标记流程状态 | 标记流程状态 |
| **地址查询方式** | fileconstant_addr_mapping 直接查表 | fileconstant_addr_mapping 直接查表 |

---

## 9. 关键文件位置

| 功能 | 文件 | 行号 |
|---|---|---|
| Init 入口 | davinci_model.cc | 1108 |
| GetFileIdToPathMapFromOption | davinci_model.cc | 1151 |
| PreProcessFileConstants | davinci_model.cc | 1177, 1848 |
| ProcessFileConstantNode | davinci_model.cc | 1600 |
| HandleCombinedWeights | davinci_model.cc | 1750 |
| HandleIndividualWeights | davinci_model.cc | 1802 |
| InitNodes | davinci_model.cc | 1197, 1955 |
| InitFileConstant | davinci_model.cc | 7331 |
| MallocFileConstantMem | davinci_model.cc | 8017 |
| FreeFileConstantMem | davinci_model.cc | 8064 |
| GetOutputAddrs | model_utils.cc | 806 |
| GetInputDataAddrs | model_utils.cc | 617 |
| GetFilePath | file_constant_utils.cc | 197 |
| CopyOneWeightFromFile | file_constant_utils.cc | 180 |
| VarManager::SetVarIsReady | graph_var_manager.cc | 1081 |
| VarManager::IsVarReady | graph_var_manager.cc | 1096 |

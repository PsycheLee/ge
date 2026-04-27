# SRS: aicore args_formate 补充适配

## 1. 概述

OM2 已适配部分 args_format, 本方案拟全面支持离线场景的 aicore task下发。

## 2. aicore task下发核心流程分析

### 2.1 核心业务流程

**ParseTaskRunParam**:
1. 解析 args_format
2. 计算 input_data_addrs, output_data_addrs, workspaces_addrs

**Init**:
1. AssembleIoByArgsFormat: 组装 args
   - INPUT_INSTANCE (已支持)
   - OUTPUT_INSTANCE (已支持)
   - INPUT_DESC (已支持)
   - OUTPUT_DESC (已支持)
   - INPUT (已支持)
   - OUTPUT (已支持)
   - WORKSPACE (已支持)
   - HIDDEN_INPUT
   - TILING (已实现)
   - OVERFLOW_ADDR
   - PLACEHOLDER (已支持)
   - OP_TYPE
   - TILING_CONTEXT
   - CUSTOM_VALUE (已支持)
   - FFTS_ADDR (已实现)
   - EVENT_ADDR (已实现)
2. InitTVMTask

**Distribute**:
1. KernelLaunch: 下发 task

### 2.2 函数解析

1. **AssembleIoByArgsFormat-HIDDEN_INPUT**
   - 区分 HCOM 还是 TILEFWK (已确认下线但代码还在)
   - 对于 TILEFWK, 调用 GetTileFwkHiddenInputs() 获取 context_addrs
   - 将 context_addrs[ir_idx] 组装进 args

2. **AssembleIoByArgsFormat-TILING** (mix 场景)
   - 获取 run_info 并拷贝 tiling_data 到 tiling_data_addr_ (is_soft_sync_op_ 适配算力切分，暂不支持)
   - 将 tiling_data_addr_ 组装进 args

3. **AssembleIoByArgsFormat-OVERFLOW_ADDR**
   - 该接口配合 dfx 使用，需要一个 addr 组装进 args，set 接口目前看没被使用

4. **AssembleIoByArgsFormat-OP_TYPE** (tiling 下沉相关)
   - 获取 _tiling_context_addr
   - 将 _tiling_context_addr 的 op_type_addr 组装进 args

5. **AssembleIoByArgsFormat-TILING_CONTEXT**
   - tiling 下沉相关流程

6. **AssembleIoByArgsFormat-FFTS_ADDR**
   - 调用 aclrtGetHardwareSyncAddr() 获取 Cube Core、Vector Core 之间的同步地址
   - 将地址组装进 args

7. **AssembleIoByArgsFormat-EVENT_ADDR**
   - ir_idx 作为 mem_event_id
   - 维护 mem_event_id_mem_map_, 存储 mem_event_id 与动态分配地址的关系

---

## 3. OM2 适配方案

共需适配 TILING、FFTS_ADDR、EVENT_ADDR 三部分。

### 3.0 整体架构


1. **整体架构图**：展示从 GeModel 输入到生成多个 .cc 文件的完整流程

```mermaid
flowchart TB
    subgraph Input["输入"]
        GeModel[GeModel<br/>编译后的计算图<br/>+ TaskDef 列表]
    end

    subgraph Builder["Om2CodegenModelBuilder"]
        direction TB
        B1[BuildModelInfo<br/>提取运行时资源、IO、<br/>内核注册等基本信息]
        B2[CreateTaskCodeBuilders<br/>为每个 TaskDef 创建<br/>对应的 TaskCodeBuilder]
        B3[BuildTaskSemantics<br/>调用每个 TaskCodeBuilder::Contribute<br/>收集语义]
        B4[AggregateArgsTable<br/>聚合 args_table<br/>计算 host_args_offsets]

        GeModel --> B1
        B1 --> B2
        B2 --> B3
        B3 --> B4
    end

    subgraph Generator["ProgramGenerator"]
        direction TB
        G1[调用每个 TaskCodeBuilder]
        G2[RenderDistribution<br/>生成执行代码<br/>调用 RT API、内存分配等]
        G3[RenderDistHelper<br/>生成辅助函数<br/>如 GetEventIdAddr]
        G4[使用 FileCodeGenerator<br/>生成各个文件]

        B4 --> G1
        G1 --> G2
        G2 --> G3
        G3 --> G4
    end

    subgraph TaskBuilders["TaskCodeBuilder"]
        direction LR
        T1[KernelTaskCodeBuilder<br/>支持:<br/>- TILING<br/>- FFTS_ADDR<br/>- EVENT_ADDR]
    end

    subgraph Output["输出: 生成的 C++ 代码文件"]
        direction TB
        F1[interface_file_code.cc<br/>- Om2Model 类定义<br/>- Om2ArgsTable 类定义<br/>- 类型定义]
        F2[load_and_run_file_code.cc<br/>- Load 方法<br/>- Run/RunAsync 方法<br/>- 任务执行流程]
        F3[args_manager_file_code.cc<br/>- Om2ArgsTable 类实现<br/>- ArgsTable 初始化<br/>- host_args 布局]
        F4[kernel_reg_file_code.cc<br/>- 内核函数注册<br/>- aclrtBinaryLoadFromData<br/>- func_handle 管理]
        F5[resources_file_code.cc<br/>- 资源管理<br/>- stream/event 创建销毁<br/>- 内存管理]
    end

    subgraph Compile["编译"]
        Compiled[可执行模型文件]
    end

    TaskBuilders -.-> Builder
    F4 -.-> G4
    F5 -.-> G4

    GeModel --> Builder
    Builder --> TaskBuilders
    TaskBuilders --> Generator
    Generator --> Output
    Output --> Compile
```

2. **aicore 算子的业务逻辑和渲染逻辑**

```mermaid
flowchart TB
    subgraph Start["TaskDef 输入"]
        TaskDef[KernelTaskDef]
        OpDesc[OpDesc<br/>包含 args_format 等属性]
    end

    subgraph Contribute["Contribute 阶段<br/>编译时语义收集"]
        direction TB
        C1[FillTaskSemanticHeader<br/>填充 op_index, op_name, stream_id]
        C2[判断任务类型]
        
        subgraph TaskType["区分任务类型"]
            direction LR
            T1[AllKernelTask]
            T2[AICPU Task]
            T3[AICore Task]
        end

        C3[解析输入输出地址<br/>ResolveWorkspaceAddrs<br/>ResolveInputAddrs<br/>ResolveOutputAddrs]
        C4[构建 LaunchSemantic]

        TaskDef --> C1
        C1 --> C2
        C2 --> TaskType
        TaskType --> C3
        C3 --> C4
    end

    subgraph BuildArgs["BuildOrderedArgValuesForAicore<br/>构建 ordered_arg_values"]
        direction TB
        B1{args_format 空?}

        subgraph EmptyFormat["空 args_format 处理"]
            direction TB
            E1[添加 input_addrs]
            E2[添加 output_addrs<br/>跳过非 materialized]
            E3[添加 workspace_addrs]
            E4{有 tiling?}
            E5{有 overflow?}
            E6[添加 tiling semantic]
            E7[添加 overflow semantic]
            E8[创建 args_table_entry]
            
            E1 --> E2 --> E3 --> E4 --> E6
            E4 -->|是| E6 --> E7
            E4 -->|否| E8
            E6 --> E8
            E7 --> E8
        end

        subgraph CustomFormat["自定义 args_format 处理"]
            direction TB
            CF1[ParseArgsFormat<br/>解析 args_format 字符串]
            CF2[遍历 ArgDesc 列表]
            CF3{ArgDesc 类型}
            
            subgraph ArgTypes["根据类型调用不同方法"]
                direction LR
                AT1[INPUT_INSTANCE/OUTPUT_INSTANCE]
                AT2[INPUT_DESC/OUTPUT_DESC]
                AT3[HIDDEN_INPUT]
                AT4[TILING]
                AT5[OP_TYPE]
                AT6[TILING_CONTEXT]
                AT7[PLACEHOLDER]
                AT8[CUSTOM_VALUE]
                AT9[FFTS_ADDR]
                AT10[EVENT_ADDR]
            end

            CF4[AppendOrderedInputOutputByInstanceIndex]
            CF5[AppendOrderedShapeInfo]
            CF6[CopyTilingDataIfNeeded]
            CF7[AppendOrderedArgsByFormat]
            CF8[AppendShapeInfoOrderedArgs]
            CF9[FillLevel1DescTargetOffsets]
            
            CF1 --> CF2 --> CF3
            CF3 --> ArgTypes
            
            AT1 --> CF4
            AT2 --> CF5
            AT3 --> CF4
            AT4 --> CF6
            AT5 --> CF4
            AT6 --> CF4
            AT7 --> CF4
            AT8 --> CF4
            AT9 --> CF7
            AT10 --> CF7
            
            CF4 -.-> CF7
            CF5 -.-> CF8
            CF6 -.-> CF7
            CF7 --> CF8 --> CF9
        end

        B1 -->|是| EmptyFormat
        B1 -->|否| CustomFormat
    end

    subgraph Semantic["生成语义数据"]
        direction TB
        S1[KernelTaskSemantic<br/>task_type, kernel_type, launch 等]
        S2[ordered_arg_values<br/>AddrSemantic 列表]
        S3[args_table_entry<br/>table_index, args_size, host_offset]
        S4[materialized_output_indices<br/>需要物化的 output 索引]
        S5[input_addrs<br/>input 地址列表]
        S6[output_addrs<br/>output 地址列表]
        S7[workspace_addrs<br/>workspace 地址列表]
        
        BuildArgs --> S1
        EmptyFormat --> S2
        CustomFormat --> S2
        EmptyFormat --> S3
        CustomFormat --> S3
        EmptyFormat --> S4
    end

    Contribute --> BuildArgs --> Semantic

    subgraph RenderDist["RenderDistribution 阶段<br/>生成执行代码"]
        direction TB
        R1[GenArgsCode<br/>遍历 ordered_arg_values]
        R2[BuildAddrGenInfoFromSemantic<br/>根据 kind 生成代码]
        
        subgraph AddrKinds["根据 AddrValueKind 生成不同代码"]
            direction LR
            K1[kInputInstance/kOutputInstance/kWorkspace<br/>VarDecl + GetAddr]
            K2[kTiling<br/>字符串常量<br/>动态内存分配<br/>Memcpy]
            K3[kFftsAddr<br/>VarDecl + AclrtGetHardwareSyncAddr]
            K4[kEventAddr<br/>VarDecl + GetEventIdAddr]
            K5[kShapeInfoBuffer<br/>VarDecl + InitList]
            K6[kLevel1DescPtr<br/>VarDecl + GetDevArgAddr]
            K7[kConstTensor/kCustomValue/kPlaceholder<br/>VarDecl]
        end

        R1 --> R2 --> AddrKinds
    end

    subgraph RenderHelper["RenderDistHelper 阶段<br/>生成辅助函数"]
        direction TB
        H1[BuildGetEventIdAddr<br/>生成 GetEventIdAddr 函数]
        
        subgraph GetEventIdAddr["GetEventIdAddr 函数逻辑"]
            direction TB
            GE1[void *&event_addr = nullptr]
            GE2[event_id_mem_map.find(event_id)]
            GE3{存在?}
            GE4[复用已分配地址]
            GE5[MallocDynamicMemory<br/>分配 8 字节]
            GE6[aclrtMemset<br/>初始化为 0]
            GE7[event_id_mem_map[event_id] = addr]
            GE8[return ACL_SUCCESS]
            
            GE2 --> GE3
            GE3 -->|是| GE4 --> GE8
            GE3 -->|否| GE5 --> GE6 --> GE7 --> GE8
        end

        H2[BuildLaunchKernelCfg<br/>配置结构体]
        H3[BuildLaunchConfig<br/>启动配置]
        H4[BuildAssembleLaunchConfig<br/>组装配置]
        
        H1 --> H2
        H1 --> H3
        H1 --> H4
    end

    Semantic --> RenderDist
    Semantic --> RenderHelper

    subgraph Output["输出: 生成的 C++ 代码"]
        direction TB
        O1[变量声明<br/>input/output/workspace 地址]
        O2[tiling_data 字符串常量]
        O3[动态内存分配<br/>MallocDynamicMemory]
        O4[内存拷贝<br/>AclrtMemcpy]
        O5[硬件同步地址获取<br/>AclrtGetHardwareSyncAddr]
        O6[事件地址获取<br/>GetEventIdAddr]
        O7[args 数组组装<br/>reinterpret_cast<uintptr_t>]
        
        RenderDist --> O1
        RenderDist --> O2
        RenderDist --> O3
        RenderDist --> O4
        RenderDist --> O5
        RenderHelper --> O6
        O1 -.-> O7
        O2 -.-> O7
        O3 -.-> O7
        O4 -.-> O7
        O5 -.-> O7
        O6 -.-> O7
    end
```

**关键业务流程说明**:

1. **Contribute 阶段**（编译时语义收集）:
   - 解析 op_desc 获取任务类型、kernel_name 等信息
   - 区分 AICPU 和 AICore 任务
   - 调用 Om2ModelUtils 解析输入/输出/workspace 地址
   - 构建 LaunchSemantic（启动配置）

2. **BuildOrderedArgValuesForAicore**:
   - **空 args_format**：按默认顺序添加 input、output、workspace，可选 tiling/overflow
   - **自定义 args_format**：解析 args_format 字符串，根据 ArgDesc 类型调用不同方法：
     - INPUT_INSTANCE/OUTPUT_INSTANCE → AppendOrderedInputOutputByInstanceIndex
     - INPUT_DESC/OUTPUT_DESC → AppendOrderedShapeInfo
     - TILING → CopyTilingDataIfNeeded（获取 run_info，序列化）
     - FFTS_ADDR/EVENT_ADDR → AppendOrderedArgsByFormat
     - 其他类型 → 对应的 Append 方法

3. **RenderDistribution 阶段**（代码生成）:
   - GenArgsCode：遍历 ordered_arg_values，对每个调用 BuildAddrGenInfoFromSemantic
   - BuildAddrGenInfoFromSemantic：根据 AddrValueKind 生成不同代码
     - kTiling：生成字符串常量 + 动态内存分配 + 拷贝
     - kFftsAddr：声明变量 + 调用 AclrtGetHardwareSyncAddr
     - kEventAddr：声明变量 + 调用 GetEventIdAddr
     - 其他类型：对应的变量声明

4. **RenderDistHelper 阶段**（辅助函数）:
   - BuildGetEventIdAddr：生成 GetEventIdAddr 函数
     - 查找 event_id_mem_map，存在则复用
     - 不存在则分配 8 字节并初始化为 0




### 3.1 TILING

#### 适配挑战
1. tiling_data_addr_ 需要动态分配内存空间
2. 用到了 optiling::utils::OpRunInfo / optiling::SoftSyncOpRtParseAndTiling

#### 设计思路
1. 编译期，计算 is_separately_clean_task_
2. 编译期，通过 op_desc 获取 run_info，序列化 tiling_data
3. 执行期，codegen 实现 tiling_data 的动态内存分配和 tiling_data 的反序列化
4. 执行期，args_format 适配将 tiling_data 的地址组装进 args

#### 实现伪代码

**V1 (运行时)**:
```cpp
// Init 中
auto run_info = op_desc->GetExtAttr<OpRunInfo>(ATTR_NAME_OP_RUN_INFO);
tiling_data_ = run_info->GetAllTilingData().str();
tiling_data_addr_ = malloc(tiling_data_.size());
memcpy(tiling_data_addr_, tiling_data_.data(), tiling_data_.size());

// AssembleIoByArgsFormat 中
if (arg_format.addr_type == AddrType::TILING) {
    *reinterpret_cast<uint64_t*>(args_base_addr) = reinterpret_cast<uintptr_t>(tiling_data_addr_);
}
```

**OM2 (编译时)**:
```cpp
// Contribute 中 - 获取并序列化 tiling_data
Status KernelTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  // ...
  std::shared_ptr<optiling::utils::OpRunInfo> run_info = nullptr;
  run_info = context.op_desc->TryGetExtAttr(ge::ATTR_NAME_OP_RUN_INFO);
  if (run_info != nullptr) {
    tiling_data_ = run_info->GetAllTilingData().str();
    // 如果有 dfx 信息，附加到 tiling_data
    if (op_desc->HasAttr(ge::ATTR_NAME_DFX_INFO)) {
      std::string dfx_info;
      AttrUtils::GetStr(op_desc, ge::ATTR_NAME_DFX_INFO, dfx_info);
      tiling_data_ += dfx_info;
    }
    // 创建 tiling semantic
    AddrSemantic tiling_semantic;
    tiling_semantic.kind = AddrValueKind::kTiling;
    tiling_semantic.symbol_hint = "op" + std::to_string(context.op_index) + "_tiling_data";
    semantic_.ordered_arg_values.push_back(tiling_semantic);
  }
  // ...
}

// RenderDistribution 中 - 生成 tiling_data 动态分配代码
// 在 GenArgsCode() 中，通过 switch (semantic.kind) 处理 kTiling:
case AddrValueKind::kTiling: {
  vector<uint8_t> tiling_data;
  tiling_data.assign(tiling_data_.begin(), tiling_data_.end());
  const std::string tiling_data_str = SerializeBytesToOctalString(tiling_data);
  auto tiling_data_str_var = ast_.Var("const char *", semantic.symbol_hint + "_str");
  auto tiling_data_addr_var = ast_.Var("void *", semantic.symbol_hint);
  
  // 生成字符串常量
  addr_gen_info.nodes.emplace_back(ast_.VarDecl(tiling_data_str_var, Arg::StringLiteral(tiling_data_str)));
  // 生成地址变量
  addr_gen_info.nodes.emplace_back(ast_.VarDecl(tiling_data_addr_var, nullptr));
  // 动态分配内存
  addr_gen_info.nodes.emplace_back(ChkStatus(ast_.Call("MallocDynamicMemory",
      {tiling_data_addr_var, tiling_data_.size(), 2})));
  // 从字符串常量拷贝到设备内存
  addr_gen_info.nodes.emplace_back(ChkStatus(AclrtMemcpy(tiling_data_addr_var, tiling_data_.size(),
      tiling_data_str_var, tiling_data_.size(),
      "ACL_MEMCPY_HOST_TO_DEVICE")));
  return SUCCESS;
}
```

#### Codegen 最终生成的结果

**生成的 C++ 代码片段**:
```cpp
// tiling_data 常量字符串 (编译期生成)
const char_t *const op5_tiling_data_str = "\\000\\000\\000\\000\\000\\000\\000\\000...";  // 八进制编码的 tiling_data

// 动态内存分配和拷贝 (运行时执行)
void *op5_tiling_data = nullptr;
ChkStatus(MallocDynamicMemory(op5_tiling_data, 128, 2), "MallocDynamicMemory: allocate tiling data");
ChkStatus(AclrtMemcpy(op5_tiling_data, 128, op5_tiling_data_str, 128, ACL_MEMCPY_HOST_TO_DEVICE), 
  "AclrtMemcpy: copy tiling data from host to device");

// args 组装
args_vars[7] = op5_tiling_data;  // tiling 数据地址作为参数传递
```

### 3.2 FFTS_ADDR

#### 适配挑战
1. 需要调用 aclrt 接口动态获取实际地址
2. 动态组装 args

#### 设计思路
codegen 设计调用 aclrtGetHardwareSyncAddr 接口，并组装到 args 中。

#### 实现伪代码

**V1 (运行时)**:
```cpp
// AssembleIoByArgsFormat 中
if (arg_format.addr_type == AddrType::FFTS_ADDR) {
    void *ffts_addr = nullptr;
    aclrtGetHardwareSyncAddr(&ffts_addr);
    *reinterpret_cast<uint64_t*>(args_base_addr) = reinterpret_cast<uintptr_t>(ffts_addr);
}
```

**OM2 (编译时)**:
```cpp
// RenderDistribution 中 - 通过 switch (semantic.kind) 处理 kFftsAddr
case AddrValueKind::kFftsAddr: {
  auto ffts_addr_op = ast_.Var("void *", semantic.symbol_hint);
  addr_gen_info.nodes.emplace_back(ast_.VarDecl(ffts_addr_op, nullptr));
  addr_gen_info.nodes.emplace_back(ChkStatus(AclrtGetHardwareSyncAddr(ffts_addr_op.Addr())));
  return SUCCESS;
}
```

#### Codegen 最终生成的结果

**生成的 C++ 代码片段**:
```cpp
// 获取硬件同步地址 (运行时执行)
void *op5_ffts_addr = nullptr;
ChkStatus(AclrtGetHardwareSyncAddr(&op5_ffts_addr), "AclrtGetHardwareSyncAddr: get FFTS sync address");

// args 组装
args_vars[8] = op5_ffts_addr;  // FFTS 同步地址作为参数传递
```

### 3.3 EVENT_ADDR

#### 适配挑战
1. 需要维护 mem_event_id_mem_map_
2. 动态内存分配

#### 设计思路
1. Om2Model 维护这个 map
2. 单独实现 event_addr 的逻辑，分配内存并组装 args

#### 实现伪代码

**V1 (运行时)**:
```cpp
// AssembleIoByArgsFormat 中
if (arg_format.addr_type == AddrType::EVENT_ADDR) {
    uint32_t mem_event_id = arg_format.ir_idx;
    void *event_addr = nullptr;
    auto it = mem_event_id_mem_map_.find(mem_event_id);
    if (it != mem_event_id_mem_map_.end()) {
        event_addr = it->second;
    } else {
        event_addr = malloc(8);  // mem_event_size = 8
        aclrtMemset(event_addr, 0, 8, 8);
        mem_event_id_mem_map_[mem_event_id] = event_addr;
    }
    *reinterpret_cast<uint64_t*>(args_base_addr) = reinterpret_cast<uintptr_t>(event_addr);
}
```

**OM2 (编译时)**:
```cpp
// RenderDistribution 中 - 添加辅助函数
Status KernelTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  // ...
  items.push_back(BuildGetEventIdAddr());  // 添加 GetEventIdAddr 函数定义
  // ...
}

// RenderDistribution 中 - 通过 switch (semantic.kind) 处理 kEventAddr
case AddrValueKind::kEventAddr: {
  auto event_addr_op = ast_.Var("void *", semantic.symbol_hint);
  addr_gen_info.nodes.emplace_back(ast_.VarDecl(event_addr_op, nullptr));
  addr_gen_info.nodes.emplace_back(ChkStatus(ast_.Call("GetEventIdAddr",
      {event_addr_op.Addr(), mem_event_id_mem_map_, semantic.event_id})));
  return SUCCESS;
}

// BuildGetEventIdAddr 函数实现
FunctionDef *KernelTaskCodeBuilder::BuildGetEventIdAddr() const {
  auto event_addr = ast_.Var("void *&", "event_addr");
  auto event_id_mem_map = ast_.Var("std::map<uint32_t, void *> &", "event_id_mem_map");
  auto event_id = ast_.Var("uint32_t", "event_id");
  auto it = ast_.Var("auto", "it");

  constexpr size_t mem_event_size = 8;

  return ast_.DefineFunction("GetEventIdAddr", {event_addr, event_id_mem_map, event_id}, "aclError", {
      ast_.VarDecl(event_addr, nullptr),
      ast_.VarDecl(it, event_id_mem_map.Attr("find")(event_id)),
      ast_.If(event_id_mem_map.Attr("end")() != "it", {
          ast_.Assign(event_addr, it.Arrow("second")),
          ast_.Return("ACL_SUCCESS"),
      }),
      ChkStatus(ast_.Call("MallocDynamicMemory", {event_addr, mem_event_size, 2})),
      ChkStatus(ast_.Call("aclrtMemset", {event_addr, mem_event_size, 0, mem_event_size})),
      ast_.Assign(event_id_mem_map.Attr("operator[]")(event_id), event_addr),
      ast_.Return("ACL_SUCCESS"),
  });
}
```

#### Codegen 最终生成的结果

**生成的辅助函数**:
```cpp
// GetEventIdAddr 函数定义
aclError GetEventIdAddr(void *&event_addr, std::map<uint32_t, void *> &event_id_mem_map, uint32_t event_id) {
    event_addr = nullptr;
    auto it = event_id_mem_map.find(event_id);
    if (event_id_mem_map.end() != it) {
        event_addr = it->second;
        return ACL_SUCCESS;
    }
    ChkStatus(MallocDynamicMemory(event_addr, 8, 2), "MallocDynamicMemory: allocate event addr");
    ChkStatus(aclrtMemset(event_addr, 8, 0, 8), "aclrtMemset: zero event addr");
    event_id_mem_map[event_id] = event_addr;
    return ACL_SUCCESS;
}
```

**生成的 C++ 代码片段**:
```cpp
// 获取事件地址 (运行时执行)
void *op5_event_addr = nullptr;
ChkStatus(GetEventIdAddr(&op5_event_addr, event_id_mem_map, 5), "GetEventIdAddr: get event addr for event_id=5");

// args 组装
args_vars[9] = op5_event_addr;  // 事件地址作为参数传递
```

### 3.4 空 args_format 场景

空 args_format 场景指算子没有显式指定 `args_format` 字段，此时使用默认的 args 组装规则。

**args 组装顺序**: input、output、workspace、tiling、overflow

**Codegen 生成的 args 数组示例**:
```cpp
// 空格式下的 args 组装 (基础类型 + 可能的 tiling/overflow)
std::vector<uintptr_t> args = {
    reinterpret_cast<uintptr_t>(op5_input0),      // input 0 数据地址
    reinterpret_cast<uintptr_t>(op5_input1),      // input 1 数据地址
    reinterpret_cast<uintptr_t>(op5_output0),     // output 0 数据地址
    reinterpret_cast<uintptr_t>(op5_workspace0), // workspace 0 数据地址
    reinterpret_cast<uintptr_t>(op5_tiling_data), // tiling data 地址 (如果算子有)
    reinterpret_cast<uintptr_t>(op5_overflow_addr), // overflow 地址 (如果算子有)
};
```

**说明**: 
- 空 args_format 意味着算子没有自定义的参数格式
- 此时 args 组装按照默认顺序：input、output、workspace
- 如果算子有 tiling 数据或 overflow 地址，会自动添加到 args 中
- **ffts_addr 和 event_addr 不存在**：这两个类型只有通过显式的 args_format 字段才能启用
- TILING 和 OVERFLOW_ADDR 已标记为"已实现"，表示在没有 args_format 时也可能自动添加

**Codegen 伪代码**:
```cpp
// 空格式下的 args 组装逻辑
std::vector<Arg> args;

// 1. 添加 input 数据地址
for (const auto &input_addr : semantic_.input_addrs) {
    args.emplace_back(ast_.Var("auto", input_addr.symbol_hint));
}

// 2. 添加 output 数据地址
for (const auto &output_addr : materialized_output_indices_) {
    args.emplace_back(ast_.Var("auto", output_addr.symbol_hint));
}

// 3. 添加 workspace 地址
for (const auto &workspace_addr : semantic_.workspace_addrs) {
    args.emplace_back(ast_.Var("auto", workspace_addr.symbol_hint));
}

// 4. 添加 tiling 数据地址 (如果有)
if (has_tiling_) {
    args.emplace_back(ast_.Var("auto", tiling_addr_symbol));
}

// 5. 添加 overflow 地址 (如果有)
if (has_overflow_addr_) {
    args.emplace_back(ast_.Var("auto", overflow_addr_symbol));
}
```

**Codegen 最终生成的结果**:
```cpp
// 空格式下的 args 数组组装 (运行时执行)
std::vector<uintptr_t> args = {
    reinterpret_cast<uintptr_t>(op5_input0),      // input 0 数据地址
    reinterpret_cast<uintptr_t>(op5_input1),      // input 1 数据地址
    reinterpret_cast<uintptr_t>(op5_output0),     // output 0 数据地址
    reinterpret_cast<uintptr_t>(op5_workspace0), // workspace 0 数据地址
    reinterpret_cast<uintptr_t>(op5_tiling_data), // tiling data 地址 (算子有)
    reinterpret_cast<uintptr_t>(op5_overflow_addr), // overflow 地址 (算子有)
};

// 注意：ffts_addr 和 event_addr 不会出现在 args 中，除非 args_format 显式指定
```

---

## 4. 完整实现示例

### 4.1 Contribute 阶段 (编译时)

```cpp
Status KernelTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  // ... 基础初始化 ...

  // 获取 tiling 数据
  std::shared_ptr<optiling::utils::OpRunInfo> run_info = nullptr;
  run_info = context.op_desc->TryGetExtAttr(ge::ATTR_NAME_OP_RUN_INFO);
  if (run_info != nullptr) {
    tiling_data_ = run_info->GetAllTilingData().str();
    // 处理 dfx 信息
    if (op_desc->HasAttr(ge::ATTR_NAME_DFX_INFO)) {
      std::string dfx_info;
      AttrUtils::GetStr(op_desc, ge::ATTR_NAME_DFX_INFO, dfx_info);
      tiling_data_ += dfx_info;
    }
    // 创建 tiling semantic
    AddrSemantic tiling_semantic;
    tiling_semantic.kind = AddrValueKind::kTiling;
    tiling_semantic.symbol_hint = "op" + std::to_string(context.op_index) + "_tiling_data";
    semantic_.ordered_arg_values.push_back(tiling_semantic);
    has_tiling_ = true;
    GELOGI("[OM2] Found tiling data for op %s, size: %zu", 
           context.op_desc->GetNamePtr(), tiling_data_.size());
  }

  // ... 解析 args_format，添加 FFTS_ADDR 和 EVENT_ADDR semantic ...
  if (args_format.Contains(AddrType::FFTS_ADDR)) {
    AddrSemantic ffts_semantic;
    ffts_semantic.kind = AddrValueKind::kFftsAddr;
    ffts_semantic.symbol_hint = "op" + std::to_string(context.op_index) + "_ffts_addr";
    semantic_.ordered_arg_values.push_back(ffts_semantic);
  }

  if (args_format.Contains(AddrType::EVENT_ADDR)) {
    AddrSemantic event_semantic;
    event_semantic.kind = AddrValueKind::kEventAddr;
    event_semantic.symbol_hint = "op" + std::to_string(context.op_index) + "_event_addr";
    event_semantic.event_id = args_format.GetEventId();
    semantic_.ordered_arg_values.push_back(event_semantic);
  }

  // ...
}
```

### 4.2 RenderDistribution 阶段 (代码生成)

```cpp
Status KernelTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  // ...
  
  // 生成 tiling 相关代码
  if (has_tiling_) {
    auto tiling_addr_op = ast_.Var("void *", semantic_.symbol_hint + "_addr");
    items.push_back(ast_.VarDecl(tiling_addr_op, args_addr_nodes_[tiling_idx].addr_node.Addr()));
  }

  // 生成 FFTS_ADDR 和 EVENT_ADDR 代码
  if (has_ffts_addr_) {
    auto ffts_addr_op = ast_.Var("void *", semantic_.symbol_hint + "_addr");
    items.push_back(ast_.VarDecl(ffts_addr_op, args_addr_nodes_[ffts_idx].addr_node.Addr()));
  }

  if (has_event_addr_) {
    auto event_addr_op = ast_.Var("void *", semantic_.symbol_hint + "_addr");
    items.push_back(ast_.VarDecl(event_addr_op, args_addr_nodes_[event_idx].addr_node.Addr()));
  }

  // ...
}
```

---

## 5. 关键数据结构

### 5.1 AddrValueKind 枚举扩展

```cpp
enum class AddrValueKind {
  kInputInstance,      // 输入实例地址
  kOutputInstance,     // 输出实例地址
  kInput,              // 输入 tensor 数据地址
  kOutput,             // 输出 tensor 数据地址
  kWorkspace,          // workspace 地址
  kShapeInfoBuffer,    // shape info buffer
  kLevel1DescPtr,      // level1 desc 指针
  kFftsAddr,           // FFTS 硬件同步地址 (新增)
  kEventAddr,          // Event 地址 (新增)
  kTiling,             // Tiling 数据地址 (新增)
  kOverflowAddr,        // Overflow 地址
  kOptionalEmpty,       // 可选空值
  kConstTensor,         // 常量 tensor
  kCustomValue         // 自定义值
};
```

### 5.2 ArgsFormatDesc AddrType 枚举

```cpp
enum class AddrType {
  INPUT_INSTANCE,       // 输入实例
  OUTPUT_INSTANCE,      // 输出实例
  INPUT,                // 输入
  OUTPUT,               // 输出
  WORKSPACE,            // workspace
  INPUT_DESC,           // 输入 desc
  OUTPUT_DESC,          // 输出 desc
  HIDDEN_INPUT,         // 隐藏输入
  TILING,               // Tiling 数据
  OVERFLOW_ADDR,        // Overflow 地址
  PLACEHOLDER,          // 占位符
  OP_TYPE,              // 算子类型
  TILING_CONTEXT,       // Tiling 上下文
  CUSTOM_VALUE,         // 自定义值
  FFTS_ADDR,            // FFTS 同步地址
  EVENT_ADDR            // Event 地址
};
```

---

## 6. 文件清单

### 6.1 修改文件

- `base/common/om2/codegen/task_code_builder/fe/kernel_task_code_builder.h`
  - 新增 `AddrValueKind::kTiling`
  - 新增 `AddrValueKind::kFftsAddr`
  - 新增 `AddrValueKind::kEventAddr`
  - 新增 `tiling_data_` 成员变量
  - 新增 `event_id` 成员变量

- `base/common/om2/codegen/task_code_builder/fe/kernel_task_code_builder.cc`
  - 实现 `Contribute` 中 tiling 数据获取和序列化
  - 实现 `RenderDistribution` 中三种地址类型的代码生成
  - 实现 `RenderDistHelper` 中 `GetEventIdAddr` 辅助函数
  - 实现 `BuildOrderedArgValuesForAicore` 中 args_format 解析扩展

### 6.2 OM2 新增依赖

无新增外部依赖，使用现有 OM2 基础设施：
- `MallocDynamicMemory` - 动态内存分配
- `AclrtMemcpy` / `AclrtMemcpyAsync` - ACL 拷贝接口
- `AclrtGetHardwareSyncAddr` - 获取硬件同步地址
- `AclrtMemset` - 内存初始化

---

## 7. 验证

### 7.1 编译验证

```bash
# 编译 base 组件
make ge_common

# 检查新增代码编译通过
# - TILING 相关代码生成
# - FFTS_ADDR 相关代码生成
# - EVENT_ADDR 相关代码生成
```

### 7.2 功能验证

1. **TILING 验证**
   - 测试包含 tiling 下沉的算子
   - 验证 tiling 数据正确序列化和反序列化
   - 验证内存分配正确释放

2. **FFTS_ADDR 验证**
   - 测试需要硬件同步的算子 (如 FFT 算子)
   - 验证 `aclrtGetHardwareSyncAddr` 正确调用
   - 验证同步地址正确组装到 args

3. **EVENT_ADDR 验证**
   - 测试包含 event 等待的算子
   - 验证 `mem_event_id_mem_map` 正确维护
   - 验证 event 地址正确分配和复用

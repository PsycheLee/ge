# OM2 Codegen 整体架构

```mermaid
flowchart TB
    subgraph Input["输入"]
        GeModel[GeModel<br/>编译后的计算图<br/>+ TaskDef 列表]
    end

    subgraph Builder["Om2CodegenModelBuilder<br/>模型构建器"]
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

    subgraph TaskBuilders["TaskCodeBuilder 列表<br/>按 task 顺序"]
        direction LR
        T1[KernelTaskCodeBuilder<br/>支持:<br/>- TILING<br/>- FFTS_ADDR<br/>- EVENT_ADDR]
        T2[MemcpyAsyncTaskCodeBuilder<br/>支持:<br/>- IO 模式<br/>- 非IO 模式<br/>- rtMemcpy...]
        T3[MemcpyAddrAsyncTaskCodeBuilder<br/>支持:<br/>- args_format<br/>- 对齐处理<br/>- IO 刷新]
        T4[HcclTaskCodeBuilder<br/>支持:<br/>- HCCL 通信]
    end

    subgraph Generator["ProgramGenerator<br/>代码生成器"]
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

---

# Task 处理流程 (单个 Task)

```mermaid
flowchart TB
    subgraph Step1["Step 1: 创建 TaskCodeBuilder<br/>通过 Factory"]
        direction TB
        TDEF[TaskDef]
        TYPE{task_type}

        TYPE -->|MODEL_TASK_KERNEL_EXE| TCB1[KernelTaskCodeBuilder]
        TYPE -->|MODEL_TASK_MEMCPY| TCB2[MemcpyAsyncTaskCodeBuilder]
        TYPE -->|MODEL_TASK_MEMCPY_ADDR| TCB3[MemcpyAddrAsyncTaskCodeBuilder]
        TYPE -->|MODEL_TASK_HCCL| TCB4[HcclTaskCodeBuilder]
    end

    subgraph Step2["Step 2: Contribute<br/>编译时语义收集"]
        direction TB
        CTX[TaskSemanticContributeContext<br/>包含 op_desc, runtime, model_io 等]

        CTX --> H1[FillTaskSemanticHeader<br/>填充 op_index, op_name, stream_id]
        H1 --> H2[获取地址信息<br/>Om2ModelUtils::GetRtAddress]
        H2 --> H3[处理 args_format<br/>解析 args_format 字符串]
        H3 --> H4[收集语义<br/>构建 AddrSemantic 列表]

        subgraph Mapping["KernelTaskCodeBuilder 的 args_format 处理"]
            direction LR
            M1[AddrType: TILING<br/>→ AddrValueKind: kTiling<br/>→ 处理: 获取 run_info，序列化数据]
            M2[AddrType: FFTS_ADDR<br/>→ AddrValueKind: kFftsAddr<br/>→ 处理: 标记调用硬件同步接口]
            M3[AddrType: EVENT_ADDR<br/>→ AddrValueKind: kEventAddr<br/>→ 处理: 记录 event_id]
            M4[AddrType: INPUT/OUTPUT/WORKSPACE<br/>→ AddrValueKind: kInput/kOutput/kWorkspace<br/>→ 处理: 获取内存地址]
        end

        H4 --> Mapping
    end

    subgraph Step3["Step 3: RenderDistribution<br/>生成执行代码"]
        direction TB
        SEM[TaskSemantic]

        SEM --> LOOP[遍历 ordered_arg_values<br/>根据 kind 生成不同代码]

        subgraph CodeT["kind = kTiling"]
            CT1[// 1. 声明字符串常量<br/>const char *const opX_tiling_data_str = "..." ]
            CT2[// 2. 声明地址变量<br/>void *opX_tiling_data = nullptr]
            CT3[// 3. 动态分配内存<br/>ChkStatus(MallocDynamicMemory...)]
            CT4[// 4. 从 host 拷贝到 device<br/>ChkStatus(AclrtMemcpy...)]
            CT1 --> CT2 --> CT3 --> CT4
        end

        subgraph CodeF["kind = kFftsAddr"]
            CF1[void *opX_ffts_addr = nullptr]
            CF2[ChkStatus(AclrtGetHardwareSyncAddr<br/>(&opX_ffts_addr))]
            CF1 --> CF2
        end

        subgraph CodeE["kind = kEventAddr"]
            CE1[void *opX_event_addr = nullptr]
            CE2[ChkStatus(GetEventIdAddr<br/>(&opX_event_addr, event_id_mem_map, event_id))]
            CE1 --> CE2
        end

        LOOP --> CodeT
        LOOP --> CodeF
        LOOP --> CodeE

        CodeT --> ASSEMBLE[最终生成:<br/>args 数组组装 + RT API 调用]
        CodeF --> ASSEMBLE
        CodeE --> ASSEMBLE
    end

    subgraph Step4["Step 4: RenderDistHelper<br/>生成辅助函数"]
        direction TB
        subgraph GetEventIdAddr["GetEventIdAddr 函数<br/>EVENT_ADDR 专用"]
            GE1[查找 event_id_mem_map]
            GE2{已存在?}
            GE2 -->|是| GE3[复用已分配的地址]
            GE2 -->|否| GE4[MallocDynamicMemory<br/>分配 8 字节]
            GE4 --> GE5[aclrtMemset<br/>初始化为 0]
            GE5 --> GE6[event_id_mem_map[event_id] = addr]
            GE3 --> RET[return ACL_SUCCESS]
            GE6 --> RET
        end
    end

    TDEF --> Step1
    Step1 --> Step2
    Step2 --> Step3
    Step3 --> Step4
```

---

# 文件渲染流程 (多文件生成)

```mermaid
flowchart TB
    BUILD[Om2CodegenModelBuilder::Build]

    subgraph PG["ProgramGenerator::Generate"]
        direction TB
        PG1[创建 FileCodeGenerator 实例]
        PG2[为每个生成器调用 Build 方法]
        PG1 --> PG2
    end

    subgraph FileGens["FileCodeGenerator 生成器"]
        direction TB
        IFG[InterfaceFileCodeGenerator]
        LFG[LoadAndRunFileCodeGenerator]
        AMFG[ArgsManagerFileCodeGenerator]
        KRFG[KernelRegFileCodeGenerator]
        RFG[ResourcesFileCodeGenerator]
    end

    subgraph IFG_Content["InterfaceFileCodeGenerator 生成内容"]
        direction TB
        IF1[BuildOm2ModelHandleAlias<br/>using Om2ModelHandle = ...]
        IF2[BuildBinDataInfoStruct<br/>struct BinDataInfo]
        IF3[BuildArgsInfoStruct<br/>struct ArgsInfo]
        IF4[BuildOm2ArgsTableClass<br/>class Om2ArgsTable]
        IF5[BuildOm2ModelClass<br/>class Om2Model<br/>Load, Run, ...]
    end

    subgraph LFG_Content["LoadAndRunFileCodeGenerator 生成内容"]
        direction TB
        LF1[BuildLoadMethod<br/>Load 方法实现<br/>遍历 TaskCodeBuilder<br/>调用 RenderInitResource]
        LF2[BuildRunAsyncMethod<br/>RunAsync 方法实现<br/>遍历 TaskCodeBuilder<br/>调用 RenderDistribution]
        LF3[BuildRunMethod<br/>Run 方法实现]
        LF4[BuildAnonymousNamespaceItems<br/>匿名命名空间的辅助函数]
    end

    subgraph AMFG_Content["ArgsManagerFileCodeGenerator 生成内容"]
        direction TB
        AM1[生成 Om2ArgsTable 的实现]
        AM2[GetArgsInfo]
        AM3[host_args 数组布局]
        AM4[IO 地址刷新逻辑]
    end

    subgraph KRFG_Content["KernelRegFileCodeGenerator 生成内容"]
        direction TB
        KR1[aicpu/aicore kernel 加载]
        KR2[aclrtBinaryLoadFromData]
        KR3[func_handle 索引管理]
    end

    subgraph RFG_Content["ResourcesFileCodeGenerator 生成内容"]
        direction TB
        RF1[stream/event/notify<br/>创建和销毁]
        RF2[内存分配和释放]
        RF3[资源初始化和清理]
    end

    subgraph OutputFiles["输出文件"]
        direction TB
        OF1[interface_file_code.cc]
        OF2[load_and_run_file_code.cc]
        OF3[args_manager_file_code.cc]
        OF4[kernel_reg_file_code.cc]
        OF5[resources_file_code.cc]
    end

    EMITTER[CodeEmitter<br/>AST 节点 → C++ 代码字符串]

    FINAL[最终生成的 C++ 代码]

    BUILD --> PG
    PG --> FileGens

    IFG --> IFG_Content
    LFG --> LFG_Content
    AMFG --> AMFG_Content
    KRFG --> KRFG_Content
    RFG --> RFG_Content

    IFG_Content --> OF1
    LFG_Content --> OF2
    AMFG_Content --> OF3
    KRFG_Content --> OF4
    RFG_Content --> OF5

    OutputFiles --> EMITTER --> FINAL
```
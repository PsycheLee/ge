# Custom Op Args Refresh Mode A - 特性交叉分析

根据 cross_feature_check.md 的指引，逐项分析本需求与GE核心执行场景的关系。

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | **适用** | 本需求专为静态shape执行器（v1架构）设计，在DavinciModel加载/执行流程中集成VaPoolManager和args自动刷新机制。影响点：DistributeTask后置集成 + UpdateForExecute自动刷新 |
| 动态 Shape | **不适用** | Mode A仅支持静态shape场景。动态shape场景使用Mode B（传统args拷贝方式），因为VA池需要预分配容量，无法应对动态shape的不确定性。不涉及runtime/v2/路径 |
| 动态 Shape 静态子图（图拆分） | **适用** | 动态shape模型中的静态子图通过DavinciModelKernel走v1路径。本需求在DavinciModel层面集成，不影响子图拆分边界。静态子图的CustomOp可以正常使用Mode A，无需额外修改DavinciModelKernel |
| 离线场景（atc 编译） | **不适用** | 本需求为运行时机制，不涉及编译期流程。CustomOp在编译期生成TaskDef（MODEL_TASK_CUSTOM_KERNEL），运行时才决定使用Mode A/B。不影响OM文件结构或序列化 |
| 在线场景（框架适配） | **适用** | 在线推理场景下，CustomOp::Execute使用AnnotatedKernelArgs构建args，通过LaunchKernel触发VA分配。Session级别的Execute流程自动刷新args，对框架适配层透明 |

## 详细分析

### 1. 静态 Shape 场景（核心场景）

**适用性**: ✅ 适用

**影响点**:
- **加载阶段**: DavinciModel::DistributeTask 后置集成
  - CustomTaskInfo::Distribute → LaunchKernel → VaPoolManager::Allocate
  - RegisterCustomOpRefreshInfos → AppendCustomOpPartition → BindAllPhysicalMemory
- **执行阶段**: ModelArgsManager::UpdateForExecute 自动刷新
  - 扫描 allocation_ids_to_model_args_refresh_infos
  - 填充 custom op args 地址指针

**设计要点**:
- VA池容量基于built-in args长度预计算
- 物理内存绑定必须在DistributeTask后（需要知道custom op args大小）
- 刷新策略扩展UpdateTriggerType::kTriggerByCustomOp

**性能影响**: 
- 加载阶段新增VA分配开销（一次性）
- 执行阶段零额外开销（仅刷新地址指针）

### 2. 动态 Shape 场景

**适用性**: ❌ 不适用

**理由**:
- VA池需要预分配容量（Init时基于built-in_total_len计算）
- 动态shape场景args大小不确定，无法预分配
- Mode A仅用于静态shape，动态shape使用Mode B（每次执行临时拷贝）

**不影响**: runtime/v2/, LoweringGlobalData, ModelConverter

### 3. 动态 Shape 静态子图（图拆分）

**适用性**: ✅ 适用

**分析**:
1. **数据跨越v2→v1边界**: 不涉及。VA池管理在DavinciModel内部，无需传递到v2层
2. **DavinciModel接口变更**: 无接口变更。通过后置集成方式（DistributeTask后调用），无需修改DavinciModelCreate kernel
3. **静态子图CustomOp**: 可正常使用Mode A，因为子图走v1路径（DavinciModel）

**检查**: grep DavinciModelCreate/DavinciModelCreateV2，无新增数据需要传递

### 4. 离线场景（atc 编译）

**适用性**: ❌ 不适用

**理由**:
- 本需求为运行时机制，不涉及编译期
- CustomOp在编译期生成MODEL_TASK_CUSTOM_KERNEL TaskDef
- Mode A/B选择在运行时（CustomOp::Execute）
- 不影响OM文件结构、序列化/反序列化

### 5. 在线场景（框架适配）

**适用性**: ✅ 适用

**影响点**:
- CustomOp::Execute使用AnnotatedKernelArgs构建args
- LaunchKernel触发VA分配（对框架层透明）
- Session级Execute自动刷新args

**设计要点**:
- 对框架适配层（TorchAir/TF Adapter）完全透明
- CustomOp开发者只需使用AnnotatedKernelArgs接口
- 无需修改session级编译执行流程

---

## 关键特性设计原则检查

已加载 `docs/architecture/constraints/known_shape_runtime.md`

### 检查结果

✅ **性能优化规则**:
- 执行流程零额外开销：仅刷新地址指针（纳秒级）
- 无动态内存申请：VA池预分配，执行时使用栈上内存（TaskArgsRefreshInfo）
- 同步异步一致性：args刷新在UpdateForExecute中，与is_async_mode_无关

✅ **模块职责解耦规则**:
- CustomTaskInfo职责：本task的args刷新信息生成，不感知model级处理
- ModelArgsManager职责：模型级刷新信息注册和管理
- DavinciModel职责：协调VA池生命周期和后置集成
- 模块间通过明确接口交互：GetTaskArgsRefreshInfos, RegisterCustomOpRefreshInfos

✅ **ArgsFormat统一处理规则**:
- 本需求扩展TaskArgsRefreshInfo字段，遵循统一args描述规范
- ArgsPlacement::kArgsPlacementHbm, ArgsFormatPolicy::kAddrAll
- 兼容现有ArgsFormat处理流程

✅ **地址刷新策略规则**:
- 扩展UpdateTriggerType::kTriggerByCustomOp
- 使用算子化刷新方式（UpdateForExecute）
- 无PCIE BAR拷贝（args在VA池中已预分配）

---

## 总结

本需求完全遵循静态shape运行时约束，无突破已有设计原则。

**适用场景**: 静态Shape、动态Shape静态子图、在线场景
**不适用场景**: 动态Shape、离线场景（编译期）

**关键设计决策**:
- Mode A仅用于静态shape，动态shape使用Mode B
- 后置集成避免修改DavinciModelCreate kernel
- VA池预分配确保执行零开销

**无遗漏场景，设计完整。**
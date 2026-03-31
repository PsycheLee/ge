# AutoFuse 模块 ASCIR 使用分析与改进建议

> 本文档通过走读 `compiler/graph/optimize/autofuse/` 下的代码实现,总结 AutoFuse 对 ASCIR 的使用方式,以及当前语义模糊、不完备之处。

---

## 第一部分: AutoFuse 对 ASCIR 的使用

### 1. 整体编译流水线

AutoFuse 的完整执行流程:

```
AutofuseOptimize::Run()
│
├── 1. PreProcess (预处理)
│   ├── InsertCastForDataTypeUnconsistantNode()  // 插入类型转换
│   ├── ConstantFoldingPass                      // 常量折叠
│   └── CommonSubexpressionEliminationPass       // 公共子表达式消除
│
├── 2. SymbolicShapeSymbolizer::Symbolize()      // 符号 shape 推断
├── 3. SymbolicInfoPreProcessor::Run()           // 符号信息预处理
│
├── 4. AutoFusePass → Autofuser::Fuse()
│   ├── 4a. PatternFusion (模式融合)
│   ├── 4b. Lowering (AscendIR → ASCIR HintGraph)
│   ├── 4c. CanFuse (融合策略求解)
│   ├── 4d. Lifting (融合图提升)
│   └── 4e. PostProcess (后处理)
│
└── 5. PostProcess (后处理)
    ├── SymbolicInfoPostProcessor::Run()
    └── DeleteCastForDataTypeUnconsistantNode()
```

在 `Autofuser::Fuse()` 内部,ASCIR 贯穿 4b~4e 的全部阶段。

### 2. 模式融合阶段 (Pattern Fusion)

**发生时机**: 在 Lowering 之前,操作 AscendIR 层面

**处理内容**: 对原始计算图进行 pattern 级别优化,为后续 Lowering 创造更好条件:

| Pass 名称 | 功能 |
|-----------|------|
| `cascade_reshape_remove_pass` | 消除级联 Reshape |
| `cast_remove_pass` | 移除冗余 Cast |
| `concat_slice_simplification_pass` | 简化 Concat→Slice 链 |
| `flatten_concat_pass` | Flatten 与 Concat 融合 |
| `flatten_split_pass` | Flatten 与 Split 融合 |
| `gather_forward_fusion_pass` | Gather 前推融合 |
| `pad_slice_optimize_pass` | Pad + Slice 优化 |
| `slice_forward_fusion_pass` | Slice 前推融合 |
| `transpose_with_broadcast_eliminate_pass` | 消除冗余 Transpose |
| `redundant_slice_remove_pass` | 移除冗余 Slice |
| `redundant_control_edge_remove_pass` | 清理控制边 |

> 该阶段不涉及 ASCIR,但会显著影响后续 Lowering 产出的 ASCIR 图结构。

### 3. Lowering 阶段 (AscendIR → ASCIR HintGraph)

#### 3.1 入口与流程

```
AscIrLowerer::Lowering()
├── 预处理控制边 (移除常量折叠节点的控制边)
├── LoweringManager::LoweringGraph()
│   ├── 对每个 GE 算子调用注册的 lowering 函数
│   ├── 将算子转换为循环结构 (LoopOp + LoopAxis)
│   └── 生成 ASCIR HintGraph 子图
└── LoweringManager::FusedLoopToAscBackendOp()
    └── 将 lowered 循环封装为 AscBackend 节点
```

#### 3.2 核心抽象: 循环表示

Lowering 的核心是将高层算子转换为**循环嵌套** (Loop Nest) 表示:

- **LoopAxis**: 循环轴定义 (`names`, `axis`, `repeats`)
  - 从 tensor 维度创建
  - 使用符号表达式表示迭代次数
- **LoopOp**: 循环操作抽象基类
  - `Compute()`: 在给定循环坐标下生成计算
  - `ReIndex()`: 变换索引坐标
  - `IsReduction()` / `IsGather()`: 类型判断
- **LoopCtx**: 循环上下文,维护 load→index 映射和公共子表达式

#### 3.3 算子 Lowering 分类

通过注册宏实现分类式 lowering:

```cpp
// 逐元素算子: 直接映射
REGISTER_POINTWISE_LOWER(Add, AddLoopOp)
REGISTER_POINTWISE_LOWER(Mul, MulLoopOp)
REGISTER_POINTWISE_LOWER(Cast, CastLoopOp)

// 归约算子: 带 reduce 语义
REGISTER_REDUCTION_LOWER(ReduceSum, kReduceSum)
REGISTER_REDUCTION_LOWER(ReduceMax, kReduceMax)

// 复杂算子: 自定义 lowering 函数
REGISTER_LOWERING_WITH_EXISTED(Concat, LowerConcat)
REGISTER_LOWERING_WITH_EXISTED(Gather, LowerGather)
```

#### 3.4 Lowering 产出

每个 lowered 算子生成一个 `AscBackend` 节点,其内部包含:
- **AscGraph (HintGraph)**: 包含 ASCIR 节点的子图
  - 节点携带 `SchedInfo.axis`(调度轴列表)
  - 节点携带 `ApiInfo`(计算类型、单元)
  - 张量携带 `axis` + `repeats` + `strides`(逻辑视图)
- **AutoFuseAttrs**: 融合元数据
  - `origin_nodes`: 原始 GE 算子列表
  - `origin_inputs/outputs`: 原始张量描述映射
  - `fuse_compute_graph`: 内部 AscGraph 引用
  - `axes_group`: 轴分组信息

---

### 4. CanFuse 阶段 (融合策略求解)

#### 4.1 总体流程

```
FusionStrategySolver::Fuse()
├── GetFusionStatisticsByGraph()  // 记录融合前统计
├── FuseGraph() (多轮迭代)
│   ├── GetNodes() → FusingNode 包装
│   ├── ComputeAncestors() → 依赖关系
│   └── FuseNodesOnce() (每轮)
│       ├── GetPossibleFusions()
│       │   ├── 按共享 buffer 分组
│       │   ├── 检查所有可能的节点对
│       │   └── 按优先级排序
│       └── 对每个融合对:
│           ├── CanFuse() → 可行性判断
│           ├── WillFusionCreateCycle() → 环检测
│           └── FuseNode() → 执行融合
└── PrintFusionStatistics()
```

#### 4.2 融合判据

两个节点是否可以融合,需要满足以下全部条件:

| 条件 | 说明 | 使用的 ASCIR 信息 |
|------|------|-------------------|
| **内存收益** | 融合后减少 GM 读写 (`memory_score > 0`) | 节点的输入/输出 buffer 信息 |
| **峰值内存** | 不超过内存上限 | 张量 size 表达式 |
| **轴兼容** | 调度轴可以对齐合并 | `SchedInfo.axis`, 轴 ID 映射 |
| **环检测** | 融合不会产生循环依赖 | 节点拓扑排序 |
| **Backend 可行** | 硬件侧支持融合 | `ComputeType`, 轴结构 |
| **输入数上限** | 融合后输入数不超阈值 | Backend 规格 (A2/A3=8, A5=14) |

#### 4.3 融合评分系统

```
优先级 = f(memory_score, proximity_score, backend_priority)
```

- **memory_score**: 共享 buffer 大小,越大越优先融合
- **proximity_score**: 拓扑距离,越近越优先
- **backend_priority**: 后端给出的融合类型优先级 (HIGH/NORMAL/LOW)

#### 4.4 融合策略

支持多种融合模式 (`can_fuse/strategy/`):

| 策略 | 说明 |
|------|------|
| Reduce 融合 | Reduce 与前后逐元素运算融合 |
| Transpose 融合 | Transpose 与计算融合 |
| Concat 融合 | Concat 与生产者融合 |
| Split 融合 | Split 与消费者融合 |
| Cube 融合 | MatMul 与前后运算融合 |
| Broadcast 融合 | Broadcast 与计算融合 |

#### 4.5 关键数据结构

```cpp
class FusingNode {
  std::vector<AscBackendNode> nodes_;    // 包含的节点
  std::set<MemoryBuffer> read_writes_;   // 读写的 buffer 集合
  std::set<int64_t> ancestors_;          // 依赖的祖先节点
  int64_t min_order_, max_order_;        // 拓扑序范围
};

struct MemoryBuffer {
  Anchor buffer;    // 数据锚点
  Expression size;  // buffer 大小
  Node node;        // 所属节点
  int64_t index;    // 索引
};

struct NodePair {
  FusingNode *first, *second;
  int64_t memory_score;       // 内存得分
  int64_t proximity_score;    // 距离得分
};
```

---

### 5. HintGraph → ImplGraph 转换 (Optimize 阶段)

#### 5.1 总体流程

```
Optimizer::Optimize()
├── OptimizeForHintGraph() / OptimizeFusedAscBackend()
│   │
│   ├── AutoScheduler::Schedule()
│   │   ├── 选择最优循环 tiling 参数
│   │   ├── 计算轴分块因子
│   │   ├── 确定 load/store 顺序
│   │   └── 生成 ScheduledResult (含多个 ImplGraph)
│   │
│   ├── BufQueAlloc()  (Buffer/Queue 分配)
│   │   ├── 为中间张量分配 TQue/TBuf
│   │   ├── 映射到内存层级 (L0/L1/L2/UB)
│   │   └── 更新张量的 mem/que/buf 属性
│   │
│   ├── GraphPass()  (图级优化 pass)
│   │   ├── RemoveAllZeroStrideLoopAxis()  // 移除零步长轴
│   │   ├── MergeContinuousAxis()          // 合并连续轴
│   │   └── 平台特定 pass
│   │
│   └── AlignmentHandler  (对齐处理)
│
└── FinalizeIndexedGraphs()  // 最终索引和命名
```

#### 5.2 AutoSchedule 详解

AutoSchedule 是 HintGraph → ImplGraph 的关键步骤:

**输入**: HintGraph (计算语义 + 原始轴)
**输出**: 一个或多个 ImplGraph (调度决策 + 切分后轴)

核心操作:
1. **BlockSplit**: 将轴切分为多核维度 (BlockOuter) + 核内维度 (BlockInner)
2. **TileSplit**: 将核内维度切分为循环维度 (TileOuter) + 向量化维度 (TileInner)
3. **BindBlock**: 将 BlockOuter 轴绑定到多核
4. **轴合并**: 将多个小轴合并为一个大轴,提高利用率
5. **确定 loop_axis**: 每个节点选择最内层计算轴
6. **设置 vectorized_axis/strides**: 确定 UB 中的数据布局

**完成后,图类型从 `kHintGraph` 切换为 `kImplGraph`**。

#### 5.3 BufQueAlloc (Buffer/Queue 分配)

为 ImplGraph 中的每个中间张量分配内存资源:

```
Load 输出   → TQue (Position=VecIn,  depth=2)  // 双 buffer 流水
Compute 输出 → TQue (Position=VecOut, depth=2)  // 或 TBuf
Store 输入   → 复用前序 TQue
中间结果     → TBuf (Position=VecCalc) 或 复用
```

---

### 6. 代码生成 (Codegen)

#### 6.1 入口

```
Codegen::Generate(FusedScheduledResult) → CodegenResult
  ├── kernel:    AscendC 内核代码
  ├── tiling:    Tiling 函数代码
  ├── tiling_data: Tiling 数据结构定义
  ├── infer_shape: Shape 推断代码
  └── proto:     算子注册原型
```

#### 6.2 从 ImplGraph 提取的信息

Codegen 读取 ImplGraph 的以下信息:

**节点级信息**:
- `node->attr.type` → 选择 ApiCall 实现
- `node->attr.api.compute_type` → 确定计算类型
- `node->attr.sched.axis` → 生成循环嵌套
- `node->attr.sched.loop_axis` → 确定最内层循环
- `node->attr.sched.exec_order` → 确定代码顺序
- `node->attr.sched.exec_condition` → 生成条件分支
- `node->attr.tmp_buffers` → 分配临时 buffer

**张量级信息**:
- `tensor.attr.dtype` → 数据类型
- `tensor.attr.axis` + `repeats` + `strides` → 逻辑访问模式
- `tensor.attr.vectorized_axis` + `vectorized_strides` → 物理布局
- `tensor.attr.mem.position` → GM/UB 位置
- `tensor.attr.que.id/depth/buf_num` → TQue 配置
- `tensor.attr.buf.id` → TBuf 配置
- `tensor.attr.opt.merge_scope` → 内存合并控制
- `tensor.attr.mem.reuse_id` → 内存复用

#### 6.3 核心 Codegen 类

```cpp
class TPipe {              // 流水线管理
  Tiler tiler;             // 轴/tiling 信息
  map<TensorId, Tensor>;   // 张量管理
  map<QueId, TQue>;        // 队列管理
  map<BufId, TBuf>;        // Buffer 管理
  map<MergeScopeId, MergeScope>; // 合并作用域
};

class Tiler {              // 轴信息翻译
  map<AxisId, Axis>;       // 轴 ID → 循环变量
  Size(SizeExpr) → string; // 符号表达式 → 代码字符串
  Offset(...) → string;    // 计算偏移量
};
```

#### 6.4 ApiCall 体系

每种 ComputeType 有对应的 ApiCall 实现:

| 目录 | ApiCall 类 | 对应 ComputeType |
|------|-----------|-----------------|
| `api_call/elewise/` | `BinaryApiCall`, `UnaryApiCall`, `CastApiCall`, `CompareApiCall`, `WhereApiCall` | kComputeElewise |
| `api_call/broadcast/` | `BroadcastApiCall` | kComputeBroadcast |
| `api_call/reduce/` | `ReduceApiCall` | kComputeReduce |
| `api_call/datacopy/` | `LoadApiCall`, `StoreApiCall` | kComputeLoad/Store |
| `api_call/gather/` | `GatherApiCall` | kComputeGather |
| `api_call/concat/` | `ConcatApiCall` | kComputeConcat |
| `api_call/transpose/` | `TransposeApiCall` | kComputeTranspose |

---

### 7. ATT (Auto Tiling and Tuning)

#### 7.1 作用

ATT 为融合算子生成**在线 tiling 函数**,该函数在运行时根据实际 shape 计算最优 tiling 参数。

#### 7.2 ASCIR 消费流程

```
GenTilingImpl() / GenTilingImplAutoFuseV3()
├── AscendGraphParser::GraphParser(AscGraph)
│   ├── ParserOriginAxis()      // 解析轴信息
│   ├── ParserSchedInfo()       // 解析调度信息
│   ├── CreateSubAxisInfo()     // 创建子轴信息
│   ├── ParseTensorMemInfo()    // 解析张量内存属性
│   ├── ParseTensorDims()       // 解析张量维度
│   └── ParserNodeInputInfos()  // 解析节点输入输出
│
├── GenerateTilingExpr()
│   ├── BufOccupyExpr          // 生成 buffer 占用约束表达式
│   ├── ExeTimePass            // 生成执行时间表达式
│   └── PipePerfExpr           // 生成流水线性能表达式
│
├── ATTPassMgr (优化 pass)
│   └── MatmulAlignPass 等
│
└── TilingCodeGenerator → 生成 C++ tiling 函数代码
    ├── SolverPassManager
    │   ├── L0SolverGen       // L0 级 tiling 求解
    │   ├── L2SolverGen       // L2 级 tiling 求解
    │   ├── GeneralSolverGen  // 通用求解
    │   └── AxesReorderSolverGen // 轴重排求解
    └── TilingDataGenerator   // 生成 tiling 数据结构
```

#### 7.3 ATT 从 ASCIR 提取的关键信息

| ASCIR 信息 | ATT 用途 |
|-----------|---------|
| 轴类型 (Original/Block/Tile) | 确定搜索空间维度 |
| 轴大小表达式 | 生成约束方程 |
| 轴 bind_block | 确定多核 tiling 维度 |
| 节点 compute_type | 选择性能模型 |
| 张量 position | 确定内存层级约束 |
| 张量 vectorized_axis/strides | 计算 buffer 占用 |
| 张量 dtype | 计算数据宽度 |
| TmpBuffer 大小 | 计算额外 buffer 占用 |

#### 7.4 ATT 内部数据结构

```cpp
struct AttAxis {
  std::string name;
  AxisPosition axis_pos;  // ORIGIN/INNER/OUTER/MERGED
  bool bind_multicore;
  bool is_last;
  bool is_node_innerest_dim;
  size_t order;
  SymInfoPtr size;
  std::vector<AttAxis *> orig_axis;
  std::vector<AttAxis *> from_axis;
};

struct TensorShapeInfo {
  uint32_t data_type_size;
  HardwareDef loc;          // GM/L1/L2/UB/...
  std::vector<Expr> dims;
  std::vector<Expr> repeats;
  std::vector<Expr> strides;
  std::vector<Expr> gm_strides;
  std::vector<Expr> origin_repeats;  // 用于 tail 处理
};
```

---

### 8. 后处理阶段 (Post Process)

#### 8.1 AscBackendPostProcessor

```
AscBackendPostProcessor::Do()
├── DoBeforePass() — Scheduler 适配
│   ├── adaption_improve_precision   // 精度提升
│   ├── adaption_fallback_load       // Load 降级
│   ├── adaption_combine_split       // 合并/切分优化
│   ├── adaption_scalar_fallback     // 标量回退
│   └── ... (8+ 适配模块)
│
├── AscGraphPass::Run() — 图变换
│   ├── cse_pass                     // 公共子表达式消除
│   ├── cyclic_external_lift_pass    // 循环外提
│   └── cube_fixpip_pass             // Cube FixPipe
│
└── DoAfterPass() — 后续适配
```

#### 8.2 Lifting

`AscIrLowerer::Lifting()` 将融合后的 AscBackend 节点重新提升为 GE 图中的表示,准备后续编译流程。

---

### 9. 平台适配

#### 9.1 BackendSpec

不同 SoC 版本的融合约束通过 `BackendSpec` 配置:

```cpp
// inc/backend/backend_spec.h
struct BackendSpec {
  int max_input_nums_after_fuse;   // A2/A3=8, A5=14
  int concat_max_input_num;        // Concat 最大输入数
  int max_load_num;                // 最大 Load 操作数
  GatherSpec gather_spec;          // Gather 融合规则
  SliceSplitSpec slice_split_spec; // Slice/Split 策略
  TransposeMode transpose_mode;   // Transpose 模式
  int set_local_memory_size;       // L0 内存大小 (8KB)
  PgoSpec pgo_spec;               // PGO 配置
};
```

#### 9.2 SoC 版本体系

- **V1 版本**: SOC "2201" (当前主版本)
- **V35 版本**: 新架构,增加 Cube 算子支持、RegBase API、MicroApiCall 等

---

## 第二部分: 当前 ASCIR 语义模糊与不完备点

### TOP 1: HintGraph / ImplGraph 类型共用导致的语义模糊

**现状**: `HintGraph` 和 `ImplGraph` 都是 `ge::AscGraph` 的类型别名,仅通过 `AscGraphType` 枚举区分。大量字段在两个阶段有不同含义。

**问题**:
- 代码中注释用 `[HI]` (两阶段共用) 和 `[I]` (仅 ImplGraph) 标注字段,但这仅是注释级约束,无编译期保障
- `Axis.bind_block`, `Axis.align`, `Axis.from`, `SchedInfo.loop_axis`, `SchedInfo.exec_condition` 等字段在 HintGraph 阶段实际无意义,但仍可被错误读写
- 某些字段标注不一致: 如 `Axis.size` 标注 `[HI]`,但其语义在两个阶段截然不同 (HintGraph 中是原始维度大小,ImplGraph 中是切分后的迭代次数)
- `vectorized_axis` 和 `vectorized_strides` 仅在 ImplGraph 中有效,但 HintGraph 阶段没有任何防护

**改进建议**:
- 引入类型级区分: 将 `HintGraph` 和 `ImplGraph` 定义为独立类型,通过类型系统保证阶段正确性
- 至少在 `Axis` 和 `AscTensorAttr` 上添加 ImplGraph 专属属性的访问守卫 (如 assert 或 optional 包装)
- 统一字段语义文档,明确每个字段在每个阶段的含义和不变量

### TOP 2: 内存管理模型多重机制交叉,缺乏统一规格

**现状**: ASCIR 中存在多套内存管理机制:

| 机制 | 所在结构 | 用途 |
|------|---------|------|
| `AllocType` | MemAttr | 分配类型 (Global/L1/L2/Buffer/Queue) |
| `Position` | MemAttr | 流水线位置 (GM/VecIn/VecOut/VecCalc) |
| `MemHardware` | MemAttr | 硬件存储 (GM/UB) |
| `reuse_id` | MemAttr + MemOptAttr | 内存复用 (两处定义!) |
| `ref_tensor` | MemOptAttr | inplace 引用 |
| `merge_scope` | MemOptAttr | 合并作用域 |
| `TQue (id/depth/buf_num)` | MemQueAttr | 队列配置 |
| `TBuf (id)` | MemBufAttr | Buffer 配置 |

**问题**:
- `reuse_id` 在 `MemAttr` 和 `MemOptAttr` 中各出现一次,`MemOptAttr.reuse_id` 已标注 "TODO: to be deleted",但仍在使用
- `MemAttr.buf_ids` 和 `MemAttr.name` 也标注 "TODO: to be deleted",存在未清理的技术债
- `Position` → `MemHardware` 的映射关系隐含在 Parser 的 `GetPhyType()` 辅助函数中,而非由 IR 本身保证
- TQue vs TBuf 的选择规则散落在 BufQueAlloc 代码中,缺乏 IR 级别的语义约束
- `merge_scope` 的语义较为模糊: 何时创建、如何传递、与 reuse_id 的交互关系都缺乏规格定义

**改进建议**:
- 清理已标注 "TODO: to be deleted" 的冗余字段 (`MemAttr.buf_ids`, `MemAttr.name`, `MemOptAttr.reuse_id`, `MemQueAttr.name`, `MemBufAttr.name`)
- 统一 `reuse_id` 到单一位置
- 明确 `Position` → `MemHardware` 的派生规则,考虑将其编码为 IR 不变量而非运行时转换
- 为 TQue/TBuf 分配策略制定 IR 级规格,而非仅在代码注释中说明

### TOP 3: 轴变换的追踪和验证不完整

**现状**: 轴支持 `BlockSplit`, `TileSplit`, `MergeAxis` 变换,通过 `Axis.from` 和 `TransInfoRoadOfGraph` 记录变换历史。

**问题**:
- `Axis.from` 记录的是来源轴 ID 列表,但不区分是来自 Split 还是 Merge
- `split_pair_other_id` 仅记录配对轴,不记录切分类型 (Block vs Tile)
- 轴变换历史 (`TransInfoRoadOfGraph`) 独立于轴本身维护,可能与轴状态不一致
- ATT 的 `AscendGraphParser` 需要从 `Axis.type` 反推变换关系并重建 `parent_axis`,这个重建过程脆弱
- 没有显式验证: "Block 切分的外轴必须绑定多核" 或 "Tile 切分的内轴大小必须对齐到向量宽度" 等不变量

**改进建议**:
- 将轴变换树 (Split Tree) 作为 ASCIR 的一等公民,直接编码在 Axis 结构中
- 添加 `Axis.split_type` 字段 (Block/Tile/None),避免从 `Axis.type` 反推
- 在 `CheckValid()` 中添加轴变换一致性验证: 检查 `from` 引用的轴确实存在、切分配对轴互相引用正确等

### TOP 4: ComputeType 粒度不够细,边界语义模糊

**现状**: `ComputeType` 是一个扁平枚举,包含 12 种计算类型。

**问题**:
- `kComputeElewise` 覆盖范围过大: 包含一元运算、二元运算、三元运算 (Where/Select/ClipByValue)、类型转换 (Cast)、比较运算、逻辑运算、Pad/RemovePad 等,但这些在调度和代码生成阶段的行为差异巨大
- `kComputeReduceStore` 的定位模糊: 是 Reduce + Store 的组合语义? 与单独的 `kComputeReduce` + `kComputeStore` 序列是否等价?
- 没有对 `kComputeLoad` 和 `kComputeStore` 的数据搬运方向进行细分 (GM→L1、L1→UB、UB→GM 等)
- Codegen 层面需要通过节点的 `type` 字符串 (如 "Add", "Cast") 进一步区分,说明 `ComputeType` 的抽象粒度不够

**改进建议**:
- 考虑将 `kComputeElewise` 细分为: `kComputeUnary`, `kComputeBinary`, `kComputeTernary`, `kComputeCast`
- 明确 `kComputeReduceStore` 的语义,或将其移除并由 Reduce + Store 组合替代
- 在 `ComputeType` 或新增的 `DataMoveType` 枚举中区分搬运方向和层级

### TOP 5: 张量的逻辑视图与物理视图关系缺乏规格定义

**现状**: `AscTensorAttr` 有两组维度信息:
- 逻辑视图: `axis` + `repeats` + `strides`
- 物理视图: `vectorized_axis` + `vectorized_strides`

**问题**:
- `vectorized_axis` 与 `axis` 的子集关系没有形式化定义: 哪些轴会出现在 vectorized_axis 中? 规则是什么?
- `strides` (逻辑步长) 与 `vectorized_strides` (物理步长) 的语义区别仅靠变量名体现
- 对于 Reduce 操作,哪些轴是归约轴、哪些是保留轴,需要通过对比 `vectorized_strides` (步长为 0 的是归约轴) 来推断,而非直接标注
- 广播轴同样依赖步长为 0 的隐式约定

**改进建议**:
- 明确定义 `vectorized_axis ⊆ axis` 不变量,并在 `CheckValid()` 中验证
- 考虑为轴添加显式的 `role` 属性 (如 `kCompute`, `kReduce`, `kBroadcast`),而非通过步长推断
- 定义逻辑视图→物理视图的标准映射规则文档

### TOP 6: 自定义属性 (ir_attr) 的类型安全不足

**现状**: `AscNodeAttr.ir_attr` 是 `std::unique_ptr<AscIrAttrDefBase>` 类型,通过运行时 `DownCastTo<T>()` 访问具体属性。

**问题**:
- 属性的类型信息完全是运行时的,编译期无法验证
- 不同算子的自定义属性格式散落在各自的注册代码中,缺乏统一的 schema 文档
- `AscIrAttrDefBase::GetAttrValue()` 通过字符串 key 访问,存在拼写错误风险
- 属性的序列化/反序列化依赖 protobuf,但属性 schema 没有独立的 .proto 定义文件

**改进建议**:
- 为每种算子的自定义属性生成静态类型检查代码 (类似 protobuf 的代码生成)
- 建立统一的属性 schema 注册表,与算子注册绑定
- 考虑将常用属性 (如 Reduce 的 axis、Cast 的 dst_type) 提升为 ASCIR 一等字段

### TOP 7: 执行条件 (ExecuteCondition) 语义过于特化

**现状**: `ExecuteCondition` 枚举只有 3 个值:

```cpp
kNoCache, kCacheBlockSplitFusedBroadcastAxis, kCacheBlockSplitOriginBroadcastAxis
```

**问题**:
- 枚举值高度特化到 "Block 切分后广播轴" 这一场景,不具备通用性
- 当出现新的缓存场景时 (如 Reduce 中间结果缓存、Gather 索引缓存),需要扩展枚举,但枚举命名方式难以扩展
- 缺乏对 "缓存条件" 的通用抽象

**改进建议**:
- 考虑将 `ExecuteCondition` 改为基于表达式的条件模型,而非枚举
- 或重新设计为 `{CacheStrategy, TargetAxis}` 的组合,实现更灵活的缓存描述

### TOP 8: V1/V35 版本的算子注册和实现缺乏版本管理规范

**现状**: V35 新增算子放在 `v35/ascir/reg_func/` 下,以 `_v2.cpp` 后缀命名,通过 SOC 版本字符串绑定实现。

**问题**:
- V1 和 V35 的代码目录结构不对称: V1 在 `ascir/reg_func/`,V35 在 `v35/ascir/reg_func/`
- V2 codegen 接口 (`ascir_codegen_v2.h`) 与 V1 不完全兼容,但共用同一注册表
- 新增 SoC 版本需要在多个位置同步修改 (注册、ATT 性能参数、Codegen 头文件)
- 缺乏版本间的自动回退机制: 如果某个算子在 V35 上没有特化实现,不会自动回退到 V1

**改进建议**:
- 建立统一的版本继承机制: V35 自动继承 V1 的注册,仅覆盖需要特化的算子
- 统一目录结构,避免 V1/V35 的不对称布局
- 引入 SoC 能力查询接口,替代硬编码的版本字符串列表

### TOP 9: 临时 Buffer 计算函数的可维护性差

**现状**: 每个算子有自己的 `CalcTmpBufSize()` 函数 (如 `CalcCastTmpSize`, `CalcReduceTmpSize`, `CalcBroadCastTmpSize` 等),实现逻辑各异。

**问题**:
- 临时 buffer 大小的计算高度依赖算子的内部实现细节 (如 Cast 中的中间类型转换、Reduce 的累加缓冲区),但这些知识散落在各个 `.cpp` 文件中
- 计算函数与 AscendC API 的实际内存需求之间缺乏形式化绑定,可能出现不一致
- 部分算子返回固定 magic number (如 `BASIC_TMP_SIZE`, `MAX_TMP_SIZE`),缺乏来源说明
- `TmpBufDesc.life_time_axis_id` 的语义 (API 级 vs 循环级) 对 buffer 复用有重要影响,但缺乏使用文档

**改进建议**:
- 将临时 buffer 需求纳入算子注册的 schema 中,形成声明式定义
- 对常用 buffer 模式 (如 dtype cast 中间 buffer, reduce 累加 buffer) 提炼公共计算模板
- 为 `life_time_axis_id` 的各种取值定义明确的内存复用规则

### TOP 10: 缺乏端到端的 ASCIR 规格验证

**现状**: `AscGraph::CheckValid()` 提供了基础验证 (表达式、轴、执行序、张量、连接),但覆盖不够全面。

**问题**:
- 缺少跨节点的语义验证: 如相邻节点的轴兼容性、数据类型一致性
- 缺少阶段转换的验证: 从 HintGraph 到 ImplGraph 时,应验证所有 ImplGraph 专属字段已正确设置
- 缺少 Codegen 前置条件验证: Codegen 假设 ImplGraph 满足大量不变量 (TQue 已分配、vectorized_axis 已设置等),但缺少前置 assert
- 缺少图结构约束: 如 "Data 节点只能有输出、Output 节点只能有输入"

**改进建议**:
- 分阶段提供验证函数: `CheckHintGraphValid()`, `CheckImplGraphValid()`, `CheckCodegenReady()`
- 将隐式假设转化为显式 assert,在 Debug 模式下全面验证
- 引入 IR Verifier 模式,可在任何 pass 前后运行,快速发现 pass 引入的 IR 违规

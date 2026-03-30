# ASCIR (Ascend Scheduling IR) 规格说明

> 本文档通过走读 `compiler/graph/optimize/autofuse/` 下的代码实现,反向总结出 ASCIR 的定义和规格。

## 1. 概述

ASCIR (Ascend Scheduling IR) 是 AutoFuse 模块的核心中间表示,用于描述融合后算子的**计算语义**与**调度实现**。它位于 AscendIR（图级 IR）和 AscendC（设备代码）之间,是自动融合编译流水线的核心数据结构。

ASCIR 的设计目标:
- **统一表示**:将多种计算模式(Elewise、Broadcast、Reduce、Transpose、Gather、Concat 等)统一到同一套 IR 框架中
- **调度与计算分离**:通过 HintGraph / ImplGraph 两阶段设计,实现计算语义描述与硬件调度决策的解耦
- **符号化表达**:所有尺寸信息使用符号表达式(`Expression`),支持编译期动态 shape

### 1.1 核心源文件

| 文件 | 用途 |
|------|------|
| `ascir/meta/ascir.h` | ASCIR 命名空间定义,类型别名 |
| `inc/graph_metadef/.../ascendc_ir_def.h` | 核心数据结构定义(Axis、Tensor、Node、Graph 属性) |
| `inc/graph_metadef/.../ascendc_ir.h` | AscGraph、AscNode 接口定义 |
| `inc/graph_metadef/.../ascir_register.h` | 算子注册宏和 Builder |
| `inc/graph_metadef/.../ascir_registry.h` | 算子注册表、AscIrAtt/AscIrCodegen 接口 |
| `ascir/generator/ascir_builtin_ops.cpp` | 内置算子注册 |
| `ascir/reg_func/*.cpp` | 各算子的临时 buffer 计算函数 |

---

## 2. 类型系统

### 2.1 核心类型别名

定义于 `ascir` 命名空间 (`ascir/meta/ascir.h`):

```cpp
namespace ascir {
  // 图类型 — HintGraph 和 ImplGraph 共享同一底层类型
  using Graph     = ge::AscGraph;
  using HintGraph = ge::AscGraph;
  using ImplGraph = ge::AscGraph;

  // 节点与遍历
  using NodeView              = ge::AscNodePtr;       // std::shared_ptr<AscNode>
  using NodeViewVisitorConst  = ge::AscNodeVisitor;

  // 轴与符号
  using AxisId   = ge::AxisId;      // int64_t
  using Axis     = ge::Axis;
  using SizeExpr = ge::Expression;  // 符号表达式
  using SizeVar  = ge::SizeVar;     // 符号变量

  // 张量
  using TensorAttr = ge::AscTensor;
  using TensorView = ge::AscTensor;
  using TensorPtr  = ge::AscTensorAttr*;

  // 枚举
  using ComputeType = ge::ComputeType;
  using ComputeUnit = ge::ComputeUnit;
  using ApiType     = ge::ApiType;
  using AllocType   = ge::AllocType;
  using MemHardware = ge::MemHardware;
  using Position    = ge::Position;

  // 标识符类型 (均为 int64_t)
  using Identifier   = int64_t;
  using TensorId     = Identifier;
  using BufId        = Identifier;
  using QueId        = Identifier;
  using MergeScopeId = Identifier;
  using ReuseId      = Identifier;
}
```

### 2.2 常量

```cpp
constexpr int64_t kIdNone = -1;  // 未分配的标识符
```

---

## 3. 枚举定义

### 3.1 图类型

```cpp
enum class AscGraphType : int64_t {
  kHintGraph = 0,   // 提示图：描述计算语义,不含调度决策
  kImplGraph        // 实现图：包含完整调度信息,可直接用于代码生成
};
```

### 3.2 计算类型 (ComputeType)

描述节点执行的计算种类:

```cpp
enum class ComputeType : int32_t {
  kComputeLoad,         // 从 GM 加载数据到 UB
  kComputeStore,        // 从 UB 写回数据到 GM
  kComputeReduceStore,  // Reduce 结果写回 GM
  kComputeElewise,      // 逐元素计算 (Add, Mul, Cast, Relu 等)
  kComputeBroadcast,    // 广播计算
  kComputeReduce,       // 归约计算 (Sum, Max, Mean 等)
  kComputeTranspose,    // 转置
  kComputeConcat,       // 拼接
  kComputeGather,       // 聚集
  kComputeCube,         // 矩阵计算 (MatMul)
  kComputeSplit,        // 切分
  kComputeInvalid       // 无效值
};
```

### 3.3 计算单元 (ComputeUnit)

描述在哪个硬件单元上执行:

```cpp
enum class ComputeUnit : int32_t {
  kUnitNone,     // 无特定单元
  kUnitMTE1,     // Memory Transfer Engine 1 (GM → L1)
  kUnitMTE2,     // Memory Transfer Engine 2 (GM → UB / L1 → UB)
  kUnitMTE3,     // Memory Transfer Engine 3 (UB → GM)
  kUnitScalar,   // 标量计算单元
  kUnitVector,   // 向量计算单元
  kUnitCube,     // 矩阵计算单元
  kUnitInvalid   // 无效值
};
```

### 3.4 API 类型 (ApiType)

```cpp
enum class ApiType : int32_t {
  kAPITypeBuffer,   // 数据搬运 API (Load/Store)
  kAPITypeCompute,  // 计算 API (Elewise/Reduce/...)
  kAPITypeInvalid
};
```

### 3.5 内存分配类型 (AllocType)

```cpp
enum class AllocType : int32_t {
  kAllocTypeGlobal,  // 全局内存 (GM)
  kAllocTypeL1,      // L1 缓存
  kAllocTypeL2,      // L2 缓存
  kAllocTypeBuffer,  // TBuf 分配
  kAllocTypeQueue,   // TQue 分配
  kAllocTypeInvalid
};
```

### 3.6 内存硬件 (MemHardware)

```cpp
enum class MemHardware : int32_t {
  kMemHardwareGM,      // Global Memory
  kMemHardwareUB,      // Unified Buffer
  kMemHardwareInvalid
};
```

### 3.7 位置 (Position)

描述张量在流水线中的位置:

```cpp
enum class Position : int32_t {
  kPositionGM,       // Global Memory (输入/输出)
  kPositionVecIn,    // Vector 计算的输入 buffer
  kPositionVecOut,   // Vector 计算的输出 buffer
  kPositionVecCalc,  // Vector 计算的中间 buffer
  kPositionInvalid
};
```

### 3.8 轴类型 (Axis::Type)

```cpp
enum Type : int32_t {
  kAxisTypeOriginal,     // 原始轴 (来自输入 tensor 的维度)
  kAxisTypeBlockOuter,   // Block 切分的外层轴 (多核维度)
  kAxisTypeBlockInner,   // Block 切分的内层轴
  kAxisTypeTileOuter,    // Tile 切分的外层轴 (循环维度)
  kAxisTypeTileInner,    // Tile 切分的内层轴 (向量化维度)
  kAxisTypeMerged,       // 合并轴 (多个轴合并)
  kAxisTypeInvalid
};
```

### 3.9 执行条件 (ExecuteCondition)

```cpp
enum class ExecuteCondition : int32_t {
  kNoCache = 0,                            // 不缓存,每次执行
  kCacheBlockSplitFusedBroadcastAxis,      // 缓存 Block 切分后融合的广播轴
  kCacheBlockSplitOriginBroadcastAxis,     // 缓存 Block 切分后原始的广播轴
  kConditionInvalid
};
```

### 3.10 轴变换类型 (TransType)

```cpp
enum class TransType : int64_t {
  kSplit = 0,  // 切分变换
  kMerge,      // 合并变换
  kValid       // 有效标记
};
```

---

## 4. 核心数据结构

### 4.1 符号变量 (SizeVar)

用于表示图中的动态符号变量:

```cpp
struct SizeVar {
  int64_t id{};              // 符号 ID (从 0 开始)  [计划删除]
  std::string name;          // 符号名称 (图内唯一) [HintGraph + ImplGraph]
  int64_t const_value{};     // 常量值              [计划删除]
  Type type;                 // kSizeTypeVar 或 kSizeTypeConst
  ge::Expression expr;       // 表达式表示

  enum Type : int32_t {
    kSizeTypeVar = 0,   // 变量
    kSizeTypeConst = 1  // 常量
  };
};
```

### 4.2 轴 (Axis)

轴是 ASCIR 的核心概念,表示计算的循环维度:

```cpp
struct Axis {
  int64_t id{kIdNone};                  // 轴 ID (图内唯一)
  std::string name;                     // 轴名称 (图内唯一) [HI]
  Type type{kAxisTypeInvalid};          // 轴类型            [HI]
  bool bind_block{false};               // 是否绑定到多核    [I]
  ge::Expression size;                  // 轴大小 (符号表达式) [HI]
  ge::Expression align{ge::Symbol(-1)}; // 对齐要求           [I]
  std::vector<int64_t> from;            // 来源轴 (切分/合并) [I]
  int64_t split_pair_other_id{kIdNone}; // 切分配对轴 ID     [I]
  bool allow_oversize_axis{false};      // 允许超大轴
  bool allow_unaligned_tail{true};      // 允许非对齐尾部
};
```

> **注**: 字段标注 `[HI]` 表示在 HintGraph 和 ImplGraph 中都使用,`[I]` 表示仅在 ImplGraph 中有意义。

**轴的生命周期**:
1. **创建**: 原始轴从 tensor shape 维度创建,类型为 `kAxisTypeOriginal`
2. **BlockSplit**: 将原始轴切分为 `kAxisTypeBlockOuter`(多核) + `kAxisTypeBlockInner`
3. **TileSplit**: 将内层轴切分为 `kAxisTypeTileOuter`(循环) + `kAxisTypeTileInner`(向量化)
4. **Merge**: 将多个轴合并为 `kAxisTypeMerged`

### 4.3 轴变换记录 (OneTransInfo)

```cpp
struct OneTransInfo {
  TransType trans_type;           // 变换类型: Split / Merge
  std::vector<AxisPtr> src_axis;  // 源轴
  std::vector<AxisPtr> dst_axis;  // 目标轴
};

using TransInfoRoadOfGraph = std::vector<OneTransInfo>;
```

### 4.4 调度信息 (SchedInfo)

每个节点的调度属性:

```cpp
struct SchedInfo {
  int64_t exec_order{kIdNone};                                  // 执行序号 (小→大) [HI]
  std::vector<int64_t> axis;                                    // 嵌套循环轴 (外→内) [HI]
  int64_t loop_axis{kIdNone};                                   // 最内层 API 计算轴 [I]
  ExecuteCondition exec_condition{ExecuteCondition::kNoCache};  // 缓存条件 [I]
};
```

### 4.5 API 信息 (ApiInfo)

```cpp
struct ApiInfo {
  ApiType type = ApiType::kAPITypeInvalid;              // Buffer 或 Compute [I]
  ComputeType compute_type = ComputeType::kComputeInvalid; // 计算类型 [I]
  ComputeUnit unit = ComputeUnit::kUnitInvalid;         // 计算单元 [I]
};
```

### 4.6 内存属性 (MemAttr)

```cpp
struct MemAttr {
  int64_t tensor_id = kIdNone;                        // 张量 ID
  AllocType alloc_type = AllocType::kAllocTypeGlobal; // 分配类型
  Position position = Position::kPositionGM;          // 流水线位置
  MemHardware hardware = MemHardware::kMemHardwareGM; // 硬件存储
  int64_t reuse_id = kIdNone;                         // 内存复用标识
};
```

### 4.7 队列属性 (MemQueAttr)

```cpp
struct MemQueAttr {
  int64_t id = kIdNone;    // 队列 ID
  int64_t depth{-1};       // 队列深度 (用于双 buffer)
  int64_t buf_num{-1};     // buffer 数量
};
```

### 4.8 Buffer 属性 (MemBufAttr)

```cpp
struct MemBufAttr {
  int64_t id = kIdNone;    // Buffer ID
};
```

### 4.9 优化属性 (MemOptAttr)

```cpp
struct MemOptAttr {
  int64_t reuse_id = kIdNone;       // [计划删除]
  int64_t ref_tensor = kIdNone;     // 引用张量 (inplace)
  int64_t merge_scope = kIdNone;    // 合并作用域 ID
};
```

### 4.10 临时 Buffer 描述 (TmpBufDesc / TmpBuffer)

```cpp
struct TmpBufDesc {
  Expression size;                    // buffer 大小 (符号表达式)
  int64_t life_time_axis_id = -1;    // 生命周期轴: -1=API级, >=0=循环级
};

struct TmpBuffer {
  TmpBufDesc buf_desc;     // 描述
  MemAttr mem{};           // 内存属性
  int64_t id = kIdNone;   // Buffer ID
};
```

---

## 5. 张量属性 (AscTensorAttr)

```cpp
class AscTensorAttr : public ge::AttrGroupsBase {
public:
  // === 逻辑视图 ===
  AscTensorDataType dtype;                    // 数据类型              [HI]
  std::vector<int64_t> axis;                  // 轴 ID 列表            [HI]
  std::vector<ge::Expression> repeats;        // 每个轴的迭代次数       [HI]
  std::vector<ge::Expression> strides;        // 每个轴的索引步长       [HI]

  // === 物理布局 (向量化信息) ===
  std::vector<int64_t> vectorized_axis;       // 在 buffer 中存储的轴   [I]
  std::vector<ge::Expression> vectorized_strides; // buffer 内的步长    [I]

  // === 内存组织 ===
  MemAttr mem{};        // 内存属性 (位置, 硬件, 复用)
  MemQueAttr que{};     // 队列属性 (ID, 深度, buf数)
  MemBufAttr buf{};     // Buffer 属性 (ID)
  MemOptAttr opt{};     // 优化属性 (ref, merge_scope)
};
```

**两层视图设计**:
- **逻辑视图** (`axis` + `repeats` + `strides`): 描述张量的逻辑维度结构和访问模式
- **物理视图** (`vectorized_axis` + `vectorized_strides`): 描述张量在 UB 中的实际存储布局

### 5.1 AscTensor (张量引用)

```cpp
struct AscTensor {
  AscTensorAttr &attr;                // 属性引用 (非拥有)
  const ge::OutDataAnchor &anchor;    // 数据锚点引用 (非拥有)
};
```

---

## 6. 节点属性 (AscNodeAttr)

```cpp
class AscNodeAttr : public ge::AttrGroupsBase {
public:
  std::string name;                             // 节点名 (图内唯一) [HI]
  std::string type;                             // 节点类型 (如 "Load", "Add") [HI]
  SchedInfo sched{};                            // 调度信息
  ApiInfo api{};                                // API 信息
  std::unique_ptr<AscIrAttrDefBase> ir_attr;    // 算子自定义属性
  std::vector<TmpBuffer> tmp_buffers;           // 临时 buffer 列表
};
```

---

## 7. 图属性 (AscGraphAttr)

```cpp
class AscGraphAttr : public ge::AttrGroupsBase {
public:
  int64_t tiling_key = -1;                  // Tiling 键
  std::vector<AxisPtr> axis;                // 图的所有轴定义  [HI]
  TransInfoRoadOfGraph trans_info_road;     // 轴变换历史记录
  std::vector<SizeVarPtr> size_vars;        // 图的所有符号变量 [HI]
  AscGraphType type{AscGraphType::kHintGraph}; // 图类型
};
```

---

## 8. 节点接口 (AscNode)

```cpp
class AscNode : public Node {
public:
  AscNodeInputs inputs;    // 输入张量访问器
  AscNodeOutputs outputs;  // 输出张量访问器
  AscNodeAttr &attr;       // 节点属性引用
};

struct AscNodeInputs {
  AscTensor &operator[](uint32_t index);      // 按索引访问输入
  std::vector<AscTensor *> operator()();       // 获取全部输入
  uint32_t Size();                             // 输入数量
};

struct AscNodeOutputs {
  AscTensor &operator[](uint32_t index);      // 按索引访问输出
  std::vector<AscTensor *> operator()();       // 获取全部输出
};
```

---

## 9. 图接口 (AscGraph)

### 9.1 轴管理

```cpp
class AscGraph {
  // 创建原始轴
  Axis &CreateAxis(const std::string &name, const Expression &size);
  // 创建指定类型的轴 (带来源信息)
  Axis &CreateAxis(const std::string &name, Axis::Type type,
                   const Expression &size, const std::vector<AxisId> &from,
                   AxisId split_peer);
  // 查找轴
  Axis *FindAxis(const int64_t axis_id);
  // 获取所有轴
  std::vector<AxisPtr> GetAllAxis() const;
  // 获取轴变换历史
  TransInfoRoadOfGraph GetAllAxisTransInfo() const;
```

### 9.2 轴变换操作

```cpp
  // Block 切分: 原始轴 → BlockOuter + BlockInner
  std::pair<AxisPtr, AxisPtr> BlockSplit(int64_t axis_id, ...);
  // Tile 切分: 轴 → TileOuter + TileInner
  std::pair<AxisPtr, AxisPtr> TileSplit(int64_t axis_id, ...);
  // 合并多个轴
  AxisPtr MergeAxis(const std::vector<int64_t> &axis_ids, ...);
  // 绑定多核
  bool BindBlock(int64_t outer_id, int64_t inner_id);
```

### 9.3 节点轴操作

将图级轴变换应用到具体节点的调度信息和张量维度上:

```cpp
  // 切分应用到节点
  bool ApplySplit(const AscNodePtr &node, int64_t outer_id, int64_t inner_id);
  // 合并应用到节点
  bool ApplyMerge(const AscNodePtr &node, int64_t merged_axis_id);
  // 重排序应用到节点
  bool ApplyReorder(const AscNodePtr &node, const std::vector<int64_t> &reordered_axis);

  // 分别操作调度轴和张量轴
  bool ApplySchedAxisMerge(const AscNodePtr &node, int64_t merged_axis_id);
  bool ApplyTensorAxisMerge(const AscNodePtr &node, int64_t merged_axis_id);
  bool ApplySchedAxisReorder(const AscNodePtr &node, const std::vector<int64_t> &reordered_axis);
  bool ApplyTensorAxisReorder(const AscNodePtr &node, const std::vector<int64_t> &reordered_axis);

  // 尝试替换节点上的轴引用
  bool TryApplyAxisReplace(const AscNodePtr &node, const Axis &src, const Axis &dst);
```

### 9.4 数据与节点创建

```cpp
  // 创建连续布局的输入数据
  AscOpOutput CreateContiguousData(const char *name, const ge::DataType &dt,
                                    const std::vector<ge::Axis> &axes, ...);
  // 创建连续布局的输出数据
  AscOpOutput CreateContiguousOut(const char *name, const ge::DataType &dt,
                                   const std::vector<ge::Axis> &axes, ...);
  // 添加节点
  AscNodePtr AddNode(ge::Operator &op);
  // 查找节点
  AscNodePtr FindNode(const char *name) const;
```

### 9.5 符号变量管理

```cpp
  graphStatus CreateSizeVar(const Expression &expression);
  Expression CreateSizeVar(const int64_t value);    // 常量
  Expression CreateSizeVar(const std::string &name); // 变量
  std::vector<SizeVarPtr> GetAllSizeVar() const;
```

### 9.6 遍历与验证

```cpp
  AscNodeVisitor GetAllNodes() const;
  AscNodeVisitor GetInputNodes() const;
  void SortByExecOrder();
  bool CheckValid() const;        // 综合验证
  bool CopyFrom(const AscGraph &graph);
  Status AddSubGraph(const AscGraph &graph) const;
};
```

---

## 10. 算子注册系统

### 10.1 注册宏

```cpp
// 基础注册
#define REG_ASC_IR(type)

// 快捷注册
#define REG_ASC_IR_1IO(type)    // 1 输入 1 输出
#define REG_ASC_IR_2I1O(type)   // 2 输入 1 输出
#define REG_ASC_IR_START_NODE(type)  // 起始节点 (Data/Scalar/Output 等)
```

### 10.2 AscirRegister (链式 Builder)

```cpp
class AscirRegister {
  // 输入/输出定义
  AscirRegister &Input(const char *name, const char *datatype_symbol);
  AscirRegister &Output(const char *name, const char *datatype_symbol);
  AscirRegister &DynamicInput(const char *name, const char *datatype_symbol);
  AscirRegister &DynamicOutput(const char *name, const char *datatype_symbol);

  // 数据类型约束
  AscirRegister &DataType(const char *symbol, const TensorType &type_range);
  AscirRegister &DataType(const char *symbol, const OrderedTensorTypeList &range);

  // 计算类型
  AscirRegister &ComputeType(ge::ComputeType compute_type);

  // 自定义属性
  template<class T> AscirRegister &Attr(ge::AscendString &&name);

  // 视图推断策略
  AscirRegister &Views(const std::vector<ViewPolicy> &views_policy);
  // 数据类型推断策略
  AscirRegister &DataTypes(const std::vector<DtypePolicy> &data_types_policy);

  // 临时 buffer 计算函数
  AscirRegister &CalcTmpBufSize(const std::string &func);
  // API Tiling 数据类型
  AscirRegister &ApiTilingDataType(const std::string &name);

  // SoC 版本绑定的实现
  AscirRegister &Impl(const std::vector<std::string> &soc_version, const AscIrImpl &impl);
};
```

### 10.3 ViewPolicy (视图推断策略)

决定输出张量的 shape 如何从输入推断:

```cpp
struct ViewPolicy {
  enum ViewType { kElementWise, kReduce, kBroadCast, kInvalid };
  ViewType view_type;
  uint32_t use_input_index;                     // ElementWise: 使用哪个输入的 shape
  std::string reduce_axis_attr_name;            // Reduce: 归约轴属性名
  std::vector<uint32_t> broad_cast_input_indexs; // BroadCast: 参与广播的输入索引
};
```

### 10.4 DtypePolicy (数据类型推断策略)

```cpp
struct DtypePolicy {
  enum PolicyType { kUseInput, kPromptInput, kUseDtype, kInvalid };
  PolicyType policy_type;
  uint32_t use_input_index;     // 使用第几个输入的类型
  ge::DataType data_type;       // 或指定固定类型
};
```

### 10.5 实现接口

每个 ASCIR 算子需要提供两个实现:

```cpp
// ATT 性能模型接口
class AscIrAtt {
  virtual uint32_t GetInnerDimPromptAlignSize() const;   // 内层维度对齐大小 (默认 32)
  virtual uint32_t GetOuterDimPromptAlignSize() const;   // 外层维度对齐大小 (默认 1)
  virtual void *GetApiPerf() const = 0;                  // API 性能参数
  virtual void *GetAscendCApiPerfTable() const = 0;      // AscendC API 性能表
};

// 代码生成接口
class AscIrCodegen {
  virtual std::string GetApiCallName() const;            // API 调用类名
  virtual std::string GetApiName() const;                // API 名称
  virtual std::vector<std::string> LoadApiHeaderFiles() const;    // 加载头文件
  virtual std::vector<std::string> IncludeApiHeaderFiles() const; // 包含头文件
  virtual std::vector<std::unique_ptr<TmpBufDesc>> CalcTmpBufSize(const AscNode &node); // 临时 buffer
  virtual bool IsVectorFunctionSupported(const AscNode &node) const;
  virtual bool IsScalarInputSupported(const std::vector<bool> &is_scalar_list) const;
  virtual bool IsInplaceSupported(const AscNode &node) const;
  virtual bool IsBrcInlineSupported(const AscNode &node) const;
  virtual bool IsNodeValid(const AscNode &node) const;
  virtual std::pair<std::vector<DataType>, std::vector<DataType>>
    GetConversionDtype(const AscNode &node);
};
```

### 10.6 SoC 绑定实现

```cpp
struct AscIrImpl {
  AscIrAttCreator att;           // AscIrAtt 工厂函数
  AscIrCodegenCreator codegen;   // AscIrCodegen 工厂函数
  std::vector<std::pair<std::string, OrderedTensorTypeList>> support_dtypes; // 支持的数据类型
};
```

---

## 11. 内置算子清单

### 11.1 数据搬运算子

| 算子名 | ComputeType | 输入 | 输出 | 说明 |
|--------|-------------|------|------|------|
| Data | kComputeLoad | - | y | 输入数据节点 (起始节点) |
| Scalar | kComputeLoad | - | y | 标量输入节点 (起始节点) |
| Output | kComputeStore | x | - | 输出数据节点 (起始节点) |
| Workspace | kComputeStore | x | - | 工作空间节点 (起始节点) |
| Load | kComputeLoad | x | y | GM → UB 数据加载 |
| Store | kComputeStore | x | y | UB → GM 数据写回 |

### 11.2 逐元素算子 (kComputeElewise)

| 算子名 | 输入 | 输出 | 说明 |
|--------|------|------|------|
| Add | x1, x2 | y | 加法 |
| Sub | x1, x2 | y | 减法 |
| Mul | x1, x2 | y | 乘法 |
| Div | x1, x2 | y | 除法 |
| TrueDiv | x1, x2 | y | 真除法 |
| Axpy | x1, x2 | y | a*x + y |
| Maximum | x1, x2 | y | 最大值 |
| Minimum | x1, x2 | y | 最小值 |
| Pow | x1, x2 | y | 幂运算 |
| Cast | x(T1) | y(T2) | 类型转换 |
| Neg | x | y | 取反 |
| Abs | x | y | 绝对值 |
| Exp | x | y | 指数 |
| Ln | x | y | 对数 |
| Sqrt | x | y | 平方根 |
| Rsqrt | x | y | 倒数平方根 |
| Reciprocal | x | y | 倒数 |
| Relu | x | y | ReLU 激活 |
| LeakyRelu | x | y | LeakyReLU |
| Sigmoid | x | y | Sigmoid |
| Tanh | x | y | Tanh |
| Gelu | x | y | GELU |
| Erf | x | y | 误差函数 |
| Sign | x | y | 符号函数 |
| Isnan | x | y | NaN 检测 |
| IsFinite | x | y | 有限值检测 |
| ClipByValue | x, min, max | y | 裁剪 |
| Where | cond, x1, x2 | y | 条件选择 |
| Select | cond, x1, x2 | y | 条件选择 |
| Compare(Ge/Eq/Ne/Gt/Le/Lt) | x1, x2 | y | 比较运算 |
| LogicalAnd/Or/Not | x1[,x2] | y | 逻辑运算 |
| BitwiseAnd | x1, x2 | y | 按位与 |
| FloorDiv | x1, x2 | y | 整除 |

### 11.3 复杂计算算子

| 算子名 | ComputeType | 输入 | 输出 | 说明 |
|--------|-------------|------|------|------|
| Broadcast | kComputeBroadcast | x | y | 广播 |
| Reduce (Sum/Max/Min/Mean/Prod/Any/All) | kComputeReduce | x | y | 归约 |
| Transpose | kComputeTranspose | x | y | 转置 |
| Concat | kComputeConcat | x (dynamic) | y | 拼接 |
| Split | kComputeSplit | x | y (dynamic) | 切分 |
| Gather | kComputeGather | params, indices | y | 聚集 |
| MatMul | kComputeCube | x1, x2 | y | 矩阵乘法 |
| Pad | kComputeElewise | x | y | 填充 |
| RemovePad | kComputeElewise | x | y | 去填充 |

### 11.4 V35 新增算子 (V2)

扩展了数学函数集: `Sin`, `Cos`, `Tan`, `Sinh`, `Cosh`, `Asin`, `Acos`, `Atan`, `Asinh`, `Acosh`, `Atanh`, `Erf`, `Erfc`, `Gelu`, `Digamma`, `Exp2`, `Log2`, `Mod` 等。

---

## 12. 调度结果数据结构

### 12.1 ScheduleGroup

```cpp
struct ScheduleGroup {
  std::vector<ge::AscGraph> impl_graphs;   // 该组的所有 ImplGraph
  std::map<std::string, std::string> graph_name_to_score_funcs; // 图名→评分函数
  bool double_buffer{false};               // 是否使用双 buffer
};
```

### 12.2 ScheduledResult

```cpp
enum class CubeTemplateType : int32_t {
  kDefault = -1, kFixpip, kCommon, kUBFuse, kL2Fuse
};

struct ScheduledResult {
  std::vector<ScheduleGroup> schedule_groups;   // 调度分组
  std::map<size_t, std::map<size_t, std::map<std::string, ge::Expression>>> var_relations; // 变量关系
  ge::AscendString score_func;                   // 评分函数
  bool is_reduce_mem_reuse{false};               // Reduce 内存复用
  bool enable_group_parallel{false};             // 分组并行
  CubeTemplateType cube_type{kDefault};          // Cube 模板类型
};
```

### 12.3 FusedScheduledResult (最终调度结果)

```cpp
struct FusedScheduledResult {
  ge::AscendString fused_graph_name;                        // 融合图名称
  std::vector<ge::AscNodePtr> input_nodes;                  // 输入节点
  std::vector<ge::AscNodePtr> output_nodes;                 // 输出节点
  std::vector<ge::AscNodePtr> workspace_nodes;              // 工作空间节点
  std::vector<ge::Expression> origin_vars;                  // 原始符号变量
  std::vector<std::vector<ScheduledResult>> node_idx_to_scheduled_results; // 每个节点的调度结果
};
```

---

## 13. HintGraph 与 ImplGraph 对比

| 特性 | HintGraph | ImplGraph |
|------|-----------|-----------|
| 图类型 | `kHintGraph` | `kImplGraph` |
| 轴类型 | `kAxisTypeOriginal` | 含 Block/Tile 切分轴 |
| 轴绑定 | 无 `bind_block` | 有多核绑定 |
| `loop_axis` | `kIdNone` | 指定最内层计算轴 |
| `exec_condition` | `kNoCache` | 可能有缓存条件 |
| `vectorized_axis` | 未设置 | 已确定向量化轴 |
| `vectorized_strides` | 未设置 | 已确定 buffer 步长 |
| Queue/Buf 分配 | 未分配 | 已分配 TQue/TBuf |
| 对齐信息 | 未计算 | `align` 字段已设置 |

**关键设计点**: HintGraph 和 ImplGraph 共享同一底层类型 `ge::AscGraph`,通过 `AscGraphType` 枚举字段区分。这意味着同一份代码可以操作两种图,但也导致了某些字段在不同阶段的语义模糊。

---

## 14. 数据流模型

ASCIR 使用 **数据锚点 (DataAnchor)** 模型建立节点间数据依赖:

```
Data(GM) ──→ Load ──→ Elewise/Broadcast/Reduce ──→ Store ──→ Output(GM)
  │              │              │                       │
  └─ Position:GM └─ VecIn      └─ VecCalc/VecOut       └─ GM
```

典型数据流:
1. `Data` 节点: 声明输入张量 (Position=GM)
2. `Load` 节点: 从 GM 搬运到 UB (Position=VecIn, AllocType=Queue)
3. 计算节点: 在 UB 上计算 (Position=VecOut/VecCalc, AllocType=Queue/Buffer)
4. `Store` 节点: 从 UB 写回 GM (Position=GM)
5. `Output` 节点: 声明输出张量

---

## 15. 内存管理模型

### 15.1 TQue (任务队列)

用于流水线化数据搬运和计算:
- **深度 (depth)**: 队列中的 buffer 数量,depth=2 实现双 buffer
- **Position**: 决定是输入队列 (VecIn)、输出队列 (VecOut) 还是计算队列 (VecCalc)

### 15.2 TBuf (静态 Buffer)

用于不需要流水线化的中间结果:
- 分配在 UB 上的静态内存区域
- 通过 `BufId` 标识

### 15.3 内存复用

- **reuse_id**: 相同 reuse_id 的张量共享同一物理内存
- **merge_scope**: 合并作用域,控制哪些张量的内存可以合并
- **ref_tensor**: 引用张量,实现 inplace 操作

---

## 16. 验证规则

`AscGraph::CheckValid()` 执行以下验证:
- `CheckExprValid()`: 表达式合法性
- `CheckAxisValid()`: 轴定义完整性
- `CheckExecOrderValid()`: 执行顺序无冲突
- `CheckTensorValid()`: 张量属性一致性
- `CheckNodeConnectionValid()`: 节点连接完整性

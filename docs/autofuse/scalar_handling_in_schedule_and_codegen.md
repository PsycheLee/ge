# AutoFuse 中 Schedule 和 Codegen 对 Scalar 的处理分析

> 本文档梳理 `compiler/graph/optimize/autofuse/` 下 Schedule 和 Codegen 模块对 Scalar 的特殊处理逻辑。

---

## 1. Scalar 的两种场景

在 AutoFuse 的 ASCIR 中，Scalar 存在两种语义不同的场景：

| 场景 | 节点类型 | 含义 | 判定方式 |
|------|---------|------|---------|
| **场景一：Scalar 常量** | `Scalar` | 编译时即可获得的标量常量值 | `ge::ops::IsOps<ge::ascir_op::Scalar>(node)` |
| **场景二：Data repeat=1** | `Data` | 图的输入是一个标量（所有维度的 repeat 均为 1） | `ascgen_utils::IsScalarInput(repeats)` — 检查所有 repeat 是否等于符号表达式 `One` |

### 1.1 Scalar 节点定义

**文件**: `build/ascir_builtin_ops/ascir_ops.h:179-260`

```cpp
struct Scalar : public ge::Operator {
  static constexpr const char *Type = "Scalar";
  AscNodeAttr &attr;
  struct AscScalarIrAttrDef : public AscIrAttrDefBase {
    graphStatus GetValue(std::string& value) const;
    graphStatus SetValue(std::string value);
    graphStatus GetIndex(int64_t& index) const;
    graphStatus SetIndex(int64_t index);
  };
  AscScalarIrAttrDef &ir_attr;
  AscOpOutput y;  // 仅有一个输出
};
```

- **ComputeType**: `kComputeLoad`
- **无输入**: Scalar 是起始节点（类似 Data / Output）
- 属性中存储标量值（`ir_attr.SetValue("2.0")`）和索引

### 1.2 IsScalarInput 判定（repeat=1 场景）

**文件**: `common/common_utils.cpp:519-522`

```cpp
bool IsScalarInput(const std::vector<ge::Expression> &repeats) {
  return std::all_of(repeats.begin(), repeats.end(),
                     [](const ge::Expression &repeat) { return ExpressEq(repeat, One); });
}
```

逻辑：tensor 的 `repeats` 向量中每个元素都等于符号常量 `One`（即 `ge::Symbol(1)`），则认为是标量输入。

---

## 2. Schedule 模块对 Scalar 的处理

### 2.1 工具函数

#### 2.1.1 `ScheduleUtils::IsIOBuffer()`
**文件**: `optimize/schedule_utils.h:83-86`

```cpp
static bool IsIOBuffer(const ge::NodePtr &node) {
  return ge::ops::IsOps<ge::ascir_op::Scalar>(node) ||
         ge::ops::IsOps<ge::ascir_op::Data>(node) ||
         ge::ops::IsOps<ge::ascir_op::Output>(node);
}
```
将 Scalar 与 Data、Output 归为同一类 IO 缓冲节点，在调度中跳过计算相关处理。

#### 2.1.2 `ScheduleUtils::IsConstantScalar()`
**文件**: `optimize/schedule_utils.h:88-90`

```cpp
static bool IsConstantScalar(const ge::Node *const node) {
  return ge::ops::IsOps<ge::ascir_op::Scalar>(node) || ge::ops::IsOps<ge::ascir_op::IndexExpr>(node);
}
```
判断节点是否是常量标量（Scalar 或 IndexExpr）。

#### 2.1.3 `ScheduleUtils::IsScalarBroadcastNode()`
**文件**: `optimize/schedule_utils.cpp:696-707`

```cpp
bool ScheduleUtils::IsScalarBroadcastNode(const ascir::NodeView &node) {
  if (!IsBroadcast(node)) { return false; }
  if (node->GetOutDataNodesSize() != 1UL || node->GetInDataNodesSize() != 1UL) { return false; }
  return ascgen_utils::IsScalarInput(node->inputs[0].attr.repeats);
}
```
判断 Broadcast 节点的输入是否为标量（repeat=1 场景），且仅支持单输入单输出。

#### 2.1.4 `ScheduleUtils::IsScalarBrc()`
**文件**: `optimize/schedule_utils.cpp:709-717`

```cpp
bool ScheduleUtils::IsScalarBrc(const ge::AscNodePtr &node) {
  if (!IsBroadcast(node)) { return false; }
  const auto &repeats = node->inputs[0].attr.repeats;
  return std::all_of(repeats.begin(), repeats.end(), [](const ge::Expression &repeat) {
    return ascgen_utils::ExpressEq(repeat, ge::sym::kSymbolOne);
  });
}
```
与 `IsScalarBroadcastNode` 类似，但不限制输入输出节点数，是更通用的检测接口。

---

### 2.2 连续 Broadcast 检测中的 Scalar 处理

**文件**: `optimize/autoschedule/schedule.cpp:58-98`
**函数**: `IsContinuesBroadcast()`

```cpp
const auto &in_nodes = pre_node->GetInDataNodes();
if (ge::ops::IsOps<ge::ascir_op::Scalar>(in_nodes.at(0UL))) {
  GELOGD("Input of Broadcast[%s] is Scalar[%s], support.", ...);
  return true;
}
```

**处理逻辑**: 当检测到 Broadcast 链的最前端输入是 Scalar 节点时，直接判定为"连续 Broadcast"，不再检查向量化轴的兼容性。这是因为 Scalar 没有实质的轴维度，天然可以与任何 Broadcast 合并。

---

### 2.3 节点缓存标记中的 Scalar 处理

**文件**: `optimize/autoschedule/node_cache_marker.cpp:104-124`
**类**: `NodeCacheMarker`
**函数**: `DoesNodeNeedCache(const ge::AscNodePtr &node)`

```cpp
if (ScheduleUtils::IsBroadcast(node) &&
    ge::ops::IsOps<ge::ascir_op::Scalar>(node->GetInDataNodes().at(0))) {
  // Scalar+Broadcast: 用输出轴信息，repeat 全部设为 One
  in_axis = node->outputs[0].attr.axis;
  const std::vector<ge::Expression> all_one_repeats(in_axis.size(), ge::ops::One);
  in_repeats = all_one_repeats;
} else {
  in_axis = node->inputs[0].attr.axis;
  in_repeats = node->inputs[0].attr.repeats;
}
```

**处理逻辑**: 对于 Scalar → Broadcast 模式，Scalar 没有有效的输入轴信息，因此使用 Broadcast 的**输出**轴作为输入轴，并将 `in_repeats` 全部设为 `One`。这样后续的缓存判定才能正确比较输入/输出 repeat 的变化来决定是否需要缓存。

---

### 2.4 Scalar Broadcast 优化 Pass

**文件**: `optimize/graph_pass/scalar_broadcast_optimization.cpp`
**类**: `ScalarBroadcastOptimizationPass`

这是 Schedule 阶段的关键优化，目标是**移除标量后多余的 Broadcast 节点**。

#### 2.4.1 `GetNodeScalarInputList()` (行 31-41)

```cpp
for (size_t i = 0UL; i < is_scalar_list.size(); ++i) {
  is_scalar_list[i] = ascgen_utils::IsScalarInput(asc_node->inputs[i].attr.repeats);
}
```
遍历节点的每个输入，检查 repeat 是否全为 1，标记哪些输入是标量。

#### 2.4.2 `IsNextNodeSupportScalarInput()` (行 43-108)

判断 Broadcast 下游节点是否支持直接接收标量输入（无需 Broadcast 展开）：

1. 排除高阶 API（VectorFunction）节点
2. 检查节点是否支持全部输入为 Scalar
3. 检查特定输入位置是否支持 Scalar
4. 若当前位置不支持，尝试**交换两个输入的顺序**使标量位于支持的位置
5. 交换前还需确认另一个输入不是标量（避免双标量场景不支持交换）

#### 2.4.3 `RunPass()` (行 110-160)

主流程：
1. 找到 Scalar Broadcast 节点
2. 向下搜索连续的 Broadcast 节点链
3. 检查链末端的下游节点是否支持标量输入
4. 若支持，将 Scalar 源直接连接到下游节点，**删除所有中间 Broadcast 节点**

---

### 2.5 后处理：Scalar 回退为 Broadcast

**文件**: `autofuse/post_process/scheduler_adapter/adaption_fallback_scalar.h`

#### 2.5.1 `FallbackScalar()` (行 22-54)

```cpp
for (const auto &node : asc_graph.GetAllNodes()) {
  if (node->GetType() != kScalarType) { continue; }
  // scalar直接链接store不需要修改类型
  if (next_node->GetType() != kStoreType) { continue; }
  // 仅在 Scalar → Store 场景下插入 Broadcast
  asc_adapt::CreateAndUpdateBroadcastNodeInfo(asc_graph, node, connect_node, tensor_info);
}
```

**处理逻辑**: 仅在 Scalar 直连 Store 的场景下，在 Scalar 和 Store 之间插入 Broadcast 节点。因为 Store 不支持直接写入标量，需要先广播到目标 shape。

#### 2.5.2 `FallbackScalarWithoutCheckType()` (行 58-90)

不检查下游节点类型，对所有 Scalar 节点都插入 Broadcast。这是更保守的策略，用于 Scheduler 尚未完成所有节点类型 Scalar Broadcast 删除流程时的过渡方案。

---

### 2.6 后处理：Scalar 节点属性补全

**文件**: `autofuse/post_process/scheduler_adapter/adaption_complete_node_attrs.h`

#### 补轴信息获取时跳过 Scalar（行 41-50）

```cpp
if (node->GetType() != kScalarType) {
  peer_out_node = node;
  break; // Scalar没有tensor信息，获取第一个非scalar给后续节点补轴
}
// 前面是scalar场景，需要根据graph来补轴
if (peer_out_node->GetType() == kScalarType) {
  // 前驱节点都是scalar，从图上获取tensor信息
  tensor_attr->axis = axis;
  tensor_attr->repeats = repeats;
}
```

**处理逻辑**: Scalar 节点没有有效的 tensor 轴信息。补轴时优先从非 Scalar 前驱节点获取轴信息，若前驱全是 Scalar，则从图级别获取。

#### Scalar 节点输出补轴（行 135-141）

```cpp
if (node->GetType() == kScalarType) {
  tensor_attr->axis = axis;
  tensor_attr->repeats.clear();
  tensor_attr->strides.clear();
  for (size_t j = 0U; j < axis.size(); ++j) {
    tensor_attr->repeats.push_back(kSymbolOne);  // repeat 全部设为 1
```

**处理逻辑**: Scalar 节点的 tensor 轴信息原始为空，后处理为其填充 `repeat=1` 和 `stride=0`。

#### 删除无效轴时 Scalar 特殊处理（行 344）

```cpp
// kScalarType补轴只补了axis，没补repeats和strides，
// 因此scalar没有repeats和strides，不需要删除
if ((!tensor_attr->repeats.empty()) && (!tensor_attr->strides.empty())) {
  tensor_attr->repeats.erase(...);
  tensor_attr->strides.erase(...);
}
```

---

## 3. Codegen 模块对 Scalar 的处理

### 3.1 Tensor 类中的 Scalar 表示

**文件**: `codegen/codegen_kernel.h:93-168`
**类**: `Tensor`

```cpp
class Tensor : public Variable {
  bool is_constant{false};                     // 场景一：编译时常量 Scalar
  bool is_ub_scalar{false};                    // 场景二：Data repeat=1 的 UB 标量
  bool need_gen_get_value_of_ub_scalar{false}; // 是否需要生成 GetValue 代码
  bool need_duplicate_value_of_ub_scalar{false}; // 是否需要 Duplicate 到 block tensor

  std::string const_value;       // 常量值字符串
  std::string ub_scalar_name;    // UB 标量变量名
  ascir::SizeExpr const_value_expr; // 常量值表达式

  bool IsUbScalar() const  { return is_ub_scalar && need_gen_get_value_of_ub_scalar; }
  bool IsConstScalar() const { return is_constant; }
  bool IsAnyScalar() const { return IsUbScalar() || IsConstScalar(); }
  std::string GetScalarValue() const { return IsUbScalar() ? ub_scalar_name : const_value; }
};
```

### 3.2 Tensor 初始化

#### 3.2.1 常量 Scalar 构造（场景一）

**文件**: `codegen/codegen_kernel.cpp:223-235`

```cpp
// 通过表达式值初始化
Tensor::Tensor(const ascir::TensorAttr &tensor, std::string &dtype_name,
               const ascir::SizeExpr &value, const std::string &tensor_name)
    : Tensor(tensor, dtype_name, tensor_name) {
  this->const_value_expr = value;
  this->is_constant = true;
}

// 通过字符串值初始化
Tensor::Tensor(const std::string &value, const ascir::TensorAttr &tensor,
               std::string &dtype_name, const std::string &tensor_name)
    : Tensor(tensor, dtype_name, tensor_name) {
  this->const_value = value;
  this->is_constant = true;
}
```

#### 3.2.2 UB Scalar 检测（场景二）

**文件**: `codegen/codegen_kernel.cpp:237-260`
**函数**: `Tensor::Init()`

```cpp
is_ub_scalar = (this->axis_size.size() > 0U);
for (auto &repeate : this->axis_size) {
  if (repeate != One) {
    is_ub_scalar = false;
    break;
  }
}
```

**逻辑**: 若 tensor 有轴信息且所有轴的 size 都等于 `One`，则标记为 `is_ub_scalar = true`。

---

### 3.3 UB Scalar 代码生成

#### 3.3.1 标量值提取 `InitUbScalar()`

**文件**: `codegen/codegen_kernel.cpp:262-271`

```cpp
ss << ub_scalar_name << " = " << name << ".GetValue(0);" << std::endl;
```

生成代码：从 LocalTensor 中提取第 0 个元素的值到标量变量。

#### 3.3.2 标量值复制 `GenDuplicateValueOfUbScalar()`

**文件**: `codegen/codegen_kernel.cpp:273-285`

```cpp
ss << "AscendC::PipeBarrier<PIPE_ALL>();" << std::endl;
ss << "Duplicate(" << this->name << "[0], " << ub_scalar_name
   << ", 32/sizeof(" << dtype_name << "));" << std::endl;
ss << "AscendC::PipeBarrier<PIPE_V>();" << std::endl;
```

将标量值通过 `Duplicate` 复制到 block tensor 的多个位置，前后加入 PipeBarrier 同步。

#### 3.3.3 标量变量定义 `DefineUbScalar()`

**文件**: `codegen/codegen_kernel.cpp:287-295`

```cpp
ss << dtype_name << " " << ub_scalar_name << ";" << std::endl;
```

生成 AscendC 中的标量变量声明。

---

### 3.4 UB Scalar 优化决策

#### 3.4.1 `ParseUbScalarOptimizationInfo()`

**文件**: `codegen/codegen_kernel.cpp:1047-1080`
**类**: `Kernel`

```cpp
if (t.is_ub_scalar && !ge::ops::IsOps<ge::ascir_op::Scalar>(node) && !is_all_link_vf) {
  // 遍历下游节点，判断是否需要生成 GetValue
  for (auto &out : node->outputs()) {
    for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
      auto next_node = ...;
      t.need_duplicate_value_of_ub_scalar = IsSupportBlkTensorInput(next_node) ? true : ...;
      GE_CHK_STATUS_RET(OutputTensorIsUbScalar(next_node, is_ub_scalar));
      if (!is_ub_scalar) {
        a_tenor_of_next_node_is_not_ub_scalar = true;
        is_next_node_support_ub_scalar = IsNextNodeSupportScalar(next_node);
        break;
      }
    }
  }
  t.need_gen_get_value_of_ub_scalar = a_tenor_of_next_node_is_not_ub_scalar && is_next_node_support_ub_scalar;
}
```

**决策逻辑**:
- 条件：当前 tensor 是 `is_ub_scalar`，且节点不是 Scalar 类型，且不是全部连接 VectorFunc 节点
- 设置 `need_gen_get_value_of_ub_scalar = true` 当且仅当：
  1. 下游节点的输出 tensor 存在非 ub_scalar 的
  2. 该下游节点在支持标量输入的白名单中

#### 3.4.2 `IsNextNodeSupportScalar()`

**文件**: `codegen/codegen_kernel.cpp:1007-1012`

```cpp
std::set<std::string> support_ub_scalar_nodes = {
  Load::Type, Store::Type, Div::Type, TrueDiv::Type, Mul::Type,
  Add::Type, Sub::Type, Minimum::Type, Maximum::Type,
  LogicalOr::Type, LogicalAnd::Type, Broadcast::Type,
  ClipByValue::Type, Eq::Type, Ne::Type, Gt::Type, Lt::Type,
  Ge::Type, Le::Type, Pow::Type, Where::Type
};
```

支持标量输入的算子白名单，共 21 种。

#### 3.4.3 `OutputTensorIsUbScalar()`

**文件**: `codegen/codegen_kernel.cpp:1014-1035`
**类**: `Kernel`

遍历节点的所有输出 tensor，对每个构造临时 `Tensor` 对象并调用 `Init()`，若任一输出不是 ub_scalar 则返回 false。

#### 3.4.4 `ParseScalarNeedGenBlkTensors()`

**文件**: `codegen/codegen_kernel.cpp:1123-1139`
**类**: `Kernel`

```cpp
if (!IsOps<Scalar>(node)) { return ge::SUCCESS; }
for (auto &out : node->outputs()) {
  for (auto &peer_input : out->anchor.GetPeerInDataAnchors()) {
    if (IsSupportBlkTensorInput(next_node)) {
      this->tpipe.need_gen_blk_tensors.emplace_back(id);
      break;
    }
  }
}
```

仅对 Scalar 节点（场景一），检查下游节点是否需要 block tensor 版本的输入，若需要则记录到 `need_gen_blk_tensors`。

---

### 3.5 图校验中跳过 Scalar 节点

**文件**: `codegen/codegen_graph_check.cpp:175-194`
**函数**: `IsRepeatStrideValid()`

```cpp
if (node->GetType() == "Scalar" || node->GetType() == "Data" ||
    node->GetType() == "Output" || node->GetType() == "Workspace") {
  continue;  // 跳过 repeat/stride 一致性校验
}
```

Scalar、Data、Output、Workspace 节点不参与 repeat/stride 一致性校验。

---

### 3.6 API Call 中的 Scalar 代码生成

#### 3.6.1 二元运算 `BinaryApiCall::Generate()`

**文件**: `codegen/api_call/elewise/binary_api_call.cpp:28-102`

三种分支：

| 分支 | 条件 | 生成代码 |
|------|------|---------|
| **双标量** | `x1.IsAnyScalar() && x2.IsAnyScalar()` | `Adds(y[...], (dtype)x1_val, (dtype)x2_val)` |
| **单标量** | `x1.IsAnyScalar() \|\| x2.IsAnyScalar()` | `Adds(y[...], x1[...], (dtype)x2_val, size)` 或带模板参数的 `Divs<dtype, is_scalar_latter>(...)` |
| **无标量** | 均非标量 | `Add(y[...], x1[...], x2[...], size)` |

**关键处理**：当 `input[0]` 是标量而 `input[1]` 不是时，**交换操作数顺序**（`switch_scalar = true`），因为 Scheduler 无法调换顺序，需要 Codegen 处理。对于 `Div`/`Sub` 等不满足交换律的运算，使用模板参数 `is_scalar_latter` 区分标量在前还是在后。

#### 3.6.2 Broadcast `BroadcastApiCall::Generate()`

**文件**: `codegen/api_call/broadcast/broadcast_api_call.cpp:241-294`
**函数**: `BroadcastScalar()`

```cpp
if (in.is_constant) {
  ss << "Duplicate(" << out << "[...], " << in.name << ", " << out.actual_size << ")";
} else if (in.is_ub_scalar) {
  ss << "Duplicate(" << out << "[...], " << in.ub_scalar_name << ", " << out.actual_size << ")";
}
```

当 Broadcast 输入是标量时，使用 `Duplicate` API 将标量值填充到整个输出 tensor：
- **场景一** (`is_constant`): 直接使用常量值名
- **场景二** (`is_ub_scalar`): 使用从 UB 提取的标量变量名

#### 3.6.3 Compare `CompareApiCall::Generate()`

**文件**: `codegen/api_call/elewise/compare_api_call.cpp:60-100`

```cpp
if (x2.IsAnyScalar()) {
  // 标量比较，使用 CompareScalarExtend 或 CompareExtend 带 block tensor
  ss << "CompareScalarExtend(" << y << ", " << x1 << ", " << x2_scalar << ", CMPMODE::" << api_name_ << ", ...)";
}
```

#### 3.6.4 Where `WhereApiCall::Generate()`

**文件**: `codegen/api_call/elewise/where_api_call.cpp:78-141`

Where 有三个输入 (x1, x2, x3)，x2 和 x3 都可能是标量，使用模板参数组合：
- `Where<true, true>(...)` — x2、x3 都是标量
- `Where<true, false>(...)` — 仅 x2 是标量
- `Where<false, true>(...)` — 仅 x3 是标量
- `Where(...)` — 都不是标量

#### 3.6.5 Pow `PowApiCall::Generate()`

**文件**: `codegen/api_call/elewise/pow_api_call.cpp:42-82`

底数 x1 和指数 x2 都可能是标量，分别生成不同的 API 调用。

#### 3.6.6 ClipByValue `ClipByValueApiCall::Generate()`

**文件**: `codegen/api_call/elewise/clip_by_value_api_call.cpp:58-95`

三个输入 (x1, x2, x3) 均可能为标量，独立判断每个输入是否为标量场景。

---

### 3.7 API Call 后处理：标量值提取与同步

**文件**: `codegen/codegen_kernel.cpp:1764-1811`
**类**: `ApiCall`
**函数**: `PostProcess()`

```cpp
if (ub.is_ub_scalar && !current_axis.empty()) {
  if (ub.need_gen_get_value_of_ub_scalar) {
    // 1. 生成硬件事件同步 (MTE2_S 或 V_S)
    std::string sync_type = (this->type == Load::Type) ? "MTE2_S" : "V_S";
    ss << "event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::" << sync_type << "));";
    ss << "SetFlag<HardEvent::" << sync_type << ">(eventID);";
    ss << "WaitFlag<HardEvent::" << sync_type << ">(eventID);";

    // 2. 提取标量值: ub_scalar_name = tensor.GetValue(0);
    GE_CHK_STATUS_RET(ub.InitUbScalar(tmp));

    // 3. 若需要，复制到 block tensor: Duplicate(tensor[0], ub_scalar_name, 32/sizeof(dtype));
    if (ub.need_duplicate_value_of_ub_scalar) {
      GE_CHK_STATUS_RET(ub.GenDuplicateValueOfUbScalar(tmp));
    }
  }
}
```

**处理逻辑**: 在 API Call 执行后，如果输出是 UB 标量且需要提取值：
1. 先用 `SetFlag/WaitFlag` 确保数据搬运（Load）或计算（Vector）完成
2. 调用 `GetValue(0)` 提取标量值
3. 如果下游需要 block tensor 格式，通过 `Duplicate` 复制并加 `PipeBarrier` 同步

---

## 4. 处理流程总结

### 4.1 场景一 (Scalar 常量) 端到端流程

```
Scalar 节点 (编译时常量)
  │
  ├── [后处理] FallbackScalar: 若直连 Store，插入 Broadcast
  │
  ├── [Schedule] IsContinuesBroadcast: Scalar 输入 Broadcast 直接判定连续
  ├── [Schedule] NodeCacheMarker: repeat 全设为 One 做缓存判定
  ├── [Schedule] ScalarBroadcastOptimizationPass: 尝试删除多余 Broadcast
  │
  ├── [Codegen] Tensor 标记 is_constant=true
  ├── [Codegen] ParseScalarNeedGenBlkTensors: 判断是否需要生成 block tensor
  ├── [Codegen] API Call: 使用 const_value 生成 scalar 版本 API
  └── [Codegen] BroadcastScalar: 使用 Duplicate(out, const_name, size)
```

### 4.2 场景二 (Data repeat=1) 端到端流程

```
Data 节点 (repeat=1, 图输入标量)
  │
  ├── [Schedule] IsScalarBroadcastNode/IsScalarBrc: 检测 repeat 全为 One
  ├── [Schedule] ScalarBroadcastOptimizationPass: 尝试删除多余 Broadcast
  │
  ├── [Codegen] Tensor::Init(): 检测 axis_size 全为 One → is_ub_scalar=true
  ├── [Codegen] ParseUbScalarOptimizationInfo: 决定是否需要 GetValue
  │   ├── 下游有非 ub_scalar 输出 && 下游支持标量输入 → need_gen_get_value=true
  │   └── 下游需要 block tensor → need_duplicate=true
  ├── [Codegen] API Call PostProcess:
  │   ├── SetFlag/WaitFlag 同步
  │   ├── ub_scalar = tensor.GetValue(0) 提取值
  │   └── (可选) Duplicate 到 block tensor
  └── [Codegen] API Call: 使用 ub_scalar_name 生成 scalar 版本 API
```

---

## 5. 关键文件索引

| 文件 | 类/函数 | 用途 |
|------|---------|------|
| `common/common_utils.cpp:519` | `IsScalarInput()` | 核心判定：repeat 全为 1 即为标量 |
| `optimize/schedule_utils.h:83` | `IsIOBuffer()` | 将 Scalar 归类为 IO 缓冲节点 |
| `optimize/schedule_utils.h:88` | `IsConstantScalar()` | 判定常量标量 (Scalar/IndexExpr) |
| `optimize/schedule_utils.cpp:696` | `IsScalarBroadcastNode()` | 判定 Broadcast 输入为标量 (单入单出) |
| `optimize/schedule_utils.cpp:709` | `IsScalarBrc()` | 判定 Broadcast 输入为标量 (通用) |
| `optimize/autoschedule/schedule.cpp:58` | `IsContinuesBroadcast()` | Scalar→Broadcast 直接判定连续 |
| `optimize/autoschedule/node_cache_marker.cpp:104` | `DoesNodeNeedCache()` | Scalar+Broadcast 缓存判定特殊处理 |
| `optimize/graph_pass/scalar_broadcast_optimization.cpp:110` | `ScalarBroadcastOptimizationPass::RunPass()` | 删除多余的 Scalar Broadcast |
| `optimize/graph_pass/scalar_broadcast_optimization.cpp:43` | `IsNextNodeSupportScalarInput()` | 判断下游是否支持标量输入 + 输入交换 |
| `autofuse/post_process/.../adaption_fallback_scalar.h:22` | `FallbackScalar()` | Scalar→Store 插入 Broadcast |
| `autofuse/post_process/.../adaption_fallback_scalar.h:58` | `FallbackScalarWithoutCheckType()` | 所有 Scalar 后插入 Broadcast |
| `autofuse/post_process/.../adaption_complete_node_attrs.h:135` | 补轴逻辑 | Scalar 补 repeat=1, stride=0 |
| `codegen/codegen_kernel.h:93` | `Tensor` 类 | Scalar 标志和查询方法 |
| `codegen/codegen_kernel.cpp:237` | `Tensor::Init()` | 检测 axis_size 全为 One → ub_scalar |
| `codegen/codegen_kernel.cpp:262` | `Tensor::InitUbScalar()` | 生成 `GetValue(0)` 代码 |
| `codegen/codegen_kernel.cpp:273` | `Tensor::GenDuplicateValueOfUbScalar()` | 生成 Duplicate + PipeBarrier 代码 |
| `codegen/codegen_kernel.cpp:1007` | `IsNextNodeSupportScalar()` | Codegen 标量支持白名单 (21 种算子) |
| `codegen/codegen_kernel.cpp:1014` | `OutputTensorIsUbScalar()` | 检查节点输出是否全为 ub_scalar |
| `codegen/codegen_kernel.cpp:1047` | `ParseUbScalarOptimizationInfo()` | UB 标量优化决策 |
| `codegen/codegen_kernel.cpp:1123` | `ParseScalarNeedGenBlkTensors()` | Scalar 节点 block tensor 生成决策 |
| `codegen/codegen_kernel.cpp:1764` | `ApiCall::PostProcess()` | 标量值提取和同步代码生成 |
| `codegen/codegen_graph_check.cpp:175` | `IsRepeatStrideValid()` | 校验时跳过 Scalar/Data 节点 |
| `codegen/api_call/elewise/binary_api_call.cpp:28` | `BinaryApiCall::Generate()` | 二元运算标量代码生成 + 操作数交换 |
| `codegen/api_call/broadcast/broadcast_api_call.cpp:241` | `BroadcastScalar()` | Broadcast 标量 Duplicate 代码生成 |
| `codegen/api_call/elewise/compare_api_call.cpp:60` | Compare 系列 | 比较运算标量代码生成 |
| `codegen/api_call/elewise/where_api_call.cpp:78` | Where | 三输入标量组合模板 |
| `codegen/api_call/elewise/pow_api_call.cpp:42` | Pow | 底数/指数标量代码生成 |
| `codegen/api_call/elewise/clip_by_value_api_call.cpp:58` | ClipByValue | 三输入标量代码生成 |

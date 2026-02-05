# 内层 AscGraph 函数模板

## 一元操作模板

```cpp
static void Create{FunctionName}AscGraph(ge::AscGraph &graph, size_t dims_size, ge::DataType dtype) {
  // Data 节点
  ge::ascir_op::Data x("data0", graph);
  x.ir_attr.SetIndex(0);
  x.y.dtype = dtype;

  // Load 节点
  ge::ascir_op::Load xLocal("load0");
  xLocal.x = x.y;
  xLocal.y.dtype = dtype;

  // {OPERATION_COMMENT}
  {OPERATIONS}

  // Store 节点
  ge::ascir_op::Store x_out("store");
  x_out.x = {last_op_output};
  x_out.y.dtype = dtype;

  // Output 节点
  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = dtype;

  // 设置维度信息
  ConstructVVAscGraphAxisInfo(graph, dims_size);
}
```

## 二元操作模板

```cpp
static void Create{FunctionName}AscGraph(ge::AscGraph &graph, size_t dims_size, ge::DataType dtype) {
  // Data 节点
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);
  x1.y.dtype = dtype;

  ge::ascir_op::Data x2("data1", graph);
  x2.ir_attr.SetIndex(1);
  x2.y.dtype = dtype;

  // Load 节点
  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;
  x1Local.y.dtype = dtype;

  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;
  x2Local.y.dtype = dtype;

  // {OPERATION_COMMENT}
  {OPERATIONS}

  // Store 节点
  ge::ascir_op::Store x_out("store");
  x_out.x = {last_op_output};
  x_out.y.dtype = dtype;

  // Output 节点
  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = dtype;

  // 设置维度信息
  ConstructVVAscGraphAxisInfo(graph, dims_size);
}
```

## 标量广播模板

```cpp
static void Create{FunctionName}AscGraph(ge::AscGraph &graph, size_t dims_size, ge::DataType dtype) {
  // Data 节点（只有 tensor 输入）
  ge::ascir_op::Data x("data0", graph);
  x.ir_attr.SetIndex(0);
  x.y.dtype = dtype;

  // Load 节点
  ge::ascir_op::Load xLocal("load0");
  xLocal.x = x.y;
  xLocal.y.dtype = dtype;

  // Scalar 节点
  {SCALAR_NODES}

  // {OPERATION_COMMENT}
  {OPERATIONS}

  // Store 节点
  ge::ascir_op::Store x_out("store");
  x_out.x = {last_op_output};
  x_out.y.dtype = dtype;

  // Output 节点
  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = dtype;

  // 设置维度信息
  ConstructVVAscGraphAxisInfo(graph, dims_size);
}
```

## 操作生成规则

### 单个一元操作

```cpp
// Sqrt 操作
ge::ascir_op::Sqrt sqrt("sqrt");
sqrt.x = xLocal.y;
sqrt.y.dtype = dtype;
```

### 单个二元操作

```cpp
// Add 操作
ge::ascir_op::Add add("add");
add.x1 = x1Local.y;
add.x2 = x2Local.y;
add.y.dtype = dtype;
```

### 操作链（两个操作）

```cpp
// Add 操作
ge::ascir_op::Add add("add");
add.x1 = x1Local.y;
add.x2 = x2Local.y;
add.y.dtype = dtype;

// Abs 操作
ge::ascir_op::Abs abs("abs");
abs.x = add.y;
abs.y.dtype = dtype;
```

### 操作链（三个操作）

```cpp
// Add 操作
ge::ascir_op::Add add("add");
add.x1 = x1Local.y;
add.x2 = x2Local.y;
add.y.dtype = dtype;

// Abs 操作
ge::ascir_op::Abs abs("abs");
abs.x = add.y;
abs.y.dtype = dtype;

// Sqrt 操作
ge::ascir_op::Sqrt sqrt("sqrt");
sqrt.x = abs.y;
sqrt.y.dtype = dtype;
```

## 标量节点生成规则

### 单个标量

```cpp
ge::ascir_op::Scalar scalar0("scalar0", graph);
scalar0.ir_attr.SetValue("{value}");
```

### 多个标量

```cpp
ge::ascir_op::Scalar scalar0("scalar0", graph);
scalar0.ir_attr.SetValue("{value1}");

ge::ascir_op::Scalar scalar1("scalar1", graph);
scalar1.ir_attr.SetValue("{value2}");
```

## 模板变量说明

| 变量 | 说明 | 示例 |
|------|------|------|
| {FunctionName} | 函数名（大驼峰） | AddAbsFloat |
| {OPERATION_COMMENT} | 操作注释 | // Add + Abs 操作 |
| {OPERATIONS} | 操作代码 | 见上方 |
| {last_op_output} | 最后一个操作的输出 | abs.y |
| {SCALAR_NODES} | 标量节点代码 | 见上方 |

## 完整示例

### 输入

```yaml
operations: [Add, Abs]
inputs: 2
dtype: DT_FLOAT
case_name: add_abs_float
```

### 生成的代码

```cpp
static void CreateAddAbsFloatAscGraph(ge::AscGraph &graph, size_t dims_size, ge::DataType dtype) {
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);
  x1.y.dtype = dtype;

  ge::ascir_op::Data x2("data1", graph);
  x2.ir_attr.SetIndex(1);
  x2.y.dtype = dtype;

  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;
  x1Local.y.dtype = dtype;

  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;
  x2Local.y.dtype = dtype;

  // Add 操作
  ge::ascir_op::Add add("add");
  add.x1 = x1Local.y;
  add.x2 = x2Local.y;
  add.y.dtype = dtype;

  // Abs 操作
  ge::ascir_op::Abs abs("abs");
  abs.x = add.y;
  abs.y.dtype = dtype;

  ge::ascir_op::Store x_out("store");
  x_out.x = abs.y;
  x_out.y.dtype = dtype;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = dtype;

  ConstructVVAscGraphAxisInfo(graph, dims_size);
}
```

## 特殊情况处理

### ConstructVVAscGraphAxisInfo 参数变化

大多数情况下：
```cpp
ConstructVVAscGraphAxisInfo(graph, dims_size);
```

某些操作可能需要额外参数：
```cpp
ConstructVVAscGraphAxisInfo(graph, dims_size, 0U);  // 最后的参数表示 axis
```

### 数据类型转换（Cast）

如果操作链中有 Cast：
```cpp
ge::ascir_op::Cast cast0("cast0");
cast0.x = previous_op.y;
cast0.y.dtype = ge::DT_BF16;  // 转换后的类型

// 后续操作使用转换后的类型
ge::ascir_op::Add add("add");
add.x1 = cast0.y;
add.x2 = x2Local.y;
add.y.dtype = ge::DT_BF16;  // 注意 dtype 变化
```

### 广播操作（Broadcast）

如果操作链中有 Broadcast（例如 `Broadcast:2` 表示在维度2上广播）：

**用户输入示例：**
```yaml
operations: [Broadcast:2, Add]
inputs: 2
dtype: DT_FLOAT
```

**生成的代码结构：**
```cpp
static void CreateBroadcastAddAscGraph(ge::AscGraph &graph, size_t dims_size, ge::DataType dtype) {
  // 创建维度变量
  const Expression s0 = graph.CreateSizeVar(4);
  const Expression s1 = graph.CreateSizeVar(8);
  const Expression s2 = graph.CreateSizeVar(16);
  auto One = Symbol(1);
  auto Zero = Symbol(0);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  // Data 节点
  ge::ascir_op::Data x1("data0", graph);
  x1.ir_attr.SetIndex(0);
  x1.y.dtype = dtype;

  ge::ascir_op::Data x2("data1", graph);
  x2.ir_attr.SetIndex(1);
  x2.y.dtype = dtype;

  // Load 节点 - x1 正常加载 [s0, s1, s2]
  ge::ascir_op::Load x1Local("load0");
  x1Local.x = x1.y;
  x1Local.y.dtype = dtype;
  x1Local.attr.sched.axis = {z0.id, z1.id, z2.id};
  *x1Local.y.axis = {z0.id, z1.id, z2.id};
  *x1Local.y.repeats = {s0, s1, s2};
  *x1Local.y.strides = {s1 * s2, s2, One};

  // Load 节点 - x2 广播加载 [s0, s1, 1]（维度2需要广播）
  ge::ascir_op::Load x2Local("load1");
  x2Local.x = x2.y;
  x2Local.y.dtype = dtype;
  x2Local.attr.sched.axis = {z0.id, z1.id, z2.id};
  *x2Local.y.axis = {z0.id, z1.id, z2.id};
  *x2Local.y.repeats = {s0, s1, One};      // 广播维度为One
  *x2Local.y.strides = {s1, One, Zero};   // 广播维度为Zero

  // Broadcast 操作 - [s0, s1, 1] -> [s0, s1, s2]
  ge::ascir_op::Broadcast brc("brc0");
  brc.x = x2Local.y;
  brc.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc.attr.api.type = ge::ApiType::kAPITypeCompute;
  brc.attr.api.unit = ComputeUnit::kUnitVector;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};           // 广播维度扩展到s2
  *brc.y.strides = {s1 * s2, s2, Zero};    // 广播维度保持Zero
  brc.y.dtype = dtype;

  // Add 操作
  ge::ascir_op::Add add("add");
  add.x1 = x1Local.y;
  add.x2 = brc.y;      // 使用广播后的结果
  add.y.dtype = dtype;

  // Store 和 Output
  ge::ascir_op::Store x_out("store");
  x_out.x = add.y;
  x_out.y.dtype = dtype;

  ge::ascir_op::Output y("output");
  y.x = x_out.y;
  y.ir_attr.SetIndex(0);
  y.y.dtype = dtype;
}
```

**广播操作生成规则：**
1. **解析广播维度**：从 `Broadcast:<axis>` 中提取 axis
2. **Load 节点**：广播维度的 `repeats=One`，`strides=Zero`
3. **Broadcast 节点**：广播维度的 `repeats` 扩展到目标大小，`strides` 保持 `Zero`
4. **后续操作**：使用广播后的输出
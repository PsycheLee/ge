

# ATC图编译时，判断静态shape还是动态shape的核心方法

1. 检查 ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED 属性，如果为True，表示进行了动态shape分区
2. 检查 ATTR_NAME_GRAPH_UNKNOWN_FLAG 属性，如果为true，表示为unknown shape图
3. 使用工具函数 NodeUtils::IsDynamicShape() 或 graph->GetGraphUnknownFlag()


- atc options
- atc --om=xxx.om --display_model_info=1
- atc --model=xxx.om --framework=5 --output=mode.json




# 如果预期是静态shape，而实际是动态shape，如何分析原因呢

## 动态shape产生的根本原因

### 1. Tensor维度包含-1或负数

```cpp
// GeShape::IsUnknownShape() 判断逻辑
bool GeShapeImpl::IsUnknownShape() const {
  return std::any_of(dims_.begin(), dims_.end(), [](const int64_t &dim) {
      return (dim == UNKNOWN_DIM) || (dim == UNKNOWN_DIM_NUM) || (dim < 0);
      });
}
```

**原因**：任何节点的输入或输出tensor的shape中包含`-1`、`UNKNOWN_DIM`、`UNKNOWN_DIM_NUM`或负数，都会被判定为动态shape。

### 2. 节点被强制设置为unknown shape

```cpp
// 通过属性强制设置unknown shape
bool DynamicShapePartitioner::JudgeUnknowShapeWithAttr(const OpDescPtr &opdesc) const {
  bool is_forced_unknown = false;
  if (AttrUtils::GetBool(opdesc, ATTR_NAME_IS_UNKNOWN_SHAPE, is_forced_unknown) && is_forced_unknown) {
    return true;
  }

  bool forced_unknown = false;
  if (AttrUtils::GetBool(opdesc, ATTR_NAME_FORCE_UNKNOWN_SHAPE, forced_unknown) && forced_unknown) {
    return true;
  }
  return false;
}
```

**原因**：节点被设置了`ATTR_NAME_IS_UNKNOWN_SHAPE`或`ATTR_NAME_FORCE_UNKNOWN_SHAPE`属性。

### 3. 节点使用HostCpuEngine

```cpp
// HostCpuEngine节点会被标记为unknown shape
if (opdesc->GetOpEngineName() == kHostCpuEngineName) {
  is_unknown = true;
  return SUCCESS;
}
```

**原因**：节点的engine名称为`HostCpuEngine`。

HostCpuEngine 的执行特性：
- 在 Host CPU 上执行，不在 NPU 上
- 执行时机由运行时调度器决定
- 可能涉及常量折叠凳运行时计算




### 4. 子图为unknown shape
```cpp
// 检查子图是否为unknown shape
Status IsUnknownShapeGraph(const ComputeGraphPtr &graph, bool &is_unknown) {
  // ... 检查子图中的节点
}
```

**原因**：子图被判定为unknown shape，会导致父图也被标记为动态shape。


## 判断动态shape的核心逻辑

### 判断条件总结

```cpp
// 动态shape的判断逻辑
bool IsDynamicShape(const ComputeGraphPtr &graph) {
  // 1. 检查图级别的unknown标志
  bool is_unknown_shape = graph->GetGraphUnknownFlag();

  // 2. 检查动态shape分区标志
  bool is_dynamic_partitioned = false;
  (void)AttrUtils::GetBool(graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED,
                           is_dynamic_partitioned);

  // 3. 任何一个为true都表示动态shape
  return is_unknown_shape || is_dynamic_partitioned;
}
```

### Unknown Shape节点的识别

```cpp
// 节点被识别为unknown shape的条件
bool IsUnknownShapeNode(const NodePtr &node) {
  auto op_desc = node->GetOpDesc();

  // 1. 被强制设置为unknown shape
  if (AttrUtils::GetBool(op_desc, ATTR_NAME_IS_UNKNOWN_SHAPE, true)) {
    return true;
  }
  if (AttrUtils::GetBool(op_desc, ATTR_NAME_FORCE_UNKNOWN_SHAPE, true)) {
    return true;
  }

  // 2. 使用HostCpuEngine
  if (op_desc->GetOpEngineName() == "HostCpuEngine") {
    return true;
  }

  // 3. 输入或输出tensor包含unknown维度
  for (auto &tensor : op_desc->GetAllOutputsDescPtr()) {
    if (tensor->GetShape().IsUnknownShape()) {
      return true;
    }
  }
  for (auto &tensor : op_desc->GetAllInputsDescPtr()) {
    if (tensor->GetShape().IsUnknownShape()) {
      return true;
    }
  }

  // 4. 子图为unknown shape
  for (auto &subgraph : node->GetOwnerComputeGraph()->GetAllSubgraphs()) {
    if (IsUnknownShapeGraph(subgraph)) {
      return;
    }
  }

  return false;
}
```


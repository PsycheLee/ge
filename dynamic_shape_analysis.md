# 预期静态shape但实际却是动态shape的原因分析

## 动态shape产生的根本原因

### 1. **Tensor维度包含-1或负数**

```cpp
// GeShape::IsUnknownShape() 判断逻辑
bool GeShapeImpl::IsUnknownShape() const {
  return std::any_of(dims_.begin(), dims_.end(), [](const int64_t &dim) {
      return (dim == UNKNOWN_DIM) || (dim == UNKNOWN_DIM_NUM) || (dim < 0);
      });
}
```

**原因**：任何节点的输入或输出tensor的shape中包含`-1`、`UNKNOWN_DIM`、`UNKNOWN_DIM_NUM`或负数，都会被判定为动态shape。

### 2. **节点被强制设置为unknown shape**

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

### 3. **节点使用HostCpuEngine**

```cpp
// HostCpuEngine节点会被标记为unknown shape
if (opdesc->GetOpEngineName() == kHostCpuEngineName) {
  is_unknown = true;
  return SUCCESS;
}
```

**原因**：节点的engine名称为`HostCpuEngine`。

### 4. **子图为unknown shape**

```cpp
// 检查子图是否为unknown shape
Status IsUnknownShapeGraph(const ComputeGraphPtr &graph, bool &is_unknown) {
  // ... 检查子图中的节点
}
```

**原因**：子图被判定为unknown shape，会导致父图也被标记为动态shape。

## 分析方法和工具

### 1. **使用日志分析**

```bash
# 启用详细日志
export ASCEND_GLOBAL_LOG_LEVEL=1  # debug级别

# 重新编译模型
atc --model=model.onnx --framework=5 --[其他参数]

# 查看关键日志
grep -i "unknown shape node\|collect unknown shape\|dynamic shape partition" atc_compile.log
```

**关键日志信息**：
- `"Collect unknown shape node:xxx"` - 发现unknown shape节点
- `"dynamic shape partitioned flag on root graph"` - 设置了动态shape分区标志
- `"Skip dynamic shape partition of graph xxx as all nodes are known shape"` - 跳过动态shape分区

### 2. **使用ATC工具查看模型信息**

```bash
# 查看原始ATC命令
atc --model=model.om --display_model_info=1

# 检查命令中是否包含：
# --input_shape="input:-1,3,224,224"  # 包含-1
# --dynamic_batch_size="1,8,16"        # 动态batch
# --dynamic_dims="..."                  # 动态维度
```

### 3. **代码级分析工具**

```cpp
#include "graph/compute_graph.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_attr_define.h"

// 分析图中所有节点的shape状态
void AnalyzeGraphShapeStatus(const ComputeGraphPtr &graph) {
  printf("=== Graph Shape Analysis ===\n");
  printf("Graph: %s\n", graph->GetName().c_str());

  bool is_unknown_shape = graph->GetGraphUnknownFlag();
  bool is_dynamic_partitioned = false;
  (void)AttrUtils::GetBool(graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED,
                           is_dynamic_partitioned);

  printf("Graph Unknown Flag: %s\n", is_unknown_shape ? "true" : "false");
  printf("Dynamic Shape Partitioned: %s\n", is_dynamic_partitioned ? "true" : "false");

  printf("\n=== Node Analysis ===\n");
  for (const auto &node : graph->GetAllNodes()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;

    printf("\nNode: %s (Type: %s)\n",
           node->GetName().c_str(), node->GetType().c_str());

    // 检查输入shape
    printf("  Input Shapes:\n");
    for (size_t i = 0; i < op_desc->GetInputsSize(); ++i) {
      auto tensor_desc = op_desc->MutableInputDesc(i);
      if (tensor_desc != nullptr) {
        auto &shape = tensor_desc->GetShape();
        printf("    [%zu]: %s, Unknown: %s\n",
               i, shape.ToString().c_str(),
               shape.IsUnknownShape() ? "true" : "false");

        // 详细维度信息
        if (shape.IsUnknownShape()) {
          for (size_t j = 0; j < shape.GetDimNum(); ++j) {
            int64_t dim = shape.GetDim(j);
            printf("      Dim[%zu]: %ld", j, dim);
            if (dim == -1 || dim < 0) {
              printf(" (UNKNOWN)");
            }
            printf("\n");
          }
        }
      }
    }

    // 检查输出shape
    printf("  Output Shapes:\n");
    for (size_t i = 0; i < op_desc->GetOutputsSize(); ++i) {
      auto tensor_desc = op_desc->MutableOutputDesc(i);
      if (tensor_desc != nullptr) {
        auto &shape = tensor_desc->GetShape();
        printf("    [%zu]: %s, Unknown: %s\n",
               i, shape.ToString().c_str(),
               shape.IsUnknownShape() ? "true" : "false");
      }
    }

    // 检查强制属性
    bool is_forced_unknown = false;
    bool is_force_unknown = false;
    (void)AttrUtils::GetBool(op_desc, ATTR_NAME_IS_UNKNOWN_SHAPE, is_forced_unknown);
    (void)AttrUtils::GetBool(op_desc, ATTR_NAME_FORCE_UNKNOWN_SHAPE, is_force_unknown);

    if (is_forced_unknown || is_force_unknown) {
      printf("  Forced Unknown: %s\n", is_forced_unknown ? "true" : "false");
      printf("  Force Unknown: %s\n", is_force_unknown ? "true" : "false");
    }

    // 检查engine
    printf("  Engine: %s\n", op_desc->GetOpEngineName().c_str());
    if (op_desc->GetOpEngineName() == "HostCpuEngine") {
      printf("  WARNING: HostCpuEngine causes unknown shape!\n");
    }
  }
}
```

### 4. **常见问题排查清单**

| 检查项 | 检查方法 | 可能原因 |
|--------|----------|----------|
| **输入shape** | 检查`--input_shape`参数 | 包含`-1`或负数 |
| **动态batch** | 检查`--dynamic_batch_size`参数 | 配置了动态batch |
| **动态维度** | 检查`--dynamic_dims`参数 | 配置了动态维度 |
| **原始模型** | 检查ONNX/TensorFlow模型 | 原始模型本身包含动态shape |
| **算子支持** | 检查算子实现 | 算子不支持静态shape |
| **Engine设置** | 检查节点engine属性 | 节点被设置为HostCpuEngine |
| **强制属性** | 检查节点属性 | 被强制设置为unknown shape |

### 5. **调试ATC参数**

```bash
# 禁用动态shape分区（用于测试）
atc --model=model.onnx --framework=5 \
     --input_shape="input:16,3,224,224" \
     --soc_version=Ascend910B \
     --output=model_static.om

# 查看详细编译过程
atc --model=model.onnx --framework=5 \
     --input_shape="input:16,3,224,224" \
     --soc_version=Ascend910B \
     --output=model.om \
     --log=debug

# 导出模型为JSON查看详细信息
atc --model=model.om --framework=5 --output=model.json
```

## 解决方案

### 1. **修复输入shape配置**

```bash
# 错误：包含-1
--input_shape="input:-1,3,224,224"

# 正确：完全指定
--input_shape="input:16,3,224,224"
```

### 2. **移除动态参数**

```bash
# 移除这些参数
--dynamic_batch_size="1,8,16"
--dynamic_dims="..."
--dynamic_image_size="..."
```

### 3. **检查原始模型**

```python
# 使用Python检查ONNX模型
import onnx

model = onnx.load("model.onnx")
for input in model.graph.input:
    print(f"Input: {input.name}")
    print(f"  Shape: {[d.dim_value for d in input.type.tensor_type.shape.dim]}")
```

### 4. **设置强制静态属性**

```cpp
// 在图优化过程中强制设置为静态shape
AttrUtils::SetBool(node->GetOpDesc(), ATTR_NAME_NO_NEED_DYNAMIC_SHAPE_PARTITION, true);
```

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

## 总结

通过以上分析方法，您可以准确定位为什么预期是静态shape但实际却是动态shape，并采取相应的解决措施：

1. **检查ATC编译参数**：确保`--input_shape`不包含`-1`，移除动态shape相关参数
2. **检查原始模型**：确认原始模型本身不包含动态shape
3. **分析编译日志**：查看unknown shape节点的详细信息
4. **使用代码工具**：通过代码接口详细分析每个节点的shape状态
5. **检查算子和Engine**：确认没有算子或Engine强制要求动态shape

关键是要理解动态shape的判断是基于tensor的维度值和节点的属性设置，通过系统性的排查可以快速定位问题根源。




# 子图的主要作用
1. 控制流实现
2. 子图节点类型
3. 子图内外映射关系
4. 动态shape支持
5. 图分区和优化

# 子图的技术优势
1. 编译优化（独立优化、专门优化、并行编译）
2. 执行效率（条件执行、内存复用、缓存友好）
3. 开发便利（模块化设计、代码复用、版本管理）
4. 扩展性（动态加载、热更新、插件化）




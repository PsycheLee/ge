# 从四个阶段分析静态shape和动态shape的验证机制

基于前面分析的四个阶段，我来详细分析静态shape和动态shape的验证机制：

## 一、图准备阶段的shape验证

### 1. **CheckGraphAndUpdateOriginShape() - 基础shape检查**

```cpp
// 文件：compiler/graph/preprocess/graph_prepare.cc
Status GraphPrepare::CheckGraphAndUpdateOriginShape() const {
  // 步骤1：检查图结构完整性
  if (compute_graph_ == nullptr) {
    REPORT_INNER_ERR_MSG("E19999", "compute_graph_ is nullptr, check invalid");
    GELOGE(GE_GRAPH_INIT_FAILED, "[Check][Param] compute_graph_ is nullptr");
    return GE_GRAPH_INIT_FAILED;
  }
  
  auto nodes = compute_graph_->GetAllNodes();
  if (nodes.empty()) {
    REPORT_INNER_ERR_MSG("E19999", "nodes in graph is empty, check invalid");
    GELOGE(GE_GRAPH_INIT_FAILED, "[Check][Param] Invalid graph, no nodes in this graph.");
    return GE_GRAPH_INIT_FAILED;
  }
  
  // 步骤2：遍历所有节点，检查输入节点的shape
  for (const NodePtr &node : compute_graph_->GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetOpDesc() == nullptr) {
      REPORT_INNER_ERR_MSG("E19999", "node without opdesc exist in graph, check invalid");
      GELOGE(GE_GRAPH_INIT_FAILED, "[Check][OpDesc] failed, Check Graph node opdesc is NULL");
      return GE_GRAPH_INIT_FAILED;
    }
    
    // 关键：只对图的输入节点（入度为0）进行shape
    if (IsInEdgeZeroNode(node)) {
      auto ret = UpdateUninitializedOriginShape(node);
      if (ret != SUCCESS) {
        GELOGE(GE_GRAPH_INIT_FAILED, "[Update][OriginalShape]update original shape for node:%s failed.",
               node->GetName().c_str());
        return ret;
      }
    }
  }
  return SUCCESS;
}
```

**验证要点**：
- 检查图结构完整性
- 识别图的输入节点（入度为0）
- 确保输入节点的shape信息完整

### 2. **UpdateUninitializedOriginShape() - shape初始化**

```cpp
Status GraphPrepare::UpdateUninitializedOriginShape(const NodePtr &input_node) const {
  GE_CHECK_NOTNULL(input_node);
  auto op_desc = input_node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  
  GELOGD("Start to update original shape for node:%s, type:%s",
           op_desc->GetName().c_str(), op_desc->GetType().c_str());
  
  // 步骤1：更新输入tensor的origin_shape
  for (size_t i = 0; i < op_desc->GetInputsSize(); ++i) {
    auto input_desc = op_desc->MutableInputDesc(i);
    GE_CHECK_NOTNULL(input_desc);
    
    if (input_desc->IsOriginShapeInitialized()) {
      GELOGD("The input[%zu] original shape of node:%s has already initialized, no need to change",
             i, op_desc->GetName().c_str());
      continue;
    }
    
    input_desc->SetOriginShape(GeShape(input_desc->GetShape().GetDims()));
    GELOGD("The input[%zu] original shape of node:%s has been changed to %s",
           i, op_desc->GetName().c_str(), input_desc->->GetOriginShape().ToString().c_str());
  }

  // 步骤2：处理FILECONSTANT类型节点的输出shape
  if (op_desc->GetType() == FILECONSTANT) {
    auto output_desc = op_desc->MutableOutputDesc(0U);
    GE_CHECK_NOTNULL(output_desc);
    
    std::vector<int64_t> attr_shape;
    (void)AttrUtils::GetListInt(op_desc, "shape", attr_shape);
    
    if (!(output_desc->IsOriginShapeInitialized())) {
      output_desc->SetShape(GeShape(attr_shape));
      output_desc->SetOriginShape(GeShape(attr_shape));
      GELOGI("The output original shape of node:%s has been changed to %s", 
               op_desc->GetName().c_str(),
               output_desc->GetOriginShape().ToString().c_str());
    }
  }
  
  // 步骤3：更新输出tensor的origin_shape
  for (size_t i = 0; i < op_desc->GetOutputsSize(); ++i) {
    auto output_desc = op_desc->MutableOutputDesc(i);
    GE_CHECK_NOTNULL(output_desc);
    
    if (output_desc->IsOriginShapeInitialized()) {
      GELOGD("The output[%zu] original shape of node:%s has already initialized, no need to change",
             i, op_desc->GetName().c_str());
      continue;
    }
    
    output_desc->SetOriginShape(GeShape(output_desc->GetShape().GetDims()));
    GELOGD("The output[%zu] original shape of node:%s has been changed to %s",
           i, op_desc->GetName().c_str(), output_desc->GetOriginShape().ToString().c_str());
  }

  // 步骤4：处理常量节点的权重shape
  if (op_desc->GetType() == CONSTANTOP || op_desc->GetType() == CONSTANT) {
    GeTensorPtr weight = nullptr;
    (void)AttrUtils::MutableTensor(op_desc, ATTR_NAME_WEIGHTS, weight);
    
    if (weight != nullptr && !(weight->GetTensorDesc().IsOriginShapeInitialized())) {
      weight->MutableTensorDesc().SetOriginShape(GeShape(weight->MutableTensorDesc().GetShape().GetDims()));
      GELOGI("The weight original shape of node:%s has been changed to %s",
               op_desc->GetName().c_str(),
               weight->GetTensorDesc().GetOriginShape().ToString().c_str());
      
      auto output_desc = op_desc->MutableOutputDesc(0);
      GE_CHECK_NOTNULL(output_desc);
      output_desc->SetShape(weight->MutableTensorDesc().GetShape());
      output_desc->SetOriginShape((weight->MutableTensorDesc().GetOriginShape()));
    }
  }
  return SUCCESS;
}
```

**验证要点**：
- 确保输入节点的shape信息完整
- 为后续shape推导提供正确的基础
- 处理常量节点的特殊情况

## 二、图拆分阶段的shape验证

### 1. **MarkUnknownShapeNodes() - 收集unknown shape节点**

```cpp
// 文件：compiler/graph/partition/dynamic_shape_partition.cc
Status DynamicShapePartitioner::MarkUnknownShapeNodes() {
  // 步骤1：遍历所有节点，收集unknown shape节点
  for (auto &node : GetRootGraph()->GetDirectNode()) {
    GE_CHK_STATUS_RET(CollectSpreadUnknownShapeNodes(node),
                      "[Call][CollectSpreadUnknownShapeNodes] for node:%s failed.", 
                      node->GetName().c_str());
  }
  
  // 步骤2：输出unknown shape节点信息
  for (const auto &unknown_shape_node : unknown_shape_nodes_) {
    GELOGI("Collect unknown shape node:%s.", unknown_shape_node->GetNamePtr());
  }
  
  for (const auto &unknown_shape_no_tiling_node : unknown_shape_no_tiling_nodes_) {
    GELOGI("Collect unknown shape no tiling node:%s.", unknown_shape_no_tiling_node->GetNamePtr());
  }
  
  // 步骤3：检查unknown shape和no-tiling节点的共存情况
  if (!unknown_shape_nodes_.empty() && !unknown_shape_no_tiling_nodes_.empty()) {
    GELOGW("Graph cannot support no tiling, cause [%zu] no tiling nodes and [%zu] unknown shape nodes coexist.",
           unknown_shape_no_tiling_nodes_.size(), unknown_shape_nodes_.size());
    
    // 将no-tiling节点移到unknown shape集合
    for (const auto &no_tiling_node : unknown_shape_no_tiling_nodes_) {
      RevertOpNoTilingAttr(no_tiling_node);
      unknown_shape_nodes_.insert(no_tiling_node);
    }
    unknown_shape_no_tiling_nodes_.clear();
  }
  return SUCCESS;
}
```

### 2. **IsUnknownShapeNode() - 判断节点是否为unknown shape**

```cpp
Status DynamicShapePartitioner::IsUnknownShapeNode(NodePtr node, bool &is_unknown) {
  auto opdesc = node->GetOpDesc();
  
  // 检查1：强制unknown shape属性
  if (JudgeUnknowShapeWithAttr(opdesc)) {
    is_unknown = true;
    GELOGD("Mark force unknown node %s unknown as shape unknown.", node->GetName().c_str());
    return SUCCESS;
  }
  
  auto graph = GetRootGraph();
  GELOGD("node: %s, engine_name: %s.", 
           node->GetNamePtr(), opdesc->GetOpEngineName().c_str());
           
  // 检查2：HostCpuEngine
  if (opdesc->GetOpEngineName() == kHostCpuEngineName) {
    is_unknown = true;
    GELOGD("Mark host cpu node %s unknown as host engine as it relies on runtime scheduler for execution.",
           node->GetName().c_str());
    return SUCCESS;
  }

  // 检查3：tensor shape是否为unknown
  bool is_shape_unknown = IsUnknownShape(opdesc);
  if (is_shape_unknown) {
    bool is_no_tiling = IsNodeSupportNoTiling(node);
    GE_CHK_STATUS_RET(MarkOpNoTiling(node, is_no_tiling), 
                      "[Call][MarkOpNoTiling] failed for node[%s].",
                      node->GetName().c_str());
    
    if (!is_no_tiling) {
      is_unknown = true;
      GELOGD("Mark node %s unknown as shape unknown, and cannot support no tiling.", 
               node->GetName().c_str());
      return SUCCESS;
    }
  } else {
    // ... 其他检查
  }
  
  // 检查4：子图是否为unknown shape
  for (auto &subgraph : node->GetOwnerComputeGraph()->GetAllSubgraphs()) {
    bool is_subgraph_unknown = false;
    GE_CHK_STATUS_RET(IsUnknownShapeGraph(subgraph, is_subgraph_unknown),
                      "[Call][IsUnknownShapeGraph] Failed check subgraph %s shape of node %s.", 
                      subgraph_name.c_str(), node->GetName().c_str());
    
    if (is_subgraph_unknown) {
      is_unknown = true;
      GELOGD("Mark node %s unknown as subgraph %s unknown shape.", 
               node->GetName().c_str(), subgraph_name.c_str());
      return SUCCESS;
    }
  }
  
  is_unknown = false;
  return SUCCESS;
}
```

**验证要点**：
- 检查强制unknown shape属性
- 检查HostCpuEngine
- 检查tensor的shape是否包含unknown维度
- 检查子图是否为unknown shape

### 3. **IsGraphNeedUnknownShapePartition() - 最终shape类型判定**

```cpp
Status DynamicShapePartitioner::IsGraphNeedUnknownShapePartition(bool &need_unknown_shape_partition) {
  // 检查1：是否禁用动态shape分区
  bool no_need_dsp = false;
  if (AttrUtils::GetBool(GetRootGraph(), ATTR_NAME_NO_NEED_DYNAMIC_SHAPE_PARTITION, no_need_dsp) && no_need_dsp) {
    need_unknown_shape_partition = false;
    GELOGD("Skip dynamic shape partition, root graph name:%s.", GetRootGraph()->GetName().c_str());
    return SUCCESS;
  }

  // 检查2：标记unknown shape节点
  GE_CHK_STATUS_RET(MarkUnknownShapeNodes(), 
                    "[Call][MarkUnknownShapeNodes] failed, root grah name:%s.",
                    GetRootGraph()->GetName().c_str());
  
  // 检查3：判断是否需要动态shape分区
  // 动态节点支持no tiling时:
  // 1. 若是子图分档场景，则必须要走静态图；
  // 2. 若存在动态节点，且动态节点支持no tiling，则走静态图(不包括Data及NetOutput)
  // 3. 若非上述场景，存在动态节点就应该走动态图拆分，比如Data(-1)->NetOutput(-1)，必须走动态图拆分，否则加载会出错
  if ((IsSubgraphMultiDims() || has_no_tiling_ || unknown_shape_no_tiling_nodes_.empty()) &&
      unknown_shape_nodes_.empty()) {
    GELOGD("Skip dynamic shape partition of graph %s as all nodes are known shape.", 
             GetRootGraph()->GetName().c_str());
    
    GE_ASSERT_TRUE(AttrUtils::SetBool(*GetRootGraph(), ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, false),
                   "[Set][Attr] dynamic shape partitioned flag on root graph %s failed.",
                   GetRootGraph()->GetName().c_str());
    
    // 当前先将默认的动态调度的最大值设置为0
    std::string host_scheduling_max_threshold = "0";
    (void)ge::GetContext().GetOption(OPTION_HOST_SCHEDULING_MAX_THRESHOLD, host_scheduling_max_threshold);
    int64_t max_threshold = std::strtol(host_scheduling_max_threshold.c_str(), nullptr, kBase);
    
    const bool is_need_iteration = PassUtils::IsNeedTrainIteFlowCtrl(GetRootGraph());
    if ((known_shape_nodes_.size() < static_cast<size_t>(max_threshold)) && (!has_special_node_) &&
        (!is_need_iteration)) {
      GetRootGraph()->SetGraphUnknownFlag(true);
    }
    
    need_unknown_shape_partition = false;
    return SUCCESS;
  }
  
  // 设置为动态shape
  GetRootGraph()->SetGraphUnknownFlag(true);
  
  bool is_single_op = false;
  GE_CHK_STATUS_RET(IsSingleOpGraph(is_single_op), 
                    "[Check][SingleOpGraph] failed, graph[%s].",
                    GetRootGraph()->GetName().c_str());
  
  if (is_single_op) {
    need_unknown_shape_partition = false;
    for (const auto &sub_node : GetRootGraph()->GetDirectNode()) {
      GELOGD("Set OwnerGraphIsUnknow attr to node[%s], graph [%s]",
             sub_node->GetName().c_str(), GetRootGraph()->GetName().c_str());
      (void)AttrUtils::SetBool(sub_node->GetOpDesc(), kOwnerGraphIsUnknown, true);
    }
    
    for (const auto &graph : GetRootGraph()->GetAllSubgraphs()) {
      MarkSubgraphUnknownStatus(graph);
    }
    return SUCCESS;
  }
  
  for (const auto &sub_node : GetRootGraph()->GetDirectNode()) {
    GELOGD("Set OwnerGraphIsUnknow attr to node[%s], graph [%s]",
           sub_node->GetName().c_str(), GetRootGraph()->GetName().c_str());
    (void)AttrUtils::SetBool(sub_node->GetOpDesc(), kOwnerGraphIsUnknown, true);
  }
  
  GE_ASSERT_TRUE(AttrUtils::SetBool(*GetRootGraph(), ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, true),
                 "[Set][Attr] dynamic shape partitioned flag on root graph %s failed.",
                 GetRootGraph()->GetName().c_str());
  
  need_unknown_shape_partition = true;
  return SUCCESS;
}
```

**验证要点**：
- 这是**最终判定静态/动态shape的关键函数**
- 检查禁用动态shape分区标志
- 收集和分类unknown shape节点
- 根据unknown shape节点存在性决定shape类型

## 三、图优化阶段的shape验证

### 1. **OptimizeAfterGraphNormalization() - 归一化后优化**

```cpp
// 文件：inc/graph_metadef/common/optimizer/graph_optimizer.h
virtual Status OptimizeAfterGraphNormalization(const ComputeGraphPtr& graph) {
  (void)graph;
  return SUCCESS;
}
```

**验证要点**：
- 在图归一化后进行优化
- 可能涉及shape相关的优化
- 为后续shape推导做准备

### 2. **OptimizeGraphBeforeBuild() - 构建前优化**

```cpp
virtual Status OptimizeGraphBeforeBuild(ComputeGraph& graph) {
  (void)graph;
  return SUCCESS;
}
```

**验证要点**：
- 图构建前的最后优化
- 可能进行最后的shape检查和优化
- 确保shape信息的一致性

## 四、图编译阶段的shape验证

### 1. **GraphBuilder::Build() - 根据shape类型选择构建路径**

```cpp
// 文件：compiler/graph/build/graph_builder.cc
Status GraphBuilder::Build(ComputeGraphPtr &comp_graph, GeRootModelPtr &ge_root_model_ptr, uint64_t session_id) {
  FuncPerfScope func_perf_scope("GraphBuilder", __FUNCTION__);
  if (comp_graph == nullptr) {
    REPORT_INNER_ERR_MSG("E19999", "check compute_graph nullptr, session_id:%lu", session_id);
    GELOGE(GE_GRAPH_PARAM_NULLPTR, "[Check][Param] comp_graph is null, session_id:%lu", session_id);
    return GE_GRAPH_PARAM_NULLPTR;
  }
  
  ge_root_model_ptr = MakeShared<ge::GeRootModel>();
  if (ge_root_model_ptr == nullptr) {
    return MEMALLOC_FAILED;
  }

  // 步骤1：常量转换优化
  ConvertConstOrConstantByLifecycle(comp_graph);
  GE_ASSERT_SUCCESS(GraphMemoryAssigner::AssignVarMemory(comp_graph));

  GeModelPtr ge_model_ptr = nullptr;
  bool is_dynamic_shape = false;
  
  // 步骤2：检查动态shape标志（关键判断点）
  // To be compatible with old process, do not verify return value temporarily.
  (void)AttrUtils::GetBool(comp_graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dynamic_shape);
  
  if (is_dynamic_shape || comp_graph->GetGraphUnknownFlag()) {
    // 步骤3a：构建动态shape图
    GE_CHK_STATUS_RET(
        BuildForDynamicShapeGraph(comp_graph, ge_root_model_ptr, ge_model_ptr, session_id, true),
        "[Build][DynamicShapeGraph] failed, graph:%s, session id:%lu.", 
        comp_graph->GetName().c_str(), session_id);
    
    GE_ASSERT_SUCCESS(ge_root_model_ptr->Initialize(comp_graph));
  } else {
    // 步骤3b：构建静态shape图
    GE_CHK_STATUS_RET(BuildForKnownShapeGraph(comp_graph, ge_model_ptr, session_id, true),
                      "[Build][KnownShapeGraph] failed, graph:%s, session id:%lu.",
                      comp_graph->GetName().c_str(), session_id);
    
    GE_ASSERT_SUCCESS(ge_root_model_ptr->Initialize(comp_graph));
    ge_root_model_ptr->SetModelName(ge_model_ptr->GetName());
    ge_root_model_ptr->SetSubgraphInstanceNameToModel(comp_graph->GetName(), ge_model_ptr);
  }
  
  GE_DUMP(comp_graph, "AfterAssignResource");
  return SUCCESS;
}
```

**验证要点**：
- 这是**图编译阶段的关键分支点**
- 根据前面阶段设置的shape标志选择构建路径
- 动态shape和静态shape走不同的编译流程

## 五、shape验证的完整流程

```cpp
// GE图编译完整流程
Status VerifyShapeType(const ComputeGraphPtr &graph) {
  // 阶段1：图准备
  GraphPrepare graph_prepare;
  GE_CHK_STATUS_RET(graph_prepare.PrepareInit(graph_node, session_id));
  GE_CHK_STATUS_RET(graph_prepare.NormalizeGraph(compute_graph, options, user_input));
  
  // 检查输入节点的shape是否完整
  // UpdateUninitializedOriginShape确保输入shape正确初始化
  
  // 阶段2：图拆分
  BasePartitioner partitioner(compute_graph);
  GE_CHK_STATUS_RET(partitioner.Partition());
  
  // 关键：IsGraphNeedUnknownShape()判断最终shape类型
  // 设置ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED标志
  // 设置GraphUnknownFlag标志
  
  // 阶段3：图优化
  GraphOptimizer optimizer;
  GE_CHK_STATUS_RET(optimizer.Initialize(options));
  GE_CHK_STATUS_RET(optimizer.OptimizeWholeGraph(*compute_graph));
  GE_CHK_STATUS_RET(optimizer.Finalize());
  
  // 可能进行shape相关的优化
  
  // 阶段4：图编译
  GraphBuilder graph_builder;
  GE_CHK_STATUS_RET(graph_builder.Build(compute_graph, root_model, session_id));
  
  // 关键：根据ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED和GraphUnknownFlag选择构建路径
  // 静态shape：BuildForKnownShapeGraph()
  // 动态shape：BuildForDynamicShapeGraph()
  
  return SUCCESS;
}
```

## 六、关键验证点总结

| 阶段 | 验证函数 | 验证内容 | 判断结果 |
|------|----------|----------|----------|
| **图准备** | `CheckGraphAndUpdateOriginShape()` | 检查图结构完整性，确保输入节点shape初始化 | 输入节点shape是否完整 |
| **图准备** | `UpdateUninitializedOriginShape()` | 初始化未初始化的shape，确保shape信息完整 | 输入/输出tensor的origin_shape |
| **图拆分** | `MarkUnknownShapeNodes()` | 收集unknown shape节点，分类unknown shape和no-tiling节点 | unknown_shape_nodes_集合 |
| **图拆分** | `IsUnknownShapeNode()` | 判断单个节点是否为unknown shape | 检查4个条件 |
| **图拆分** | `IsGraphNeedUnknownShapePartition()` | **最终判定静态/动态shape** | need_unknown_shape_partition |
| **图优化** | `OptimizeAfterGraphNormalization()` | 归一化后优化 | shape相关优化 |
| **图优化** | `OptimizeGraphBeforeBuild()` | 构建前优化 | shape信息一致性检查 |
| **图编译** | `GraphBuilder::Build()` | 根据shape标志选择构建路径 | 静态/动态路径选择 |

## 七、静态shape和动态shape的判断条件

### 1. **静态shape判断条件**

```cpp
// 在IsGraphNeedUnknownShapePartition()中
if ((IsSubgraphMultiDims() || has_no_tiling_ || unknown_shape_no_tiling_nodes_.empty()) &&
    unknown_shape_nodes_.empty()) {
  // 设置为静态shape
  AttrUtils::SetBool(*GetRootGraph(), ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, false);
  need_unknown_shape_partition = false;
}
```

**条件**：
- `unknown_shape_nodes_.empty()`：没有unknown shape节点
- `unknown_shape_no_tiling_nodes_.empty()`：没有unknown shape no-tiling节点
- 或者满足特殊条件（子图多档位、has_no_tiling_）

### 2. **动态shape判断条件**

```cpp
// 在IsGraphNeedUnknownShapePartition()中
else {
  // 设置为动态shape
  GetRootGraph()->SetGraphUnknownFlag(true);
  AttrUtils::SetBool(*GetRootGraph(), ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, true);
  need_unknown_shape_partition = true;
}
```

**条件**：
- `!unknown_shape_nodes_.empty()`：存在unknown shape节点
- 或者存在unknown shape no-tiling节点
- 不满足静态shape的条件

### 3. **图编译阶段的判断**

```cpp
// 在GraphBuilder::Build()中
bool is_dynamic_shape = false;
(void)AttrUtils::GetBool(comp_graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dynamic_shape);

if (is_dynamic_shape || comp_graph->GetGraphUnknownFlag()) {
  // 动态shape路径
  BuildForDynamicShapeGraph(...);
} else {
  // 静态shape路径
  BuildForKnownShapeGraph(...);
}
```

**判断逻辑**：
- 检查`ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED`标志
- 检查`GraphUnknownFlag`标志
- 任何一个为true都走动态shape路径

## 八、unknown shape节点的识别条件

```cpp
// 在IsUnknownShapeNode()中
bool IsUnknownShape(const OpDescPtr &op_desc) {
  // 检查输出tensor
  for (auto &out_tensor : op_desc->GetAllOutputsDescPtr()) {
    if (out_tensor != nullptr && out_tensor->GetShape().IsUnknownShape()) {
      return true;  // 发现unknown维度
    }
  }
  
  // 检查输入tensor
  for (auto &in_tensor : op_desc->GetAllInputsDescPtr()) {
    if (in_tensor != nullptr && in_tensor->GetShape().IsUnknownShape()) {
      return true;  // 发现unknown维度
    }
  }
  
  return false;
}
```

**识别条件**：
1. **强制unknown shape属性**：`ATTR_NAME_IS_UNKNOWN_SHAPE`或`ATTR_NAME_FORCE_UNKNOWN_SHAPE`
2. **HostCpuEngine**：节点engine为`"DNN_VM_HOST_CPU"`
3. **tensor shape包含unknown维度**：任何输入或输出tensor的shape包含-1或负数
4. **子图为unknown shape**：任何子图被判定为unknown shape

## 九、总结

**静态shape和动态shape的验证机制**：

1. **图准备阶段**：
   - 检查图结构完整性
   - 确保输入节点的shape信息完整
   - 为后续shape推导提供基础

2. **图拆分阶段**：
   - 收集unknown shape节点
   - 判断每个节点的shape类型
   - **最终判定静态/动态shape类型**

3. **图优化阶段**：
   - 进行shape相关的优化
   - 确保shape信息的一致性

4. **图编译阶段**：
   - 根据前面阶段的判定结果选择构建路径
   - 静态shape和动态shape走不同的编译流程

**关键判断点**：
- `IsGraphNeedUnknownShapePartition()`：图拆分阶段的最终判定
- `GraphBuilder::Build()`：图编译阶段的路径选择
- `IsUnknownShapeNode()`：单个节点的shape类型判断

这种分阶段验证机制确保了shape类型判断的准确性和可靠性，每个阶段都有明确的职责和验证逻辑。
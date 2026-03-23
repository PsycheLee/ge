# 图编译中静态shape和动态shape的验证阶段

根据源码分析，图编译过程中有多个关键阶段会进行shape相关的验证。以下是主要的验证阶段：

## 一、图准备阶段

### 1. **GraphPrepare::CheckGraphAndUpdateOriginShape()**
```cpp
// 文件：compiler/graph/preprocess/graph_prepare.cc
Status GraphPrepare::CheckGraphAndUpdateOriginShape() const {
  // 检查图的完整性
  auto nodes = compute_graph_->GetAllNodes();
  if (nodes.empty()) {
    return GE_GRAPH_INIT_FAILED;
  }
  
  // 检查每个节点的opdesc
  for (const NodePtr &node : compute_graph_->GetAllNodes()) {
    if (node->GetOpDesc() == nullptr) {
      return GE_GRAPH_INIT_FAILED;
    }
    
    // 检查未初始化的shape
    if (IsInEdgeZeroNode(node)) {
      auto ret = UpdateUninitializedOriginShape(node);
      if (ret != SUCCESS) {
        return ret;
      }
    }
  }
  return SUCCESS;
}
```

**验证内容**：
- 图结构完整性检查
- 节点opdesc有效性验证
- 未初始化shape的检测和更新

### 2. **GraphPrepare::CheckRefOp()**
```cpp
// 检查引用算子的正确性
Status GraphPrepare::CheckRefOp() {
  std::set<NodePtr> ref_nodes;
  for (const NodePtr &node : compute_graph_->GetDirectNode()) {
    if (node == nullptr) {
      return PARAM_INVALID;
    }
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return PARAM_INVALID;
    }

    auto input_name_index = op_desc->GetAllInputName();
    auto outputs = op_desc->GetAllOutputName();
    for (const auto &name_index : input_name_index) {
      if (op_desc->GetOutputIndexByName(name_index.first) != -1) {
        if (CheckRefInputNode(node, name_index.first, ref_nodes) != SUCCESS) {
          return PARAM_INVALID;
        }
      }
    }
  }
  return SUCCESS;
}
```

**验证内容**：
- 引用算子的输入输出连接正确性
- 常量节点引用检查
- 内存引用关系验证

## 二、Shape推导阶段

### 1. **InferShapePass::InferShapeAndType()**
```cpp
// 文件：compiler/graph/passes/shape_optimize/infershape_pass.cc
graphStatus InferShapePass::InferShapeAndType(NodePtr &node) {
  // 验证节点
  if (NodeUtilsEx::Verify(node) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }
  
  // 检查是否为unknown shape图
  bool is_unknown_graph = node->GetOwnerComputeGraph()->GetGraphUnknownFlag();  
  
  if (!is_unknown_graph) {
    // 创建推导上下文
    InferenceContextPtr inference_context;
    ShapeRefiner::CreateInferenceContext(node, resource_context_mgr_, inference_context);
    
    // 调用shape推导函数
    Operator op = OpDescUtils::CreateOperatorFromNode(node);
    op.SetInferenceContext(inference_context);
    
    // 执行shape推导
    graphStatus status = CallInferShapeFunc(node, op);
    if (status != GRAPH_SUCCESS) {
      return GE_GRAPH_INFERSHAPE_FAILED;
    }
  }
  
  // 更新节点输出描述
  UpdateCurNodeOutputDesc(node);
  return SUCCESS;
}
```

**验证内容**：
- 节点验证（`NodeUtilsEx::Verify()`）
- Shape推导正确性检查
- 输入输出shape一致性验证
- Unknown shape图的特殊处理

### 2. **InferShapePass::Run()**
```cpp
Status InferShapePass::Run(ComputeGraphPtr graph) {
  // 按拓扑序遍历所有节点
  for (const auto &node : graph->GetAllNodes()) {
    // 对每个节点进行shape推导
    auto ret = Infer(node);
    if (ret != SUCCESS) {
      return ret;
    }
  }
  return SUCCESS;
}
```

**验证内容**：
- 按拓扑序进行shape推导
- 每个节点的shape推导结果验证
- 推导失败时的错误报告

## 三、动态shape分区阶段

### 1. **DynamicShapePartitioner::MarkUnknownShapeNodes()**
```cpp
// 文件：compiler/graph/partition/dynamic_shape_partition.cc
Status DynamicShapePartitioner::MarkUnknownShapeNodes() {
  // 遍历所有节点，收集unknown shape节点
  for (auto &node : GetRootGraph()->GetDirectNode()) {
    GE_CHK_STATUS_RET(CollectSpreadUnknownShapeNodes(node),
                      "[Call][CollectSpreadUnknownShapeNodes] for node:%s failed.", 
                      node->GetName().c_str());
  }
  
  // 输出unknown shape节点信息
  for (const auto &unknown_shape_node : unknown_shape_nodes_) {
    GELOGI("Collect unknown shape node:%s.", unknown_shape_node->GetNamePtr());
  }
  
  // 检查unknown shape和no-tiling节点的共存情况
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

**验证内容**：
- Unknown shape节点的收集和分类
- No-tiling节点的识别
- 混合场景的兼容性检查

### 2. **DynamicShapePartitioner::IsUnknownShapeNode()**
```cpp
Status DynamicShapePartitioner::IsUnknownShapeNode(NodePtr node, bool &is_unknown) {
  auto opdesc = node->GetOpDesc();
  
  // 检查强制unknown shape属性
  if (JudgeUnknowShapeWithAttr(opdesc)) {
    is_unknown = true;
    GELOGD("Mark force unknown node %s unknown as shape unknown.", node->GetName().c_str());
    return SUCCESS;
  }
  
  auto graph = GetRootGraph();
  GELOGD("node: %s, engine_name: %s.", 
           node->GetNamePtr(), opdesc->GetOpEngineName().c_str());
           
  // 检查HostCpuEngine
  if (opdesc->GetOpEngineName() == kHostCpuEngineName) {
    is_unknown = true;
    GELOGD("Mark host cpu node %s unknown as host engine as it relies on runtime scheduler for execution.",
           node->GetName().c_str());
    return SUCCESS;
  }

  // 检查tensor shape是否为unknown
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
  
  // 检查子图是否为unknown shape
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

**验证内容**：
- 强制unknown shape属性检查
- HostCpuEngine检查
- Tensor shape的unknown维度检查
- 子图unknown shape状态检查
- No-tiling能力检查

### 3. **DynamicShapePartitioner::IsGraphNeedUnknownShapePartition()**
```cpp
Status DynamicShapePartitioner::IsGraphNeedUnknownShapePartition(bool &need_unknown_shape_partition) {
  // 检查是否禁用动态shape分区
  bool no_need_dsp = false;
  if (AttrUtils::GetBool(GetRootGraph(), ATTR_NAME_NO_NEED_DYNAMIC_SHAPE_PARTITION, no_need_dsp) && no_need_dsp) {
    need_unknown_shape_partition = false;
    GELOGD("Skip dynamic shape partition, root graph name:%s.", GetRootGraph()->GetName().c_str());
    return SUCCESS;
  }

  // 标记unknown shape节点
  GE_CHK_STATUS_RET(MarkUnknownShapeNodes(), 
                    "[Call][MarkUnknownShapeNodes] failed, root grah name:%s.",
                    GetRootGraph()->GetName().c_str());
  
  // 判断是否需要动态shape分区
  // 动态节点支持no tiling时:
  // 1. 若是子图分档场景，则必须要走静态图；
  // 2. 若存在动态节点，且动态节点支持no tiling，则走静态图(不包括Data及NetOutput)
  // 3. 若非上述场景，存在动态节点就应该走动态图拆分，比如Data(-1)->NetOutput(-1)，必须走动态图拆分，否则加载会出错
  if ((IsSubgraphMultiDims() || has_no_tiling_ || unknown_shape_no_tiling_nodes_.empty()) &&
      unknown_shape_nodes_.empty()) {
    GELOGD("Skip dynamic shape partition of graph %s as all nodes are known shape.", 
             GetRootGraph()->GetName().c_str());
    
    // 设置为静态shape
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

**验证内容**：
- 动态shape分区禁用检查
- Unknown shape节点存在性检查
- 子图多档位场景检查
- No-tiling节点检查
- 最终shape类型判定和标志设置

## 四、图构建阶段

### 1. **GraphBuilder::Build()**
```cpp
// 文件：compiler/graph/build/graph_builder.cc
Status GraphBuilder::Build(ComputeGraphPtr &comp_graph, GeRootModelPtr &ge_root_model_ptr, uint64_t session_id) {
  FuncPerfScope func_perf_scope("GraphBuilder", __FUNCTION__);
  if (comp_graph == nullptr) {
    return GE_GRAPH_PARAM_NULLPTR;
  }
  
  ge_root_model_ptr = MakeShared<ge::GeRootModel>();
  if (ge_root_model_ptr == nullptr) {
    return MEMALLOC_FAILED;
  }

  // 常量转换优化
  ConvertConstOrConstantByLifecycle(comp_graph);
  GE_ASSERT_SUCCESS(GraphMemoryAssigner::AssignVarMemory(comp_graph));

  GeModelPtr ge_model_ptr = nullptr;
  bool is_dynamic_shape = false;
  
  // 检查动态shape标志
  // To be compatible with old process, do not verify return value temporarily.
  (void)AttrUtils::GetBool(comp_graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dynamic_shape);
  
  if (is_dynamic_shape || comp_graph->GetGraphUnknownFlag()) {
    // 构建动态shape图
    GE_CHK_STATUS_RET(
        BuildForDynamicShapeGraph(comp_graph, ge_root_model_ptr, ge_model_ptr, session_id, true),
        "[Build][DynamicShapeGraph] failed, graph:%s, session id:%lu.", 
        comp_graph->GetName().c_str(), session_id);
    
    GE_ASSERT_SUCCESS(ge_root_model_ptr->Initialize(comp_graph));
  } else {
    // 构建静态shape图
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

**验证内容**：
- 动态shape标志检查
- 静态/动态shape构建路径选择
- 模型初始化验证

### 2. **GraphBuilder::BuildForKnownShapeGraph()**
```cpp
Status GraphBuilder::BuildForKnownShapeGraph(ComputeGraphPtr &comp_graph,
                                             GeModelPtr &ge_model_ptr, 
                                             const uint64_t session_id,
                                             const bool has_assigned_var_mem) {
  GELOGI("Begin to build known shape graph[%s].", comp_graph->GetName().c_str());
  
  // 二次分区
  Status ret = SecondPartition(comp_graph);
  GE_CHK_STATUS_RET(ret, "[Call][SecondPartition] for Graph[%s] failed.", 
                    comp_graph->GetName().c_str());
  
  auto subgraph_map = graph_partitioner_.GetSubgraphMap();

  // 预构建模型
  ge::ModelBuilder builder(session_id, comp_graph, subgraph_map, 
                       stream_max_parallel_num_, hcom_parallel_, build_mode_);
  
  GE_TRACE_START(PreBuildModel);
  GE_CHK_STATUS_RET(builder.PreBuildModel(), 
                    "[PreBuild][Model] failed, Graph[%s].",
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(PreBuildModel, "GraphBuilder::PreBuildModel");

  // 计算算子参数
  GE_TRACE_START(CalcOpParam);
  GE_CHK_STATUS_RET(CalcOpParam(comp_graph), 
                    "[Calc][OpParam] fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(CalcOpParam, "GraphBuilder::CalcOpParam");

  ModelPtr model_ptr = MakeShared<ge::Model>();
  if (model_ptr == nullptr) {
    return MEMALLOC_FAILED;
  }
  
  builder.SetHasAssignedVarMemFlag(has_assigned_var_mem);
  
  // 构建模型获取任务
  GE_TRACE_START(BuildModelForGetTask);
  GE_CHK_STATUS_RET(builder.BuildModelForGetTask(*model_ptr), 
                    "[Build][Model] ForGetTask fail, Graph[%s].",
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(BuildModelForGetTask, "GraphBuilder::BuildModelForGetTask");

  // 获取任务信息
  GE_TRACE_START(GetTaskInfo);
  GE_ASSERT_SUCCESS(GetTaskInfo(builder, model_ptr, comp_graph, subgraph_map, session_id),
                    "[Get][FirstTaskInfo] fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(GetTaskInfo, "GraphBuilder::GetTaskInfo");

  // 刷新real stream
  GE_TRACE_START(RefreshRealStream);
  GE_ASSERT_NOTNULL(graph_2_task_generator_[comp_graph]);
  GE_ASSERT_SUCCESS(builder.RefreshRealStream(graph_2_task_generator_[comp_graph]->MutableNodeId2TaskDefs()),
                    "RefreshRealStream fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(RefreshRealStream, "GraphBuilder::RefreshRealStream");

  // 构建模型定义
  GE_TRACE_START(BuildModelDefForStream);
  GE_ASSERT_SUCCESS(builder.BuildModelDefForStream(*model_ptr), 
                    "[Build][Model] Part two fail, Graph[%s].");
  
  GE_COMPILE_TRACE_TIMESTAMP_END(BuildModelDefForStream, "GraphBuilder::BuildModelDefForStream");

  // 重新获取任务信息
  GE_TRACE_START(ReGetTaskInfo);
  GE_ASSERT_SUCCESS(ReGetTaskInfo(comp_graph, session_id, *model_ptr),
                    "ReGetTaskInfo fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(ReGetTaskInfo, "GraphBuilder::ReGetTaskInfo");

  // 保存数据到模型
  ge_model_ptr = MakeShared<ge::GeModel>();
  if (ge_model_ptr == nullptr) {
    return MEMALLOC_FAILED;
  }
  
  GE_CHK_STATUS_RET(builder.SaveDataToModel(*model_ptr, *ge_model_ptr),
                    "[Save][Data] ToModel fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GELOGD("Success to build graph[%s] model.", comp_graph->GetName().c_str());
  GE_COMPILE_TRACE_TIMESTAMP_END(BuildSubgraph, "GraphBuilder::Build");
  return SUCCESS;
}
```

**验证内容**：
- 静态shape图的二次分区验证
- 子图映射关系检查
- 算子参数计算验证
- 任务信息获取验证
- 模型定义构建验证

## 五、图结构检查阶段

### 1. **GraphLint::Run()**
```cpp
// 文件：compiler/graph/preprocess/checker/graph_lint.cc
Status GraphLint::Run(ComputeGraphPtr graph) {
  // 只支持根图检查
  if (graph->GetParentGraph() != nullptr) {
    GELOGW("Only support verify on root graph. Current graph %s is subgraph.", 
             root_graph->GetName().c_str());
    return SUCCESS;
  }
  
  // 执行各种图结构检查
  // - 节点连接检查
  // - 输入输出一致性检查
  // - 控制流结构检查
  // - 内存引用检查
  
  return SUCCESS;
}
```

**验证内容**：
- 图结构完整性检查
- 节点连接关系验证
- 输入输出一致性检查
- 控制流结构正确性检查

## 六、多批次配置检查阶段

### 1. **MultiBatchOptions::CheckInputSequence()**
```cpp
// 文件：compiler/graph/preprocess/multi_batch_options.cc
Status MultiBatchOptions::CheckInputSequence() {
  GELOGD("Start check input sequence from data nodes and input shape.");
  
  // 检查输入序列的一致性
  // - Data节点顺序检查
  // - Input shape与Data节点对应关系检查
  // - 动态shape参数一致性检查
  
  return SUCCESS;
}
```

**验证内容**：
- 输入节点顺序检查
- Input shape参数与Data节点对应关系验证
- 动态shape配置一致性检查

## 七、验证阶段总结

| 阶段 | 主要验证内容 | 关键函数 |
|------|--------------|----------|
| **图准备阶段** | 图结构完整性、节点有效性、未初始化shape | `CheckGraphAndUpdateOriginShape()` |
| **Shape推导阶段** | Shape推导正确性、输入输出一致性 | `InferShapeAndType()` |
| **动态shape分区阶段** | Unknown shape节点识别、子图状态、最终shape类型判定 | `IsUnknownShapeNode()`, `IsGraphNeedUnknownShapePartition()` |
| **图构建阶段** | 静态/动态路径选择、模型初始化 | `BuildForKnownShapeGraph()`, `BuildForDynamicShapeGraph()` |
| **图结构检查阶段** | 图结构完整性、连接关系、控制流正确性 | `GraphLint::Run()` |
| **多批次配置检查阶段** | 输入配置一致性、动态shape参数验证 | `CheckInputSequence()` |

## 八、关键验证点

### 1. **最关键的验证阶段**
```cpp
// 1. 动态shape分区阶段 - 最终判定
Status DynamicShapePartitioner::IsGraphNeedUnknownShapePartition(bool &need_unknown_shape_partition) {
  // 这个函数是判断静态/动态shape的关键
  
  if (unknown_shape_nodes_.empty() && unknown_shape_no_tiling_nodes_.empty()) {
    // 静态shape
    need_unknown_shape_partition = false;
  } else {
    // 动态shape
    need_unknown_shape_partition = true;
  }
}

// 2. 图构建阶段 - 根据判定结果选择构建路径
Status GraphBuilder::Build(ComputeGraphPtr &comp_graph, ...) {
  bool is_dynamic_shape = false;
  (void)AttrUtils::GetBool(comp_graph, ATTR_NAME_DYNAMIC_SHAPE_PARTITIONED, is_dynamic_shape);
  
  if (is_dynamic_shape || comp_graph->GetGraphUnknownFlag()) {
    BuildForDynamicShapeGraph(...);  // 动态shape路径
  } else {
    BuildForKnownShapeGraph(...);     // 静态shape路径
  }
}
```

### 2. **Unknown shape节点的识别**
```cpp
// 这个函数是识别unknown shape节点的核心
bool IsUnknownShape(const OpDescPtr &op_desc) {
  // 检查所有输出tensor
  for (auto &out_tensor : op_desc->GetAllOutputsDescPtr()) {
    if (out_tensor != nullptr && out_tensor->GetShape().IsUnknownShape()) {
      return true;  // 发现unknown维度
    }
  }
  
  // 检查所有输入tensor
  for (auto &in_tensor : op_desc->GetAllInputsDescPtr()) {
    if (in_tensor != nullptr && in_tensor->GetShape().IsUnknownShape()) {
      return true;  // 发现unknown维度
    }
  }
  
  return false;
}
```

## 九、实际调试建议

### 1. **启用详细日志**
```bash
# 启用debug级别日志
export ASCEND_GLOBAL_LOG_LEVEL=1

# 重新编译模型
atc --model=model.onnx --framework=5 --[其他参数]

# 查看关键日志
grep -i "unknown shape\|dynamic shape\|known shape" atc_compile.log
grep -i "CheckGraphAndUpdateOriginShape\|InferShapeAndType\|IsUnknownShapeNode" atc_compile.log
```

### 2. **关键日志识别**
```bash
# 图准备阶段
grep "CheckGraphAndUpdateOriginShape" atc_compile.log

# Shape推导阶段
grep"InferShapeAndType" atc_compile.log

# 动态shape分区阶段
grep "Collect unknown shape node" atc_compile.log
grep "dynamic shape partitioned flag" atc_compile.log
grep "Skip dynamic shape partition" atc_compile.log

# 图构建阶段
grep "Begin to build known shape graph" atc_compile.log
grep "Begin to build dynamic shape graph" atc_compile.log
```

### 3. **分阶段验证**
```bash
# 阶段1：图准备验证
echo "=== 图准备阶段 ==="
grep -A 5 "CheckGraphAndUpdateOriginShape" atc_compile.log

# 阶段2：Shape推导验证
echo "=== Shape推导阶段 ==="
grep -A 5 "InferShapeAndType" atc_compile.log

# 阶段3：动态shape分区验证
echo "=== 动态shape分区阶段 ==="
grep -A 5 "IsUnknownShapeNode" atc_compile.log
grep -A 5 "IsGraphNeedUnknownShapePartition" atc_compile.log

# 阶段4：图构建验证
echo "=== 图构建阶段 ==="
grep -A 5 "BuildForKnownShapeGraph\|BuildForDynamicShapeGraph" atc_compile.log
```

## 总结

在图编译过程中，**最关键的验证阶段**是：

1. **动态shape分区阶段** (`DynamicShapePartitioner::IsGraphNeedUnknownShapePartition()`)
   - 这是最终判定静态/动态shape的关键阶段
   - 会输出详细的unknown shape节点信息

2. **图构建阶段** (`GraphBuilder::Build()`)
   - 根据前面的判定结果选择不同的构建路径
   - 会明确说明走的是静态还是动态shape路径

3. **Shape推导阶段** (`InferShapePass::InferShapeAndType()`)
   - 对每个节点进行shape推导和验证
   - 会识别出导致unknown shape的具体原因

通过在这些阶段启用详细日志，可以准确定位为什么预期是静态shape但实际却是动态shape。
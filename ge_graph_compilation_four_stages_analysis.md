# GE图编译四个核心阶段分析

## 一、图准备阶段

### 1. **核心类和入口**

```cpp
// 文件：compiler/graph/preprocess/graph_prepare.h
class GraphPrepare {
public:
  GraphPrepare();
  virtual ~GraphPrepare();
  
  // 主要入口函数
  Status PrepareInit(const GraphNodePtr &graph_node, uint64_t session_id = 0,
                    GraphRebuildStateCtrl *graph_rebuild_state_ctrl = nullptr,
                    ResourceContextMgr *resource_context_mgr = nullptr);
  
  Status NormalizeGraph(const ComputeGraphPtr &compute_graph,
                     const std::map<std::string, std::string> &options,
                     const std::vector<GeTensor> &user_input);
  
  Status PrepareDynShape();
  Status PrepareRunningFormatRefiner();
  void SetOptions(const GraphManagerOptions &options);
  Status GenerateInfershapeGraph(ConstGraphPtr graph);
  Status SwitchOpOptimize(ComputeGraphPtr &compute_graph) const;
  void SetGraphNormalized(const bool graph graph_normalized);
  
  // 静态函数，用于shape推导
  static Status InferShapeForPreprocess(ComputeGraphPtr &compute_graph, 
                                        GraphRebuildStateCtrl *rebuild_ctrl,
                                        ResourceContextMgr *resource_mgr);
  
  Status CheckAippInsert();
  
private:
  // 移除编译注入的属性
  void RemoveMagicCompiledAttrs() const;
  Status CheckGraphAndUpdateOriginShape() const;
  Status Init(const ge::Graph &graph, uint64_t session_id = 0,
               GraphRebuildStateCtrl *graph_rebuild_state_ctrl = nullptr,
               ResourceContextMgr *resource_context_mgr = nullptr);
  Status CheckRefInputNode(const NodePtr &node, const std::string &input_name,
                            const std::set<NodePtr> &ref_nodes) const;
  Status CheckRefOp();
  Status AdjustDataOpOutput(const NodePtr &node) const;
  Status CheckInternalFormat(const NodePtr &input_node, const GeTensorDesc &desc) const;
  Status UpdateDataInputOutputDesc(int64_t index, const OpDescPtr &op, GeTensorDesc &desc) const;
  Status UpdateInput(const std::vector<GeTensor> &user_input, const std::map<std::string, std::string> &graph_option);
  Status CheckAndUpdateInput(const std::vector<GeTensor> &user_input,
                              const std::map<std::string, std::string> &graph_option);
  Status CheckConstOp() const;
  Status CheckTensorIsValid(const NodePtr &node, int64_t shape_size, size_t data_size,
                             size_t dim_num, DataType data_type) const;
  Status VerifyConstOp(const NodePtr &node) const;
  Status CheckUserInput(const std::vector<GeTensor> &user_input);
  Status UpdateDataNetOutputByStorageFormat() const;
  Status UpdateDataByStorageFormat(const NodePtr &data_node) const;
  Status UpdateConstPlaceHolderByStorageFormat(const NodePtr &node) const;
  Status PrepareOptimize();
  Status TryDoAipp();
  Status UpdateVariableFormats(const ComputeGraphPtr &graph) const;
  Status FormatAndShapeProcess();
  Status SaveOriginalGraphToOmModel() const;
  Status ProcessNetOutput() const;
  Status UpdateInputOutputByOptions();
  Status CtrlFlowPreProcess() const;
  Status ProcessAippNodesDataFormat();
  
  bool IsTansDataOpData(const ge::NodePtr &var_node) const;
  
  Status GraphEquivalentTransformation();
  Status CopyVarIntoSubgraph() const;
  void TypeConversionOfConstant() const;
  bool IsDynamicDims(const NodePtr &input_node) const;
  Status UpdateUninitializedOriginShape(const NodePtr &input_node) const;
  Status RunCustomPass() const;
  Status InferFormatStage2() const;
};
```

### 2. **核心逻辑流程**

```cpp
// 文件：compiler/graph/preprocess/graph_prepare.cc
Status GraphPrepare::NormalizeGraph(const ComputeGraphPtr &compute_graph,
                                    const std::map<std::string, std::string> &options,
                                    const std::vector<GeTensor> &user_input) {
  GetLocalOmgContext().type = static_cast<domi::FrameworkType>(options_.framework_type);
  GE_CHECK_NOTNULL(compute_graph);
  compute_graph_ = compute_graph;
  session_id_ = compute_graph_->GetSessionID();

  // 步骤1：移除编译注入的属性
  RemoveMagicCompiledAttrs();
  
  // 步骤2：检查图结构并更新原始shape
  GE_CHK_STATUS_RET(CheckGraphAndUpdateOriginShape(), 
                    "[Check][Graph] fail");
  
  // 步骤3：检查并更新用户输入
  PP_RUN_AND_DUMP("CheckAndUpdateInput", CheckAndUpdateInput, user_input, options);
  
  // 步骤4：图等价变换
  PP_RUN_AND_DUMP("GraphEquivalentTransformation", GraphEquivalentTransformation);
  
  // 步骤5：处理输出节点
  PP_RUN_AND_DUMP("ProcessOutput", ProcessNetOutput);
  
  // 步骤6：图结构检查
  GraphLint graph_lint;
  (void)graph_lint.Verify(compute_graph);

  // 步骤7：图优化（如果未归一化）
  if (!graph_normalized_) {
    GraphOptimize graph_optimize;
    PP_RUN_AND_DUMP("OptimizeAfterGraphNormalization", 
                    graph_optimize.OptimizeAfterGraphNormalization, compute_graph_);
  }
  
  // 步骤8：复制变量到子图
  PP_RUN("CopyVarIntoSubgraph", CopyVarIntoSubgraph);
  
  // 步骤9：检查AIPP插入
  GE_CHK_STATUS_RET(CheckAippInsert());
  
  graph_normalized_ = true;
  return SUCCESS;
}
```

### 3. **重要结构和功能**

| 功能模块 | 核心函数 | 作用 |
|----------|----------|------|
| **图结构检查** | `CheckGraphAndUpdateOriginShape()` | 检查图完整性，更新输入节点的原始shape |
| **输入处理** | `CheckAndUpdateInput()` | 检查并更新用户输入的shape和格式 |
| **图等价变换** | `GraphEquivalentTransformation()` | 对图进行等价变换优化 |
| **输出处理** | `ProcessNetOutput()` | 处理网络输出节点 |
| **AIPP处理** | `TryDoAipp()` | 处理AIPP（图像预处理）节点 |
| **格式和shape处理** | `FormatAndShapeProcess()` | 处理数据格式和shape推导 |
| **控制流预处理** | `CtrlFlowPreProcess()` | 处理控制流相关节点 |

## 二、图拆分阶段

### 1. **核心类和入口**

```cpp
// 文件：compiler/graph/partition/base_partitioner.h
class BasePartitioner {
public:
  friend class BaseCluster;
  friend class HeterogeneousCluster;
  friend class FlowCluster;
  friend class DynamicShapeCluster;
  
  using ClusterFilter = std::function<bool(const std::shared_ptr<BaseCluster> &cluster)>;
  using ClusterCompareFunc =
      std::function<bool(const std::shared_ptr<BaseCluster> &a, const std::shared_ptr<BaseCluster> &b)>;
  
  explicit BasePartitioner(ge::ComputeGraphPtr graph) : root_graph_(std::move(graph)) {}
  virtual ~BasePartitioner() = default;
  
  // 调试函数
  virtual void LogDebugString(bool is_failed) const;
  
  // 主要入口函数
  virtual Status Partition() = 0;
  
  virtual std::string GetSubgraphName(const BaseCluster &cluster) const = 0;
  
  virtual bool IsNeedBuildPartitionFrame(const BaseCluster &cluster) const = 0;
  
  virtual void ClearResource();
  
  void DumpGraph(const std::string &suffix) const;
  
  Status TopologicalSortClusters(const ClusterFilter &cluster_filter);
  std::vector<std::shared_ptr<BaseCluster>> GetUniqueClusters(const ClusterFilter &cluster_filter);
  
  // 分区实现
  virtual Status PartitionImpl();
  
  // 建立分区的输入输出锚点
  virtual Status BuildPartitionFrame();
  
  // 建立分区间的连接关系
  virtual Status CombinePartitionFrame() const;
  
  // 将分区中的节点转换为完整的ComputeGraph
  virtual Status BuildPartitionSubgraph();
  
  virtual Status InitClusters() = 0;
  virtual Status MergeClusters() = 0;
  virtual Status ProcessUniqueClusters() = 0;
  virtual std::string GetPartitionName() const = 0;
  
  static Status CheckWritableVarNode(const ComputeGraphPtr &root_graph);
  
protected:
  const ComputeGraphPtr &GetRootGraph() const { return root_graph_; }
  void SetRootGraph(const ComputeGraphPtr &root_graph) { root_graph_ = root_graph; }
  
  const std::shared_ptr<BaseCluster> &GetCluster(const NodePtr &node) { 
    return node_2_cluster_[node]; 
  }
  
  void SetCluster(const NodePtr &node, const shared_ptr<BaseCluster> &cluster) {
    node_2_cluster_[node] = cluster;
  }

  void RecordClusters(const shared_ptr<BaseCluster> &cluster) {
    clusters_.emplace(cluster);
  }

  void ClearClusters() {
    clusters_.clear();
    node_2_cluster_.clear();
    ordered_cluster_.clear();
    unique_clusters_.clear();
    sorted_unique_clusters_.clear();
    type_index_to_type_.clear();
  }

  // 按拓扑序排序唯一集群
  Status SortUniqueClusters(const ClusterCompareFunc &compare_func);
  
  const std::vector<std::shared_ptr<BaseCluster>> &GetOrderedClusters() const {
    return ordered_cluster_;
  }
  
  const std::unordered_set<std::shared_ptr<BaseCluster>> &GetUniqueClusters() const {
    return unique_clusters_;
  }

  const std::vector<std::shared_ptr<BaseCluster>> &GetSortedUniqueClusters() const {
    return sorted_unique_clusters_;
  }
  
  void InsertIndexType(const int32_t index, const std::string &type);

private:
  const ComputeGraphPtr root_graph_;
  std::unordered_map<NodePtr, std::shared_ptr<BaseCluster>> node_2_cluster_;
  std::vector<std::shared_ptr<BaseCluster>> clusters_;
  std::unordered_set<std::shared_ptr<BaseCluster>> unique_clusters_;
  std::vector<std::shared_ptr<BaseCluster>> ordered_cluster_;
  std::vector<std::shared_ptr<BaseCluster>> sorted_unique_clusters_;
  std::map<int32_t, std::string> type_index_to_type_;
};
```

### 2. **核心逻辑流程**

```cpp
// 文件：compiler/graph/partition/base_partitioner.cc
Status BasePartitioner::PartitionImpl() {
  // 步骤1：初始化集群
  GE_CHK_STATUS_RET(InitClusters(), 
                    "[Call][InitClusters] failed, graph:%s.", 
                    root_graph_->GetName().c_str());
  
  // 步骤2：合并集群
  GE_CHK_STATUS_RET(MergeClusters(), 
                    "[Call][MergeClusters] failed, graph:%s.", 
                    root_graph_->GetName().c_str());
  
  // 步骤3：处理唯一集群
  GE_CHK_STATUS_RET(ProcessUniqueClusters(), 
                    "[Call][ProcessUniqueClusters] failed, graph:%s.",
                    root_graph_->GetName().c_str());
  
  // 步骤4：构建分区框架
  GE_CHK_STATUS_RET(BuildPartitionFrame(), 
                    "[Call][BuildPartitionFrameNoLinkParent] failed, graph:%s.",
                    root_graph_->GetName().c_str());
  
  // 步骤5：组合分区框架
  GE_CHK_STATUS_RET(CombinePartitionFrame(), 
                    "[Call][CombinePartitionFrame] failed, graph:%s.",
                    root_graph_->GetName().c_str());
  
  // 步骤6：构建分区子图
  GE_CHK_STATUS_RET(BuildPartitionSubgraph(), 
                    "[Call][BuildPartitionSubgraph] failed, graph:%s.",
                    root_graph_->GetName().c_str());
  
  return SUCCESS;
}
```

### 3. **重要结构和功能**

| 功能模块 | 核心函数 | 作用 |
|----------|----------|------|
| **集群初始化** | `InitClusters()` | 初始化图中的节点集群 |
| **集群合并** | `MergeClusters()` | 合并相似的集群 |
| **唯一集群处理** | `ProcessUniqueClusters()` | 处理唯一的集群 |
| **分区框架构建** | `BuildPartitionFrame()` | 建立分区的输入输出锚点 |
| **分区框架组合** | `CombinePartitionFrame()` | 建立分区间的连接关系 |
| **子图构建** | `BuildPartitionSubgraph()` | 将分区转换为子图 |

### 4. **动态shape分区特化**

```cpp
// 文件：compiler/graph/partition/dynamic_shape_partition.h
class DynamicShapePartitioner : public BasePartitioner {
public:
  // 动态shape分区特有方法
  Status IsGraphNeedUnknownShapePartition(bool &need_unknown_shape_partition);
  Status MarkUnknownShapeNodes();
  Status IsUnknownShapeNode(NodePtr node, bool &is_unknown);
  
private:
  // Unknown shape节点集合
  std::set<NodePtr> unknown_shape_nodes_;
  std::set<NodePtr> unknown_shape_no_tiling_nodes_;
  std::set<NodePtr> known_shape_nodes_;
  
  // 标志位
  bool has_no_tiling_ = false;
  bool has_special_node_ = false;
  
  // 子图多档位检查
  bool IsSubgraphMultiDims() const;
  
  // 设置unknown shape标志
  void SetRootGraphUnknown() const;
};
```

## 三、图优化阶段

### 1. **核心类和入口**

```cpp
// 文件：inc/graph_metadef/common/optimizer/graph_optimizer.h
class GraphOptimizer {
public:
    virtual ~GraphOptimizer() {}
  
  // 初始化和清理
  virtual Status Initialize(const std::map<std::string, std::string> &options,
                             OptimizeUtility *const optimize_utility = 0);
  virtual Status Finalize() = 0;
  
  virtual Status FinalizeSessionInfo(ComputeGraph& graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 初始化处理，因为options可能在不同的构建过程中不同
  virtual Status OptimizeGraphInit(ComputeGraph& graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 优化原始图，用于FE量化优化
  virtual Status OptimizeGraphPrepare(ComputeGraph& graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 归一化后优化图，包含多档位和前/后处理
  virtual Status OptimizeAfterGraphNormalization(const ComputeGraphPtr& graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 构建前优化图，用于RTS
  virtual Status OptimizeGraphBeforeBuild(ComputeGraph& graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 优化原始图，在图准备阶段使用
  virtual Status OptimizeOriginalGraph(ComputeGraph &graph) = 0;
  
  // 优化原始图，用于在图准备阶段转换算子插入
  virtual Status OptimizeOriginalGraphJudgeInsert(ComputeGraph &graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 优化融合后的图
  virtual Status OptimizeFusedGraph(ComputeGraph &graph) = 0;
  
  // 优化整个图，在图合并阶段后使用
  virtual Status OptimizeWholeGraph(ComputeGraph &graph) = 0;
  
  // 获取图优化器属性
  virtual Status GetAttributes(GraphOptimizerAttribute &attrs) const = 0;
  
  // 优化流图
  virtual Status OptimizeStreamGraph(ComputeGraph &graph, const RunContext &context) {
    (void)graph;
    (void)context;
    return SUCCESS;
  }
  
  // 优化流化的整个图
  virtual Status OptimizeStreamedWholeGraph(ComputeGraph &graph) {
    (void)graph;
    return SUCCESS;
  }
  
  // 算子编译
  virtual Status OptimizeFusedGraphAfterGraphSlice(ComputeGraph &graph) {
    (void)graph;
    return SUCCESS;
  }
};
```

### 2. **核心逻辑流程**

```cpp
// 图优化阶段调用流程
Status OptimizeGraph(ComputeGraphPtr graph) {
  GraphOptimizer optimizer;
  
  // 步骤1：初始化优化器
  GE_CHK_STATUS_RET(optimizer.Initialize(options, optimize_utility));
  
  // 步骤2：优化原始图（图准备阶段）
  GE_CHK_STATUS_RET(optimizer.OptimizeOriginalGraph(*graph));
  
  // 步骤3：优化融合后的图
  GE_CHK_STATUS_RET(optimizer.OptimizeFusedGraph(*graph));
  
  // 步骤4：优化整个图
  GE_CHK_STATUS_RET(optimizer.OptimizeWholeGraph(*graph));
  
  // 步骤5：图归一化后优化
  GE_CHK_STATUS_RET(optimizer.OptimizeAfterGraphNormalization(graph));
  
  // 步骤6：图构建前优化
  GE_CHK_STATUS_RET(optimizer.OptimizeGraphBeforeBuild(*graph));
  
  // 步骤7：清理优化器
  GE_CHK_STATUS_RET(optimizer.Finalize());
  
  return SUCCESS;
}
```

### 3. **重要优化类型**

| 优化阶段 | 函数 | 优化内容 |
|----------|------|----------|
| **原始图优化** | `OptimizeOriginalGraph()` | 对原始模型图进行优化 |
| **融合图优化** | `OptimizeFusedGraph()` | 对算子融合后的图进行优化 |
| **全图优化** | `OptimizeWholeGraph()` | 对整个图进行综合优化 |
| **归一化后优化** | `OptimizeAfterGraphNormalization()` | 图归一化后的优化 |
| **构建前优化** | `OptimizeGraphBeforeBuild()` | 图构建前的最后优化 |
| **流图优化** | `OptimizeStreamGraph()` | 流水线图的优化 |

## 四、图编译阶段

### 1. **核心类和入口**

```cpp
// 文件：compiler/graph/build/graph_builder.h
class GraphBuilder {
public:
  GraphBuilder();
  GraphBuilder(const GraphBuilder &in) = delete;
  GraphBuilder &operator=(const GraphBuilder &in) = delete;
  virtual ~GraphBuilder() = default;
  
  // 主要入口函数
  Status Build(ComputeGraphPtr &comp_graph, GeRootModelPtr &ge_root_model_ptr,
                uint64_t session_id = INVALID_SESSION_ID);
  
  void SetOptions(const GraphManagerOptions &options);
  Status BuildForEvaluate(ComputeGraphPtr &compute_graph, ModelDataInfo &model);
  
private:
  // 静态shape图构建
  Status BuildForKnownShapeGraph(ComputeGraphPtr &comp_graph,
                               GeModelPtr &ge_model_ptr, 
                               const uint64_t session_id,
                               const bool has_assigned_var_mem);
  
  // 动态shape图构建
  Status BuildForDynamicShapeGraph(ComputeGraphPtr &comp_graph, 
                                    GeRootModelPtr &ge_root_model_ptr,
                                    GeModelPtr &ge_model_ptr, 
                                    const uint64_t session_id,
                                    const bool has_assigned_var_mem);
  
  // 二次分区
  Status SecondPartition(const ComputeGraphPtr &comp_graph);
  
  // 算子参数计算
  Status CalcOpParam(const ge::ComputeGraphPtr &graph);
  
  // 任务信息获取
  Status GetTaskInfo(const ge::ModelBuilder &builder, 
                   const ModelPtr &model_ptr, 
                   ComputeGraphPtr &comp_graph, 
                   Graph2SubGraphInfoList &subgraph_map, 
                   uint64_t session_id);
  
  // 模型定义构建
  Status ReGetTaskInfo(const ComputeGraphPtr &comp_graph, 
                      uint64_t session_id, 
                      Model &model);
  
  // 常量转换优化
  static void ConvertConstOrConstantByLifecycle(const ComputeGraphPtr &comp_graph);
  
  // 输入大小设置
  Status SetInputSize(const ge::NodePtr &node_ptr);
  Status UpdateDataInputSize(const ge::NodePtr &node_ptr) const;
  Status UpdateParentNodeOutputSize(const ge::ComputeGraphPtr &graph, 
                                const ge::NodePtr &parent_node_ptr) const;
  
  // 动态shape相关
  Status CalcDynShapeRootGraphDataSize(const ge::OpDescPtr &op_desc) const;
  Status AssignAttachedResourceForAllDynamicGraph(const ComputeGraphPtr &comp_graph,
                                                   GeRootModelPtr &ge_root_model);
  Status BuildForUnknownShapeAllGraphs(ComputeGraphPtr &comp_graph, 
                                        GeRootModelPtr &ge_root_model_ptr,
                                        GeModelPtr &ge_model_ptr, 
                                        const uint64_t session_id,
                                        const bool has_assigned_var_mem);
  Status RefreshInfoOfDynamicShapeGraph(ComputeGraphPtr &comp_graph, 
                                     GeRootModelPtr &ge_root_model);
  
  // 内存相关
  Status SetConstantInputOffset(const ComputeGraphPtr &comp_graph) const;
  Status AddOutputMemTypeForNode(const NodePtr &node);
  Status CalcLogIdAndSetAttr(const OpDescPtr &op_desc, 
                              const std::vector<int64_t> &trace_nodes,
                              const int64_t node_index, 
                              const int64_t start_id) const;
  
  static bool IsDataDirectConnNetoutput(ComputeGraphPtr &comp_graph);
  
  int32_t build_mode_;
  
  std::map<std::string, int32_t> stream_max_parallel_num_;
  bool hcom_parallel_;
  
  std::map<ComputeGraphPtr, RunContext> graph_2_run_context_;
  std::map<ComputeGraphPtr, std::unique_ptr<TaskGenerator>> graph_2_task_generator_;
  
  EnginePartitioner graph_partitioner_;
};
```

### 2. **核心逻辑流程**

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
  
  // 步骤2：检查动态shape标志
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

### 3. **静态shape图构建流程**

```cpp
Status GraphBuilder::BuildForKnownShapeGraph(ComputeGraphPtr &comp_graph,
                                             GeModelPtr &ge_model_ptr, 
                                             const uint64_t session_id,
                                             const bool has_assigned_var_mem) {
  GELOGI("Begin to build known shape graph[%s].", comp_graph->GetName().c_str());
  
  // 步骤1：二次分区
  Status ret = SecondPartition(comp_graph);
  GE_CHK_STATUS_RET(ret, "[Call][SecondPartition] for Graph[%s] failed.", 
                    comp_graph->GetName().c_str());
  auto subgraph_map = graph_partitioner_.GetSubGraphMap();

  // 步骤2：创建ModelBuilder
  GE_TRACE_START(BuildSubgraph);
  ge::ModelBuilder builder(session_id, comp_graph, subgraph_map, 
                       stream_max_parallel_num_, hcom_parallel_, build_mode_);
  
  // 步骤3：预构建模型
  GE_TRACE_START(PreBuildModel);
  GE_CHK_STATUS_RET(builder.PreBuildModel(), 
                    "[PreBuild][Model] failed, Graph[%s].",
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(PreBuildModel, "GraphBuilder::PreBuildModel");

  // 步骤4：计算算子参数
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
  
  // 步骤5：构建模型获取任务
  GE_TRACE_START(BuildModelForGetTask);
  GE_CHK_STATUS_RET(builder.BuildModelForGetTask(*model_ptr), 
                    "[Build][Model] ForGetTask fail, Graph[%s].",
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(BuildModelForGetTask, "GraphBuilder::BuildModelForGetTask");

  // 步骤6：获取任务信息
  GE_TRACE_START(GetTaskInfo);
  GE_ASSERT_SUCCESS(GetTaskInfo(builder, model_ptr_ptr, comp_graph, subgraph_map, session_id),
                    "[Get][FirstTaskInfo] fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GE_COMPILE_TRACE_TIMESTAMP_END(GetTaskInfo, "GraphBuilder::GetTaskInfo");

  // 步骤7：刷新real stream
  GE_TRACE_START(RefreshInfoOfDynamicShapeGraph);
  GE_ASSERT_SUCCESS(builder.RefreshRealStream(...));
  
  // 步骤8：构建模型定义
  GE_TRACE_START(BuildModelDefForStream);
  GE_ASSERT_SUCCESS(builder.BuildModelDefForStream(*model_ptr));
  
  // 步骤9：重新获取任务信息
  GE_TRACE_START(ReGetTaskInfo);
  GE_ASSERT_SUCCESS(ReGetTaskInfo(comp_graph, session_id, *model_ptr));
  
  // 步骤10：保存数据到模型
  ge_model_ptr = MakeShared<ge::GeModel>();
  if (ge_model_ptr == nullptr) {
    return MEMALLOC_FAILED;
  }
  
  GE_CHK_STATUS_RET(builder.SaveDataToModel(*model_ptr, *ge_model_ptr),
                    "[Save][Data] ToModel fail, Graph[%s].", 
                    comp_graph->GetName().c_str());
  
  GELOGD("Success to build graph[%s] model.", comp_graph->GetName().c_str());
  return SUCCESS;
}
```

## 五、四个阶段的整体流程

```cpp
// GE图编译完整流程
Status CompileGraph(GraphPtr graph, GeRootModelPtr &root_model) {
  // 阶段1：图准备
  GraphPrepare graph_prepare;
  GE_CHK_STATUS_RET(graph_prepare.PrepareInit(graph_node, session_id));
  GE_CHK_STATUS_RET(graph_prepare.NormalizeGraph(compute_graph, options, user_input));
  
  // 阶段2：图拆分
  BasePartitioner partitioner(compute_graph);
  GE_CHK_STATUS_RET(partitioner.Partition());
  
  // 阶段3：图优化
  GraphOptimizer optimizer optimizer;
  GE_CHK_STATUS_RET(optimizer.Initialize(options));
  GE_CHK_STATUS_RET(optimizer.OptimizeWholeGraph(*compute_graph));
  GE_CHK_STATUS_RET(optimizer.Finalize());
  
  // 阶段4：图编译
  GraphBuilder graph_builder;
  GE_CHK_STATUS_RET(graph_builder.Build(compute_graph, root_model, session_id));
  
  return SUCCESS;
}
```

## 六、总结

| 阶段 | 核心类 | 主要入口 | 核心功能 |
|------|----------|----------|----------|
| **图准备** | `GraphPrepare` | `NormalizeGraph()` | 图结构检查、输入处理、格式转换、shape初始化 |
| **图拆分** | `BasePartitioner` | `Partition()` | 集群管理、分区框架构建、子图生成 |
| **图优化** | `GraphOptimizer` | `OptimizeWholeGraph()` | 算子融合、常量折叠、图结构优化 |
| **图编译** | `GraphBuilder` | `Build()` | 任务生成、内存分配、模型构建 |

### 关键特点

1. **流水线式处理**：四个阶段按顺序执行，每个阶段输出作为下一阶段输入
2. **模块化设计**：每个阶段有独立的类和接口，便于扩展和维护
3. **多态支持**：通过虚函数支持不同类型图的特化处理
4. **错误处理**：每个阶段都有完善的错误检查和报告机制

### 技术要点

1. **图准备阶段**：
   - 确保输入节点的shape信息完整
   - 处理AIPP（图像预处理）节点
   - 进行图等价变换优化

2. **图拆分阶段**：
   - 将大图拆分为多个子图
   - 支持动态shape分区
   - 建立子图间的连接关系

3. **图优化阶段**：
   - 算子融合和常量折叠
   - 图结构优化
   - 格式和布局优化

4. **图编译阶段**：
   - 任务生成和调度
   - 内存分配和管理
   - 生成最终的OM模型

文件路径参考：
- 图准备：compiler/graph/preprocess/graph_prepare.h/cc
- 图拆分：compiler/graph/partition/base_partitioner.h/cc
- 图优化：inc/graph_metadef/common/optimizer/graph_optimizer.h
- 图编译：compiler/graph/build/graph_builder.h/cc
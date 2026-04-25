# MiniDAG 设计方案审核回复

**回复日期**: 2026-04-20
**方案文档**: docs/superpowers/specs/2026-04-17-minidag-design.md
**审核疑问**: docs/superpowers/Q.md

---

## 一、架构设计疑问回复

### 1. GetAllNodes() 拓扑序保证问题

**回复**:

根据源码分析（compute_graph.h:69-86），关键区别如下：

```cpp
// GetAllNodes(): 递归获取当前图和其子图的节点合集
// 返回顺序：{node0, node1, {subgraph_node0, {sub_subgraph_node0, ..., sub_subgraph_noden}... ,subgraph_noden}, ... ,noden}
Vistor<NodePtr> GetAllNodes() const;

// GetDirectNode(): 仅获取当前图直接包含的节点，不递归处理子图
// 返回顺序：{node0, node1, ..., noden}
Vistor<NodePtr> GetDirectNode() const;
```

**对设计的影响**：
- MiniDAG 的 `FromGEGraph` 应明确调用 `GetDirectNode()` 而非 `GetAllNodes()`
- 对于有 Switch/Merge 等控制流的图，拓扑序稳定性需依赖 GE 已完成的排序
- **建议修改**：在 DAGAdapter::ConvertNodes 中明确使用 `ge_graph->GetDirectNode()`，仅处理根图节点

**关于子图节点**：
- `GetAllNodes()` 包含子图节点，但 MiniDAG MVP 阶段设计目标是处理根图
- 子图内的流分配由 GE 内部机制处理（PartitionedCall 节点携带子图）

---

### 2. ConstGraphPtr 与 StreamPassContext.SetStreamId() 签名匹配

**回复**:

根据源码（register_custom_pass.h:109 和 graph.h:172）：

```cpp
// StreamPassContext::SetStreamId 接收 const GNode&
graphStatus SetStreamId(const GNode &node, int64_t stream_id);

// FindNodeByName 返回 GNodePtr（shared_ptr<GNode>)
GNodePtr FindNodeByName(const AscendString &node_name) const;
```

**类型匹配分析**：
- `GNodePtr` 是 `std::shared_ptr<GNode>`
- `SetStreamId` 接收 `const GNode&`，可直接解引用 shared_ptr：`context.SetStreamId(*gnode, stream_id)`
- **文档代码正确**，无需额外转换

**实际实现验证**（custom_pass_context_impl.h:33-50）：
```cpp
graphStatus SetStreamId(const GNode &node, int64_t stream_id) const {
  // ...
  compute_node->GetOpDesc()->SetStreamId(stream_id);  // 最终设置到 OpDesc
  return GRAPH_SUCCESS;
}
```

---

## 二、边界场景疑问回复

### 3. 子图（PartitionedCall/Case）处理

**回复**:

**现状分析**：
MiniDAG MVP 设计文档未涉及子图处理，这是 P0 优先级问题。

**解决方案**：

| 问题 | MVP 策略 | Phase 2 扩展 |
|------|---------|-------------|
| 子图内独立流分配 | 不处理，由 GE 内部机制处理 | 递归处理子图 |
| 子图节点表示 | 仅在根图层级，不展开 | 提供子图展开接口 |
| STREAMACTIVE 等控制节点 | 不处理 | 支持 DFS 控制流模型 |

**实现建议**：
```cpp
// 在 FromGEGraph 中明确处理范围
std::shared_ptr<DAGGraph> DAGAdapter::FromGEGraph(const ge::ConstGraphPtr& ge_graph) {
  // MVP: 仅处理根图直接节点
  auto gnodes = ge_graph->GetDirectNode();  // 使用 GetDirectNode 而非 GetAllNodes

  // Phase 2 可扩展：递归处理子图
  // for (auto& subgraph : ge_graph->GetAllSubgraphs()) {
  //   auto sub_dag = FromGEGraph(subgraph);
  //   dag->AddSubDAG(sub_dag);
  // }
}
```

**关于 STREAMACTIVE/STREAMSWITCH/STREAMMERGE**：
- 这些是 GE 控制流节点（见 dynamic_shape_partition.cc:41）
- MVP 阶段忽略，由 GE 内部流分配机制处理
- Phase 2 需实现 DFS 控制流模型才能正确处理

---

### 4. 控制边处理

**回复**:

**源码验证**：
GE 确实大量使用控制边（gnode.h:47-51）：
```cpp
std::vector<GNodePtr> GetInControlNodes() const;
std::vector<GNodePtr> GetOutControlNodes() const;
```

**影响分析**：
忽略控制边会导致：
1. 流依赖关系丢失
2. 无法正确判断节点并发可行性
3. Send/Recv 同步节点插入依赖控制边信息

**解决方案**：

**MVP 策略**：在 DAGNode 中增加控制依赖信息
```cpp
class DAGNode {
  // 数据边（现有设计）
  std::vector<std::weak_ptr<DAGEdge>> in_edges_;
  std::vector<std::weak_ptr<DAGEdge>> out_edges_;

  // 控制边（新增）
  std::vector<std::weak_ptr<DAGNode>> in_control_nodes_;
  std::vector<std::weak_ptr<DAGNode>> out_control_nodes_;
};
```

**Adapter 层转换补充**：
```cpp
void DAGAdapter::ConvertControlEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  for (const auto& gnode : ge_graph->GetDirectNode()) {
    auto dag_node = dag.FindNode(gnode.GetName());
    for (const auto& ctrl_in : gnode.GetInControlNodes()) {
      auto src_node = dag.FindNode(ctrl_in->GetName());
      dag_node->AddControlDependency(src_node);
    }
  }
}
```

---

### 5. Attached Stream ID 处理

**回复**:

**源码验证**（op_desc.h:256-260）：
```cpp
void SetAttachedStreamId(const int64_t stream_id);  // 单附属流（已废弃）
int64_t GetAttachedStreamId() const;
void SetAttachedStreamIds(const std::vector<int64_t> &stream_ids);  // 多附属流
std::vector<int64_t> GetAttachedStreamIds() const;
bool HasValidAttachedStreamId() const;
```

**MVP 策略**：
- Attached Stream 不纳入 MVP 范围
- `RefreshStreamIdsToGE` 仅设置主 stream ID
- Attached Stream 由 GE 后续 Pass（AssignAttachedNotifyPass/AssignAttachedEventPass）处理

**Phase 2 扩展建议**：
```cpp
class DAGNode {
  int64_t stream_id_;                    // 主流
  std::vector<int64_t> attached_stream_ids_;  // 附属流
};
```

---

### 6. USER_STREAM_LABEL 属性处理

**回复**:

**源码验证**（graph_utils.cc:84 和 engine_partitioner.cc:831）：
```cpp
// USER_STREAM_LABEL 是用户预设的流分组标签
const std::vector<std::string> kNecessaryStrAttrWhitelist = {
    public_attr::USER_STREAM_LABEL, ...
};
```

**处理策略**：

| 场景 | 策略 |
|------|------|
| 节点已有 USER_STREAM_LABEL | **尊重用户预设**，不覆盖 |
| CustomPass 想修改 | 提供 override 选项，显式确认 |

**实现建议**：
```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, int32_t max_streams) {
  for (auto& node : graph.GetAllNodes()) {
    // 检查用户预设
    if (node->HasUserStreamLabel()) {
      // 保持用户预设，不做修改
      continue;
    }
    // 执行自定义分配
    ...
  }
}
```

---

## 三、接口设计疑问回复

### 7. GetOutDataNodesAndPortIndexs 返回类型

**回复**:

**源码签名**（gnode.h:49）：
```cpp
std::vector<std::pair<GNodePtr, int32_t>> GetOutDataNodesAndPortIndexs(const int32_t index) const;
```

**文档代码修正**：
```cpp
// 正确写法
for (const auto& dst_pair : dst_pairs) {
  auto dst_gnode = dst_pair.first;  // GNodePtr (shared_ptr)
  int32_t dst_port = dst_pair.second;

  // dst_gnode 可能为 nullptr，需要校验
  if (dst_gnode == nullptr) {
    continue;
  }
  ge::AscendString dst_name;
  (void)dst_gnode->GetName(dst_name);  // 使用 -> 而非 .GetName()
  ...
}
```

---

### 8. FindNodeByName 性能考量

**回复**:

**性能分析**：
- `FindNodeByName` 基于 unordered_map 实现，实际为 O(1)
- 对于大规模图（700+ 节点），单次查找开销可控

**优化建议**（可选）：
```cpp
// 在 FromGEGraph 时建立缓存
struct DAGNodeCache {
  std::shared_ptr<DAGNode> dag_node;
  GNodePtr gnode;  // 缓存原始 GNode
};

class DAGGraph {
  std::unordered_map<std::string, DAGNodeCache> node_cache_;
};
```

**权衡**：
- MVP 阶段使用 `FindNodeByName` 简单可靠
- 缓存方案增加生命周期管理复杂度
- Phase 2 可评估是否需要优化

---

### 9. 状态码类型不一致

**回复**:

**源码分析**：
GE 使用两种状态码类型：
- `ge::graphStatus`：图操作返回（GRAPH_SUCCESS = 0）
- `ge::Status`：通用状态返回（SUCCESS = 0）

**Adapter 层转换**：
```cpp
ge::Status DAGAdapter::RefreshStreamIdsToGE(...) {
  graphStatus ret = context.SetStreamId(*gnode, stream_id);
  if (ret != GRAPH_SUCCESS) {
    return ge::FAILED;  // 转换为 ge::Status
  }
  return ge::SUCCESS;
}
```

**建议**：在 Adapter 层定义统一转换函数
```cpp
inline ge::Status ToGeStatus(graphStatus status) {
  return (status == GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
}
```

---

## 四、实现细节疑问回复

### 10. NodeCost 数据来源

**回复**:

**Phase 2 扩展方案**：

| 数据项 | 来源 | 获取方式 |
|--------|------|---------|
| compute_cycles | TBE 算子信息 | `AttrUtils::GetInt(op_desc, "compute_cycles", value)` |
| memory_usage | 内存分析 Pass | 内存规划结果 |
| bandwidth_usage | 数据搬运分析 | 拷贝算子信息 |
| execution_time | TBE 性能模型 | TBE 接口调用 |

**GE 属性获取示例**：
```cpp
// 从 GE OpDesc 获取成本属性
NodeCost cost;
int64_t compute_cycles;
if (AttrUtils::GetInt(gnode.GetOpDesc(), "compute_cycles", compute_cycles)) {
  cost.compute_cycles = static_cast<size_t>(compute_cycles);
}
```

---

### 11. 边添加时的节点有效性校验

**回复**:

**AddEdge 实现建议**：
```cpp
graphStatus DAGGraph::AddEdge(std::shared_ptr<DAGNode> src, int32_t src_port,
                               std::shared_ptr<DAGNode> dst, int32_t dst_port) {
  // 校验节点有效性
  if (src == nullptr || dst == nullptr) {
    return graphStatus::INVALID_NODE;
  }

  // 校验节点存在于图中
  if (FindNode(src->GetName()) == nullptr || FindNode(dst->GetName()) == nullptr) {
    return graphStatus::NODE_NOT_FOUND;
  }

  // 创建边并添加
  auto edge = std::make_shared<DAGEdge>(src, src_port, dst, dst_port);
  edges_.push_back(edge);
  src->AddOutputEdge(edge);
  dst->AddInputEdge(edge);

  return graphStatus::SUCCESS;
}
```

---

### 12. ByTopological 算法的并发正确性

**回复**:

**算法分析**：

当前设计（简单轮询）存在问题：
- 不考虑数据依赖边
- 两个有依赖的节点可能被分配到同一 stream
- 无依赖节点也可能被分配到同一 stream

**正确性分析**：

| 场景 | 当前算法 | 正确性 |
|------|---------|--------|
| 有依赖节点 → 同一 stream | 可能 | **错误**：违反依赖顺序 |
| 有依赖节点 → 不同 stream | 可能 | **正确**：GE 自动插入 Send/Recv |
| 无依赖节点 → 同一 stream | 可能 | **正确**：可并发执行 |

**MVP 修正建议**：
```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, int32_t max_streams) {
  auto all_nodes = graph.GetAllNodes();

  // 收集已有 stream 的前驱节点信息
  std::unordered_map<int64_t, std::set<int64_t>> stream_dependencies;

  for (auto& node : all_nodes) {
    if (IsDataOrOutputNode(node)) {
      node->SetStreamId(0);
      continue;
    }

    // 获取输入节点的 stream 信息
    auto input_nodes = node->GetInputNodes();
    int64_t min_stream = 1;

    // 确保不与依赖节点在同一 stream（简化处理）
    for (auto& input : input_nodes) {
      int64_t input_stream = input->GetStreamId();
      if (input_stream > 0 && input_stream == min_stream) {
        min_stream = (min_stream % max_streams) + 1;
      }
    }

    node->SetStreamId(min_stream);
  }
}
```

---

## 五、与 GE 现有机制的关系疑问回复

### 13. CustomPass 执行时机

**回复**:

**执行时机分析**（pass_analysis.md:247）：

```cpp
enum class CustomPassStage {
  kBeforeInferShape = 0,
  kAfterInferShape = 1,
  kAfterAssignLogicStream = 2,  // MiniDAG 选择的位置
  kAfterBuiltinFusionPass = 3,
  kAfterOriginGraphOptimize = 4,
};
```

**kAfterAssignLogicStream 阶段特性**：
- GE 内置流分配已完成
- CustomPass 可覆盖或调整 stream ID
- 后续 Pass 可能优化（ineffective multi stream 检测等）

**注意事项**：
- `ge.hcomParallel` 等选项在 GE 内置流分配时已生效
- CustomPass 可通过 `GetStreamId` 读取当前分配结果
- CustomPass 修改后，后续优化 Pass 可能合并无效 stream

---

### 14. Send/Recv 节点插入机制

**回复**:

**GE 机制验证**（dag_stream_allocator.cc:38-39）：
```cpp
const char *const kSend = "SendTo";
const char *const kRecv = "RecvFrom";
```

GE 通过 `ATTR_NAME_EVENT_MULTIPLEXING` 属性记录同步信息：
```cpp
// 节点间同步依赖存储格式
// "SendTo;node_name;event_id" 或 "RecvFrom;node_name;event_id"
```

**关键结论**：
- **MiniDAG 只设置 stream ID，GE 框架自动插入 Send/Recv**
- DagStreamAllocator.cc 中有完整的同步节点插入逻辑
- CustomPass 在 `kAfterAssignLogicStream` 阶段执行，GE 后续会处理同步

**依赖确认**：
- 设置 stream ID → GE 检测跨流依赖 → 自动插入 Send/Recv
- MiniDAG MVP 设计正确，依赖 GE 框架处理同步

---

### 15. HCCL 节点特殊处理

**回复**:

**HCCL 识别机制**（stream_utils.cc:187-191）：
```cpp
bool StreamUtils::IsHcclOp(const ge::OpDesc *const op_desc) {
  const auto &lib_name = op_desc->GetOpKernelLibName();
  if (lib_name == ge::kEngineNameHccl) {
    return true;
  }
  ...
}
```

**HCCL 特殊处理需求**：

| 特性 | 原因 | 处理方式 |
|------|------|---------|
| 独立 stream 分配 | 通信语义需要同步 | HCCL 节点固定同一 stream 或特殊分配 |
| `ge.hcomParallel` 影响 | 并行通信优化 | 由 GE 内置逻辑处理 |

**MiniDAG 处理建议**：
```cpp
void DagStreamAllocator::ByTopological(DAGGraph& graph, int32_t max_streams) {
  for (auto& node : graph.GetAllNodes()) {
    // 识别 HCCL 类型节点
    if (node->GetType().find("Hcom") != std::string::npos ||
        node->GetType() == "AllReduce" ||
        node->GetType() == "HcomSend") {
      // HCCL 节点特殊处理：保持原有 stream 或分配专用 stream
      // MVP: 跳过，由 GE 内置机制处理
      continue;
    }

    // 普通节点流分配
    ...
  }
}
```

**Phase 2 扩展**：
- 提供 `DagStreamAllocator::ForHccl` 专用策略
- 支持 `ge.hcomParallel` 配置感知

---

## 六、设计更新建议总结

根据审核疑问，建议对设计文档进行以下更新：

### P0 紧急更新（功能正确性）

| 更新项 | 修改内容 |
|--------|---------|
| 子图处理范围 | 明确 MVP 仅处理 `GetDirectNode()`，不递归子图 |
| 控制边存储 | DAGNode 增加 `in_control_nodes_` 和 `out_control_nodes_` |
| HCCL 识别 | DagStreamAllocator 增加 HCCL 类型检测，跳过特殊处理 |
| GetOutDataNodesAndPortIndexs | 修正文档代码，使用 `->` 而非 `.`，增加 nullptr 校验 |

### P1 功能完善

| 更新项 | 修改内容 |
|--------|---------|
| USER_STREAM_LABEL | 增加用户预设检查，尊重用户配置 |
| Attached Stream | 明确 MVP 不处理，Phase 2 扩展路径 |
| Send/Recv 依赖说明 | 补充 GE 自动处理机制说明 |

### P2 优化建议

| 更新项 | 修改内容 |
|--------|---------|
| 状态码转换 | Adapter 层定义统一转换函数 |
| 边有效性校验 | AddEdge 增加 null 和存在性校验 |
| 性能优化 | 评估 node 缓存必要性 |

### P3 后续扩展

| 更新项 | Phase 2 规划 |
|--------|-------------|
| NodeCost 数据来源 | TBE 性能模型集成 |
| 流分配算法改进 | 基于依赖关系的正确分配算法 |
| CustomPass 时机 | 评估其他 Stage 的适用场景 |

---

## 七、附录：源码引用索引

| 疑问编号 | 源码文件 | 关键行号 |
|----------|---------|---------|
| 1 | compute_graph.h | 67-86 |
| 2 | register_custom_pass.h | 109 |
| 2 | graph.h | 172 |
| 7 | gnode.h | 49 |
| 4 | gnode.h | 47-51 |
| 5 | op_desc.h | 256-260 |
| 6 | graph_utils.cc | 84 |
| 15 | stream_utils.cc | 187-191 |
| 14 | dag_stream_allocator.cc | 38-39 |
| 13 | pass_analysis.md | 247 |
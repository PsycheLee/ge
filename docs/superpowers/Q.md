# MiniDAG 设计方案审核疑问

**审核日期**: 2026-04-20
**方案文档**: docs/superpowers/specs/2026-04-17-minidag-design.md

---

## 一、架构设计疑问

### 1. GetAllNodes() 拓扑序保证问题
**文档声称**：`GetAllNodes()` 返回已按拓扑序排列的节点（FromGEGraph 时直接设置 topo_id）

**疑问**：从 `graph.h:122` 看，`GetAllNodes()` 的注释没有明确说明返回顺序。需验证：
- 对于有 Switch/Merge 等控制流的图，拓扑序是否稳定？
- 子图内的节点，`GetAllNodes()` 是否包含？
- `GetDirectNodes()` vs `GetAllNodes()` 的实际差异？

### 2. ConstGraphPtr 与 StreamPassContext.SetStreamId() 签名匹配
**文档设计**：
```cpp
static ge::Status RefreshStreamIdsToGE(
    const DAGGraph& dag,
    const ge::ConstGraphPtr& ge_graph,  // ConstGraphPtr
    ge::StreamPassContext& context);
```

**源码签名**（register_custom_pass.h:109）：
```cpp
graphStatus SetStreamId(const GNode &node, int64_t stream_id);
```

**疑问**：`SetStreamId` 接收的是 `const GNode&`，而 `FindNodeByName` 返回的是 `GNodePtr`（shared_ptr）。能否直接传递？还是需要额外的转换？

---

## 二、边界场景疑问

### 3. 子图（PartitionedCall/Case）处理
**文档未提及**，但测试用例（test_stream_allocator.cc:1439-1466）显示子图流分配有复杂逻辑：
- 子图内是否需要独立的流分配？
- 子图节点在 DAGGraph 中如何表示？
- 子图的 `STREAMACTIVE` 等控制节点如何处理？

### 4. 控制边处理
**文档声称**：`DAGEdge 仅存储数据边（控制边不参与流分配）`

**疑问**：测试用例显示 `Ctrl()->NODE()` 和 `GetInControlNodes()` 被大量使用。控制边对于 Send/Recv 同步节点插入至关重要。忽略控制边会导致：
- 流依赖关系丢失
- 无法正确判断哪些节点可以并发

### 5. Attached Stream ID 处理
**文档未提及**，但测试用例（test_stream_allocator.cc:1802-1867）显示：
- `GetAttachedStreamIds()` 返回 vector，而非单个 stream
- `ATTR_NAME_ATTACHED_STREAM_INFO_LIST` 属性携带复杂配置

**疑问**：MiniDAG 是否需要支持 Attached Stream？如果用户 CustomPass 修改了主 stream，Attached Stream 如何联动？

### 6. USER_STREAM_LABEL 属性处理
**测试用例显示**（test_stream_allocator.cc:1326-1383）：用户可通过 `USER_STREAM_LABEL` 属性预设 stream group。

**疑问**：如果节点已有 `USER_STREAM_LABEL`，CustomPass 的流分配是否应尊重？还是可覆盖？

---

## 三、接口设计疑问

### 7. GetOutDataNodesAndPortIndexs 返回类型
**文档代码**：
```cpp
for (const auto& [dst_gnode, dst_port] : dst_pairs) {
```

**源码签名**（gnode.h:49）：
```cpp
std::vector<std::pair<GNodePtr, int32_t>> GetOutDataNodesAndPortIndexs(const int32_t index) const;
```

**疑问**：`dst_pairs` 的元素是 `pair<GNodePtr, int32_t>`，其中 `dst_gnode` 是 `shared_ptr<GNode>`（可能为 nullptr）。文档代码假设其为裸指针，需要修正。

### 8. FindNodeByName 性能考量
**文档选择**：不缓存 GNode，每次 RefreshStreamIdsToGE 调用 FindNodeByName

**疑问**：对于大规模图（测试用例有 700+ Relu 节点），每次查找 O(n) 是否影响性能？建议：
- 考虑在 FromGEGraph 时建立 name → DAGNode 的映射
- 或在 Refresh 时利用 DAGNode 到 GNode 的反向映射

### 9. 状态码类型不一致
**文档**：minidag 定义独立 `graphStatus` enum

**源码**：GE 使用 `ge::Status` 和 `ge::graphStatus` 两种类型

**疑问**：Adapter 层如何处理类型转换？`RefreshStreamIdsToGE` 返回 `ge::Status` 但调用 `context.SetStreamId` 返回 `graphStatus`。

---

## 四、实现细节疑问

### 10. NodeCost 数据来源
**文档**：预留接口，MVP 不填充

**疑问**：后续填充时，成本数据从何获取？
- GE 是否有 `compute_cycles` 等属性？
- 是否需要集成 TBE 的性能估算模型？

### 11. 边添加时的节点有效性校验
**文档代码**：
```cpp
(void)dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
```

**疑问**：如果 `dst_node == nullptr`（源码可能出现），AddEdge 如何处理？是否会抛异常或返回错误码？

### 12. ByTopological 算法的并发正确性
**文档算法**：简单轮询分配 1, 2, ..., max_streams

**疑问**：
- 是否考虑实际的数据依赖边？
- 两个无依赖关系的节点可能被分配到同一 stream，这是否正确？
- 如果依赖边存在，但节点被分配到同一 stream，是否需要插入 Send/Recv？

---

## 五、与 GE 现有机制的关系疑问

### 13. CustomPass 执行时机
**文档选择**：`kAfterAssignLogicStream` 阶段

**疑问**：
- GE 内置流分配是否已完成？
- CustomPass 的结果是否会被后续 Pass（如 ineffective multi stream 优化）覆盖？
- 测试用例显示 `ge.hcomParallel` 等选项影响流分配，CustomPass 是否能感知？

### 14. Send/Recv 节点插入机制
**测试用例显示**：跨流节点间 GE 会自动插入 Send/Recv 同步节点

**疑问**：MiniDAG 只设置 stream ID，不插入同步节点。是否依赖 GE 后续处理？如果 GE 不自动处理，可能导致执行顺序错误。

### 15. HCCL 节点特殊处理
**测试用例显示**：HCCL 节点有独立的流分配逻辑（`ge.hcomParallel` 选项）

**疑问**：MiniDAG 是否需要识别 HCCL 类型并特殊处理？否则可能破坏 HCCL 的通信语义。

---

## 六、关键疑问优先级

| 优先级 | 疑问编号 | 简要说明 |
|--------|----------|----------|
| **P0** | 3 | 子图处理直接影响功能正确性 |
| **P0** | 4 | 控制边忽略可能导致依赖关系丢失 |
| **P0** | 15 | HCCL 特殊处理影响通信语义 |
| **P1** | 5 | Attached Stream 影响复杂模型流分配 |
| **P1** | 6 | USER_STREAM_LABEL 与 CustomPass 的交互 |
| **P1** | 14 | Send/Recv 插入机制依赖 |
| **P2** | 1,2,7,8,9,11 | 接口细节，可在实现时解决 |
| **P3** | 10,12,13 | 后续优化或扩展考虑 |

---

## 七、建议的澄清方向

1. **子图处理策略**：明确 MiniDAG 是处理根图还是包含子图，以及子图节点的表示方式

2. **控制边处理**：考虑在 DAGEdge 中增加控制边类型，或在 DAGNode 中增加控制依赖信息

3. **HCCL 识别**：在 FromGEGraph 时识别 HCCL 类型节点，并在 DagStreamAllocator 中提供特殊处理接口

4. **Attached Stream 支持**：明确 MVP 是否支持，以及后续扩展路径

5. **Send/Recv 依赖说明**：明确 GE 的自动处理机制，或提供手动同步节点插入接口
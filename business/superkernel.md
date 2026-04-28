# SuperKernel Pass 业务流程文档

## 一、整体功能概述

SuperKernel Pass 是一个图优化Pass，用于将标记了相同 `_super_kernel_scope` 属性的算子融合成一个 SuperKernel 节点。通过融合算子，可以减少算子之间的同步开销（Send/Recv事件），提高执行效率。

### 核心特性
1. **算子融合**：将同一 scope 内的多个算子融合为一个 SuperKernel 节点
2. **事件优化**：减少跨流同步的 Send/Recv 事件数量
3. **自动拆分**：当 scope 内存在不支持融合的算子时，自动拆分成多个子 scope
4. **CMO 支持**：处理 CMO（计算与内存操作）场景下的融合

---

## 二、主要数据结构

### 2.1 节点信息结构

```cpp
// 输入节点信息
struct InputNodeInfo {
  std::string node_name;
  NodePtr cur_node;
  size_t out_data_anchor_id;  // 输入节点的输出anchor id
  size_t in_data_anchor_id;   // 本节点的输入anchor id
};

// 输出节点信息
struct OutputNodeInfo {
  std::string node_name;
  NodePtr cur_node;
  size_t in_data_anchor_id;   // 输出节点输入anchor id
  size_t out_data_anchor_id;  // 本节点的输出anchor id
};

// 事件节点信息（Send/Recv节点）
struct EventNodeInfo {
  NodePtr src_node;
  std::string src_node_name;
  NodePtr send_node;
  std::string send_node_name;
  NodePtr dst_node;
  std::string dst_node_name;
  NodePtr rcv_node;
  std::string rcv_node_name;
  uint32_t event_id;
  int64_t send_stream_id;
  int64_t rcv_stream_id;
};

// 节点IO信息
struct NodeIoInfo {
  std::string node_name;
  NodePtr cur_node;
  std::vector<InputNodeInfo> input_nodes_info;
  std::vector<std::vector<OutputNodeInfo>> output_nodes_info;
  std::vector<EventNodeInfo> send_nodes_info;
  std::vector<EventNodeInfo> rcv_nodes_info;
};
```

### 2.2 核心类

| 类名 | 职责 |
|------|------|
| `SuperKernelPass` | Pass入口，负责整体流程控制 |
| `SuperKernelScope` | 处理单个scope的融合逻辑 |

---

## 三、整体业务流程

```mermaid
flowchart TD
    Start([SuperKernelPass::Run 开始]) --> CheckGraph{是否为静态图?}
    CheckGraph -->|否| EndPass([直接返回])
    CheckGraph -->|是| CollectNodes[遍历所有节点<br/>收集标记节点信息]
    CollectNodes --> CheckSupport[检查是否支持融合]
    CheckSupport --> SelectFusion[SelectFusionScope<br/>选择可融合scope]
    SelectFusion --> CheckEmpty{是否有可融合scope?}
    CheckEmpty -->|否| EndPass
    CheckEmpty -->|是| MergeLoop[遍历每个可融合scope]
    MergeLoop --> InitScope[SuperKernelScope::Init<br/>初始化scope]
    InitScope --> MergeToSubgraph[MergeSuperKernelsToSubgraph<br/>融合为子图]
    MergeToSubgraph --> NextScope{还有scope?}
    NextScope -->|是| MergeLoop
    NextScope -->|否| RefreshTopo[RefreshAllNodesTopoId<br/>刷新拓扑ID]
    RefreshTopo --> EndPass([返回SUCCESS])
```

---

## 四、详细流程说明

### 4.1 节点收集与过滤 (`SuperKernelPass::Run`)

```mermaid
flowchart TD
    Start([开始遍历节点]) --> GetStreamId[获取节点stream_id]
    GetStreamId --> AddToOrderedMap[添加到ori_stream_ordered_nodes_]
    AddToOrderedMap --> IsSendRcv{是Send/Recv节点?}
    IsSendRcv -->|是| AddSendRcv[添加到send_rcv_nodes]
    IsSendRcv -->|否| GetScope[获取_super_kernel_scope属性]
    GetScope --> HasScope{有scope属性?}
    HasScope -->|否| NextNode
    HasScope -->|是| GetSupport[获取supportSuperKernel属性]
    GetSupport --> ParseOptions[解析super_kernel_options]
    ParseOptions --> CheckHcom[检查是否为HCCL算子]
    CheckHcom --> CanFusion{能融合?<br/>support=1 或 HCCL支持}
    CanFusion -->|否| DelAttr[删除_super_kernel_scope属性]
    DelAttr --> AddDeleteId[添加到ori_super_nodes_delete_id_]
    AddDeleteId --> NextNode
    CanFusion -->|是| AddToSuper[添加到ori_super_nodes_]
    AddToSuper --> NextNode
    NextNode --> NextLoop{还有节点?}
    NextLoop -->|是| Start
```

**关键判断逻辑**：
- `supportSuperKernel = 1` → 支持融合
- 算子带有 `_hccl=true` 属性 → 支持融合（HCCL算子）
- 否则 → 不支持融合，删除属性

### 4.2 选择融合范围 (`SuperKernelPass::SelectFusionScope`)

```mermaid
flowchart TD
    Start([SelectFusionScope 开始]) --> LoopScope[遍历每个scope]
    LoopScope --> LoopStream[遍历每个stream]
    LoopStream --> GetDeleteIds[获取ori_super_nodes_delete_id_]
    GetDeleteIds --> AddToCutIds[添加到scope_cut_id]
    AddToCutIds --> VerifySeq[验证执行序列连续性]
    VerifySeq --> VerifyNode[验证begin到end之间的节点]
    VerifyNode --> IgnoreNode{是忽略节点?<br/>Send/Recv/DATA/VARIABLE等}
    IgnoreNode -->|是| NextVerify
    IgnoreNode -->|否| GetNodeScope[获取节点的scope]
    GetNodeScope --> GetNodeSupport[获取节点的support]
    GetNodeSupport --> CheckMatch{scope匹配且支持?}
    CheckMatch -->|否| GetOptions[获取scope_check_val]
    GetOptions --> CheckBypass{check_val=bypass?}
    CheckBypass -->|是| WarnLog[记录WARNING日志]
    CheckBypass -->|否| AddToCutIds2[添加到scope_cut_id]
    AddToCutIds2 --> CheckAbort{check_val=abort?}
    CheckAbort -->|是| Abort[抛出异常]
    CheckAbort -->|否| AddNoFusion[添加到no_fusion_scope]
    CheckMatch -->|是| NextVerify
    NextVerify --> NextVerifyLoop{还有节点?}
    NextVerifyLoop -->|是| VerifyNode
    NextVerifyLoop -->|否| NextStream
    NextStream --> NextStreamLoop{还有stream?}
    NextStreamLoop -->|是| LoopStream
    NextStreamLoop -->|否| CheckCutIds{scope_cut_id非空?}
    CheckCutIds -->|是| AddNoFusion
    CheckCutIds -->|否| NextScopeLoop
    AddNoFusion --> NextScopeLoop{还有scope?}
    NextScopeLoop -->|是| LoopScope
    NextScopeLoop -->|否| AutoSplit[AutomaticSplitScope]
    AutoSplit --> EraseNoFusion[删除no_fusion_scope]
    EraseNoFusion --> End([返回SUCCESS])
```

**strict-scope-check 选项**：
- `bypass`：跳过不匹配的节点，仅记录日志
- `abort`：遇到不匹配节点直接报错
- 空：自动拆分

### 4.3 自动拆分 (`SuperKernelPass::AutomaticSplitScope`)

```mermaid
flowchart TD
    Start([AutomaticSplitScope 开始]) --> LoopScope[遍历no_fusion_scope]
    LoopScope --> GetCutIds[获取scope_cut_id]
    GetCutIds --> CheckExist{cut_id存在且非空?}
    CheckExist -->|否| NextScope
    CheckExist -->|是| GetSubNodes[获取super_nodes_]
    GetSubNodes --> AddBoundary[在cut_id首尾添加边界节点]
    AddBoundary --> SortIds[排序cut_id]
    SortIds --> LoopPairs[遍历cut_id对]
    LoopPairs --> BeginEnd[获取begin_id和end_id]
    BeginEnd --> NewScopeName[生成新scope名称<br/>scope_split_{begin}_{end}]
    NewScopeName --> LoopNode[遍历子节点]
    LoopNode --> CheckId{节点ID在范围内?}
    CheckId -->|否| NextNode
    CheckId -->|是| SetNewScope[设置新scope属性]
    SetNewScope --> AddToNewSuper[添加到ori_super_nodes_]
    AddToNewSuper --> NextNode
    NextNode --> NextNodeLoop{还有节点?}
    NextNodeLoop -->|是| LoopNode
    NextNodeLoop -->|否| NextPairLoop{还有对?}
    NextPairLoop -->|是| LoopPairs
    NextPairLoop -->|否| NextScope
    NextScope --> NextScopeLoop{还有scope?}
    NextScopeLoop -->|是| LoopScope
    NextScopeLoop -->|否| End([返回SUCCESS])
```

**拆分示例**：
```
原始scope节点拓扑ID: 1, 2, 5, 6, 8, 10, 3, 4, 7, 9
断开点: 5(x), 4(x), 8(x)
拆分结果:
  - scope_split_0_3: 节点1, 2, 3
  - scope_split_4_7: 节点6, 7
  - scope_split_8_11: 节点10, 9
```

### 4.4 SuperKernelScope 初始化 (`SuperKernelScope::Init`)

```mermaid
flowchart TD
    Start([Init 开始]) --> InitMembers[初始化成员变量]
    InitMembers --> GetOriginGraph[获取origin_graph_]
    GetOriginGraph --> CollectAllNodes[遍历所有节点]
    CollectAllNodes --> AddToStreamMap[添加到stream_ordered_nodes_]
    AddToStreamMap --> CheckScopeMatch{scope匹配?}
    CheckScopeMatch -->|是| AddToSuper[添加到super_nodes_id_]
    CheckScopeMatch -->|否| IsSendRcv{是Send/Recv?}
    IsSendRcv -->|是| AddSendRcv[添加到send_rcv_nodes]
    IsSendRcv -->|否| IsSuperKernel{是SuperKernel?}
    IsSuperKernel -->|是| GetSubGraph[获取子图]
    GetSubGraph --> CollectSubNodes[收集子图内Send/Recv]
    IsSuperKernel -->|否| NextNode
    AddSendRcv --> NextNode
    AddToSuper --> NextNode
    CollectSubNodes --> NextNode
    NextNode --> NextNodeLoop{还有节点?}
    NextNodeLoop -->|是| CollectAllNodes
    NextNodeLoop -->|否| SelectSkStream[SelectSkStreamId]
    SelectSkStream --> UpdateSendRcv[UpdateWholeSendRcvMap]
    UpdateSendRcv --> End([返回SUCCESS])
```

#### 4.4.1 选择流ID (`SelectSkStreamId`)

```mermaid
flowchart TD
    Start([SelectSkStreamId 开始]) --> SetDefault[设置默认流ID<br/>使用第一个超级节点的stream_id]
    SetDefault --> CheckHcom{首节点是HCCL?}
    CheckHcom -->|否| End
    CheckHcom -->|是| FindNonHcom[查找非HCCL流]
    FindNonHcom --> CheckFound{找到非HCCL流?}
    CheckFound -->|是| SetNewStream[设置新流ID]
    CheckFound -->|否| KeepDefault
    SetNewStream --> End
    KeepDefault --> End
```

#### 4.4.2 更新Send/Recv映射 (`UpdateWholeSendRcvMap`)

```mermaid
flowchart TD
    Start([UpdateWholeSendRcvMap 开始]) --> LoopNodes[遍历send_rcv_nodes]
    LoopNodes --> IsSend{是Send节点?}
    IsSend -->|是| RecordSend[RecordSendInfo<br/>记录发送信息]
    IsSend -->|否| RecordRcv[RecordRcvInfo<br/>记录接收信息]
    RecordSend --> NextNode
    RecordRcv --> NextNode
    NextNode --> NextNodeLoop{还有节点?}
    NextNodeLoop -->|是| LoopNodes
    NextNodeLoop -->|否| UpdateSendMap[更新send_nodes_map_]
    UpdateSendMap --> UpdateRcvMap[更新rcv_nodes_map_]
    UpdateRcvMap --> End([返回SUCCESS])
```

### 4.5 融合为子图 (`SuperKernelScope::MergeSuperKernelsToSubgraph`)

```mermaid
flowchart TD
    Start([MergeSuperKernelsToSubgraph 开始]) --> GetIoInfo[GetSuperNodesIoInfo]
    GetIoInfo --> GetLinkInfo[GetSkNodeLinkInfo]
    GetLinkInfo --> ConstructNode[ConstructSkNode<br/>构造SuperKernel节点]
    ConstructNode --> ConstructGraph[ConstructSubgraph<br/>构造子图]
    ConstructGraph --> UnlinkNodes[UnlinkSkNodes<br/>断边并生成子图内节点]
    UnlinkNodes --> LinkInput[LinkSkInputNode<br/>连接父节点输入]
    LinkInput --> ConstructOutput[ConstructInnerOutputNode<br/>构造内部输出节点]
    ConstructOutput --> LinkOutput[LinkSkOutputNode<br/>连接父节点输出]
    LinkOutput --> LinkInner[LinkInnerNodes<br/>连接内部节点]
    LinkInner --> LinkEvent[LinkEventNode<br/>连接事件节点]
    LinkEvent --> SetExtAttr[设置_sk_sub_graph扩展属性]
    SetExtAttr --> End([返回SUCCESS])
```

#### 4.5.1 获取IO信息 (`GetSuperNodesIoInfo`)

```mermaid
flowchart TD
    Start([GetSuperNodesIoInfo 开始]) --> LoopSuper[遍历super_nodes_]
    LoopSuper --> CreateIoInfo[创建NodeIoInfo]
    CreateIoInfo --> LoopInput[遍历输入anchor]
    LoopInput --> CheckPeer{有peer?}
    CheckPeer -->|否| NextInput
    CheckPeer -->|是| RecordInput[记录InputNodeInfo]
    RecordInput --> NextInput
    NextInput --> NextInputLoop{还有输入?}
    NextInputLoop -->|是| LoopInput
    NextInputLoop -->|否| LoopOutput[遍历输出anchor]
    LoopOutput --> LoopPeer[遍历peer anchor]
    LoopPeer --> CheckPeer2{有peer?}
    CheckPeer2 -->|否| NextPeer
    CheckPeer2 -->|是| RecordOutput[记录OutputNodeInfo]
    RecordOutput --> NextPeer
    NextPeer --> NextPeerLoop{还有peer?}
    NextPeerLoop -->|是| LoopPeer
    NextPeerLoop -->|否| NextOutputLoop{还有输出?}
    NextOutputLoop -->|是| LoopOutput
    NextOutputLoop -->|否| GetEvent[GetSuperNodesEventInfo]
    GetEvent --> AddToMap[添加到super_nodes_info_]
    AddToMap --> NextSuper
    NextSuper --> NextSuperLoop{还有超级节点?}
    NextSuperLoop -->|是| LoopSuper
    NextSuperLoop -->|否| GetBoundary[GetSkBoundaryEventInfo]
    GetBoundary --> End([返回SUCCESS])
```

#### 4.5.2 获取边界事件信息 (`GetSkBoundaryEventInfo`)

```mermaid
flowchart TD
    Start([GetSkBoundaryEventInfo 开始]) --> LoopStream[遍历非主stream]
    LoopStream --> GetStreamIds[获取stream_sub_nodes_id]
    GetStreamIds --> FindBeginEnd[找到begin和end位置]
    FindBeginEnd --> FindTopSrc[向前查找非Send/Recv的源节点]
    FindTopSrc --> FindTopDst[向后查找非Send/Recv的目的节点]
    FindTopDst --> CheckTop{都找到?}
    CheckTop -->|是| AddTopEvent[添加顶部事件信息]
    CheckTop -->|否| FindBottom[查找底部事件]
    AddTopEvent --> FindBottom[查找底部事件]
    FindBottom --> FindBottomSrc[向前查找非Send/Recv的源节点]
    FindBottomSrc --> FindBottomDst[向后查找非Send/Recv的目的节点]
    FindBottomDst --> CheckBottom{都找到?}
    CheckBottom -->|是| AddBottomEvent[添加底部事件信息]
    CheckBottom -->|否| NextStream
    AddBottomEvent --> NextStream
    NextStream --> NextStreamLoop{还有stream?}
    NextStreamLoop -->|是| LoopStream
    NextStreamLoop -->|否| End([返回SUCCESS])
```

#### 4.5.3 断边处理 (`UnlinkSkNodes`)

```mermaid
flowchart TD
    Start([UnlinkSkNodes 开始]) --> LoopSubNode[遍历sub_nodes_]
    LoopSubNode --> LoopSendInfo[遍历send_nodes_info]
    LoopSendInfo --> CheckSendNull{send/rcv为null?}
    CheckSendNull -->|是| NextSendInfo
    CheckSendNull -->|否| UnlinkSend[UnlinkSyncLink]
    UnlinkSend --> NextSendInfo
    NextSendInfo --> NextSendLoop{还有发送信息?}
    NextSendLoop -->|是| LoopSendInfo
    NextSendLoop -->|否| LoopRcvInfo[遍历rcv_nodes_info]
    LoopRcvInfo --> CheckRcvNull{send/rcv为null?}
    CheckRcvNull -->|是| NextRcvInfo
    CheckRcvNull -->|否| UnlinkRcv[UnlinkSyncLink]
    UnlinkRcv --> NextRcvInfo
    NextRcvInfo --> NextRcvLoop{还有接收信息?}
    NextRcvLoop -->|是| LoopRcvInfo
    NextRcvLoop -->|否| UnlinkAll[UnlinkAll]
    UnlinkAll --> RemoveFromOrigin[从原图移除节点]
    RemoveFromOrigin --> AddToSubGraph[添加到子图]
    AddToSubGraph --> SetAttr[设置sk_parent_node_name属性]
    SetAttr --> AddToMap[添加到newNodeMap_]
    AddToMap --> NextSubNode
    NextSubNode --> NextSubNodeLoop{还有子节点?}
    NextSubNodeLoop -->|是| LoopSubNode
    NextSubNodeLoop -->|否| End([返回SUCCESS])
```

#### 4.5.4 解链同步链接 (`UnlinkSyncLink`)

```mermaid
flowchart TD
    Start([UnlinkSyncLink 开始]) --> AddToDelete[添加到delete_event_id_set_]
    AddToDelete --> CheckSendType{是SEND类型?}
    CheckSendType -->|是| AddToReuse[添加到reuse_event_id_set_]
    CheckSendType -->|否| UnlinkSrcSend
    AddToReuse --> UnlinkSrcSend[UnlinkSrcSendLink<br/>断开src->send控制边]
    UnlinkSrcSend --> RemoveSend[移除send节点]
    RemoveSend --> UnlinkRcvDst[UnlinkRcvDstLink<br/>断开rcv->dst控制边]
    UnlinkRcvDst --> RemoveRcv[移除rcv节点]
    RemoveRcv --> GetDST[获取dst节点]
    GetDST --> LoopOutAnchor[遍历dst的输入控制anchor]
    LoopOutAnchor --> CheckOwner{owner是src?}
    CheckOwner -->|是| RemoveEdge[移除边]
    CheckOwner -->|否| NextAnchor
    RemoveEdge --> NextAnchor
    NextAnchor --> NextAnchorLoop{还有anchor?}
    NextAnchorLoop -->|是| LoopOutAnchor
    NextAnchorLoop -->|否| End([返回SUCCESS])
```

#### 4.5.5 连接事件节点 (`LinkEventNode`)

```mermaid
flowchart TD
    Start([LinkEventNode 开始]) --> RefreshList[刷新所有send/rcv列表]
    RefreshList --> LoopSubInfo[遍历super_nodes_info_]
    LoopSubInfo --> LoopSend[遍历send_nodes_info]
    LoopSend --> FindSrcNew[查找src_node的新映射]
    FindSrcNew --> CheckDstInSet{dst在super_nodes_set_?}
    CheckDstInSet -->|是| FindDstNew[查找dst_node的新映射]
    CheckDstInSet -->|否| KeepDst
    FindDstNew --> GetRealSrc[获取real_src_node]
    KeepDst --> GetRealSrc
    GetRealSrc --> CheckLastSend{是最后一个发送节点?}
    CheckLastSend -->|是| UseParent[使用super_node_]
    CheckLastSend -->|否| CheckReuse{可以复用event_id?}
    CheckReuse -->|是| GetReuseId[获取复用event_id]
    CheckReuse -->|否| CalcNewId[计算新event_id]
    UseParent --> CheckReuse
    GetReuseId --> InsertSend[InsertSrcNode2SendMem]
    CalcNewId --> InsertSend
    InsertSend --> InsertRcv[InsertRecvMem2DstNode]
    InsertRcv --> IncEventNum[增加event_num_]
    IncEventNum --> NextSendInfo
    NextSendInfo --> NextSendLoop{还有发送信息?}
    NextSendLoop -->|是| LoopSend
    NextSendLoop -->|否| LoopRcv[遍历rcv_nodes_info]
    LoopRcv --> FindDstNewR[查找dst_node的新映射]
    FindDstNewR --> CheckSrcInSet{src在super_nodes_set_?}
    CheckSrcInSet -->|是| FindSrcNewR[查找src_node的新映射]
    CheckSrcInSet -->|否| KeepSrc
    FindSrcNewR --> CheckTiling{是否tiling_stream?}
    KeepSrc --> CheckTiling
    CheckTiling --> CheckFirstRcv{是第一个接收节点?}
    CheckFirstRcv -->|是| UseParentRcv[使用super_node_]
    CheckFirstRcv -->|否| CheckReuseRcv{可以复用event_id?}
    CheckReuseRcv -->|是| GetReuseIdR[获取复用event_id]
    CheckReuseRcv -->|否| CalcNewIdR[计算新event_id]
    UseParentRcv --> CheckReuseRcv
    GetReuseIdR --> InsertSendR[InsertSrcNode2SendMem]
    CalcNewIdR --> InsertSendR
    InsertSendR --> InsertRcvR[InsertRecvMem2DstNode]
    InsertRcvR --> IncEventNumR[增加event_num_]
    IncEventNumR --> NextRcvInfo
    NextRcvInfo --> NextRcvLoop{还有接收信息?}
    NextRcvLoop -->|是| LoopRcv
    NextRcvLoop -->|否| NextSubInfoLoop{还有子节点?}
    NextSubInfoLoop -->|是| LoopSubInfo
    NextSubInfoLoop -->|否| End([返回SUCCESS])
```

**特殊判断逻辑**：

1. **最后一个发送节点**：使用 super_node_ 替代
2. **第一个接收节点**：使用 super_node_ 替代
3. **Tiling场景**：需要特殊处理 stream_id

### 4.6 刷新拓扑ID (`RefreshAllNodesTopoId`)

```mermaid
flowchart TD
    Start([RefreshAllNodesTopoId 开始]) --> InitTopoId[初始化topo_id_refresh = 0]
    InitTopoId --> LoopNodes[遍历所有节点]
    LoopNodes --> SetTopoId[设置节点id]
    SetTopoId --> CheckSuperKernel{是SuperKernel类型?}
    CheckSuperKernel -->|否| NextNode
    CheckSuperKernel -->|是| GetSubGraph[获取子图]
    GetSubGraph --> LoopSubNodes[遍历子图节点]
    LoopSubNodes --> SetSubTopoId[设置子图节点id]
    SetSubTopoId --> IncTopoId2[增加topo_id_refresh]
    IncTopoId2 --> NextSubNodeLoop{还有子节点?}
    NextSubNodeLoop -->|是| LoopSubNodes
    NextSubNodeLoop -->|否| NextNode
    NextNode --> IncTopoId[增加topo_id_refresh]
    IncTopoId --> NextNodeLoop{还有节点?}
    NextNodeLoop -->|是| LoopNodes
    NextNodeLoop -->|否| End([返回SUCCESS])
```

---

## 五、关键分支流程

### 5.1 Send/Recv 事件复用机制

```mermaid
flowchart LR
    Original[原图: A -Send-> B] --> Remove[删除Send/Recv节点]
    Remove --> NewSubgraph[新子图: A' B']
    NewSubgraph --> AddSendMem[添加SendMem/RecvMem]
    AddSendMem --> ReuseId{可复用event_id?}
    ReuseId -->|是| UseOldId[使用旧event_id]
    ReuseId -->|否| AllocNewId[分配新event_id<br/>event_begin_id_ + event_num_]
    UseOldId --> Final[最终: A -SendMem-> B]
    AllocNewId --> Final
```

**复用条件**：
- 超级内核最后一个发送节点发送到外部节点
- 超级内核第一个接收节点来自外部节点
- `reuse_event_id_set_` 非空

### 5.2 不支持融合算子的处理流程

```mermaid
flowchart TD
    Start([发现不支持融合的节点]) --> CheckOptions{check_val非空?}
    CheckOptions -->|否| DelAttr[删除_super_kernel_scope属性]
    CheckOptions -->|是| CheckType{类型?}
    CheckType -->|abort| ThrowError[抛出异常]
    CheckType -->|bypass| LogWarn[记录WARNING日志]
    DelAttr --> AddDeleteId[添加到删除列表]
    LogWarn --> AutoSplit[自动拆分scope]
    AddDeleteId --> AutoSplit
    AutoSplit --> SplitScope[拆分成多个子scope]
    SplitScope --> ReFusion[重新融合]
    ReFusion --> End([完成])
```

### 5.3 CMO 场景处理

```mermaid
flowchart TD
    Start([CMO场景]) --> TagAll[前端标记CMO和计算算子<br/>打上相同融合标记]
    TagAll --> SeparateStream[CMO内部单独分流]
    TagAll --> CheckFusion{CMO支持融合?}
    CheckFusion -->|否| DelAttr[删除CMO的_super_kernel_scope]
    DelAttr --> AutoSplit[自动拆分]
    CheckFusion -->|是| NormalFlow[正常融合流程]
    AutoSplit --> KeepSync[保持通过外部同步机制保证顺序]
    KeepSync --> SingleSK[融合为一个SK]
    NormalFlow --> End
```

---

## 六、事件ID管理

### 6.1 Event ID 分配

```mermaid
flowchart TD
    Start([开始分配Event ID]) --> Init[初始化event_begin_id_ = INT32_MAX / 2]
    Init --> FirstScope[第一个scope]
    FirstScope --> AllocEvents[分配event_num_个event_id]
    AllocEvents --> UpdateBegin[event_begin_id_ += event_num_]
    UpdateBegin --> NextScope[下一个scope使用新的begin_id]
    NextScope --> HasScope{还有scope?}
    HasScope -->|是| AllocEvents
    HasScope -->|否| End
```

### 6.2 Event ID 复用与删除

| 操作 | Set | 说明 |
|------|-----|------|
| 删除Send节点时 | `delete_event_id_set_` | 记录需删除的event_id |
| Send类型事件 | `reuse_event_id_set_` | 可复用的event_id |
| 刷新列表时 | 从`delete_event_id_set_`过滤 | 只保留有效event_id |

---

## 七、总结

### 核心业务价值

1. **性能提升**：减少算子间同步开销
2. **灵活拆分**：自动处理不支持融合的算子
3. **事件优化**：复用现有event_id，减少事件数量
4. **多流支持**：处理跨流的算子融合

### 关键设计点

1. **属性驱动**：通过`_super_kernel_scope`和`supportSuperKernel`控制融合范围
2. **流管理**：智能选择合适的stream_id执行SuperKernel
3. **事件复用**：最大程度复用原图的Send/Recv事件
4. **拓扑维护**：刷新所有节点的topo_id保证正确性

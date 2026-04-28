# SetScheduleMode 静态图编译完整调用链

本文档记录了从 `Session::CompileGraph` 到 `SetScheduleMode` 的完整调用链，以及相关的调用场景。

---

## 一、从 Session::CompileGraph 到 SetScheduleMode 的完整调用链

# SetScheduleMode 静态图编译完整调用链

本文档记录了从 `Session::CompileGraph` 到 `SetScheduleMode` 的完整调用链，以及相关的调用场景。

---

## 一、从 Session::CompileGraph 到 SetScheduleMode 的完整调用链

```angular2html
Session::CompileGraph [ge_api.cc:859]
  └─> UserGraphsManager::CompileGraph [user_graphs_manager.cc:76]
       └─> InnerSession::CompileGraph [inner_session.cc:991]
            └─> GraphManager::CompileGraph [graph_manager.cc:4691]
                 └─> GraphManager::PreRun [graph_manager.cc:1178]
                      └─> GraphManager::BuildModel [graph_manager.cc:1215]
                           └─> GraphManager::DoBuildModel [graph_manager.cc:1240]
                                └─> GraphManager::OptimizeGraph [graph_manager.cc:4112]
                                     └─> GraphManager::PreRunOptimizeOriginalGraph [graph_manager.cc:1007]
                                          └─> GraphManager::PreRunOptimizeSubGraph [graph_manager.cc:1060]
                                               └─> GraphManager::PreRunAfterOptimizeSubGraph [graph_manager.cc:1077]
                                                    └─> GraphManager::Build [graph_manager.cc:3863]
                                                         └─> GraphBuilder::Build [graph_builder.cc:278]
                                                              └─> GraphBuilder::BuildForKnownShapeGraph [graph_builder.cc:317]
                                                                   └─> GraphBuilder::CalcOpParam [graph_builder.cc:184]
                                                                        └─> OpsKernelBuilderManager::CalcOpRunningParam [ops_kernel_builder_manager.cc:132]
                                                                             └─> AICoreOpsKernelBuilder::CalcOpRunningParam [aicore_ops_kernel_builder.cc:194]
                                                                                  └─> AICoreOpsKernelBuilder::CalcTilingSinkRunningParam [aicore_ops_kernel_builder.cc:220]
                                                                                       └─> CalculateTilingSinkWorkspace [aicore_ops_kernel_builder.cc:247]
                                                                                            └─> TilingForOneNode [fe_oparg_info_common.cc:255]
                                                                                                 └─> GetRunInfoFromGe [fe_op_info_common.cc:189]
                                                                                                      └─> AicoreRtParseAndTiling [fe_op_info_common.cc:197]
                                                                                                           └─> RtParseAndTiling [op_tiling_rt2.cc:524]
                                                                                                                └─> RtTilingParse [op_tiling_rt2.cc:127]
                                                                                                                     └─> ConvertFromContextToRunInfo [op_tiling_rt2.cc:122]
                                                                                                                          └─> run_info.SetScheduleMode() [op_tiling_rt2.cc:122]
                                                                                                                               └─> OpRunInfo::SetScheduleMode [op_tiling_info.cc:219]
                                                                                                                                    └─> impl_->SetScheduleMode() [op_tiling_info.cc:220]
                                                                                                                                         └─> OpRunInfoImpl::SetScheduleMode [op_tiling_info.cc:43]
```


---

## 二、SetScheduleMode 的主要调用场景

### 场景 1：从 JSON 文件解析 Tiling 信息（静态图编译）
TbeJsonFileParse::ProcessJsonFile └─> TbeJsonFileParse::ParseAndSetTilingInfo [tbe_json_parse.cc:1088] └─> run_info->SetScheduleMode(tiling_info.schedule_mode) [tbe_json_parse.cc:1107] └─> OpRunInfo::SetScheduleMode [op_tiling_info.cc:219] └─> impl_->SetScheduleMode(schedule_mode) [op_tiling_info.cc:220] └─> OpRunInfoImpl::SetScheduleMode [op_tiling_info.cc:43]

### 场景 2：运行时 Tiling 解析（动态编译场景）
RtTilingParse [op_tiling_rt2.cc:127] └─> ConvertFromContextToRunInfo [op_tiling_rt2.cc:122] └─> run_info.SetScheduleMode(tiling_context->GetScheduleMode()) [op_tiling_rt2.cc:122] └─> OpRunInfo::SetScheduleMode [op_tiling_info.cc:219]

**上层调用：**
- `AtomicCleanRtParseAndTiling` [op_tiling_rt2.cc:461]
- `RtParseAndTiling` [op_tiling_rt2.cc:530]
- `AicoreRtParseAndTiling` [op_tiling_rt2.cc:589]
- `SoftSyncOpRtParseAndTiling` [op_tiling_rt2.cc:828]

### 场景 3：自动融合节点 Tiling（AutoFuse 场景）

AutofuseNodeTiling [op_tiling_rt2.cc:662] └─> callback2 lambda [op_tiling_rt2.cc:754] └─> run_info.SetScheduleMode(tiling_context->GetScheduleMode()) [op_tiling_rt2.cc:766] └─> OpRunInfo::SetScheduleMode [op_tiling_info.cc:ari9]
**上层调用：**
- `AicoreRtParseAndTiling` [op_tiling_rt2.cc:770]

### 场景 4：从序列化数据恢复（模型加载场景）

HostResourceSerializer::DeSerializeTilingData [host_resource_serializer.cc:266] └─> InitNewOpRunInfo [host_resource_serializer.cc:244] └─> op_run_info->SetScheduleMode(run_info_msg->schedule_mode) [host_resource_serializer.cc:252] └─> OpRunInfo::SetScheduleMode [op_tiling_info.cc:219]


**上层调用：**
- `ModelHelper::LoadTilingData` [model_helper.cc:1445]
    - `ModelHelper::GenerateGeModel` [model_helper.cc:1245, 1258]
        - `ModelHelper::LoadModel` [model_helper.cc:990]

---

## 三、SetTilingResult 函数

`SetTilingResult` 函数用于将 Tiling 信息设置到算子描述中，包括 ScheduleMode。

**位置：** [fe_op_info_common.cc:160](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/common/fe_op_info_common.cc#L160-L160)

**功能：**
- 将 `RunInfo` 设置到算子的扩展属性中
- 设置工作空间大小
- 设置 Tiling 数据字符串
- 设置 BlockDim
- 设置 AicpuBlockDim
- **设置 ScheduleMode** (通过 `kAttrScheduleMode`)
- 设置 LocalMemorySize

**关键代码：**
```cpp
void SetTilingResult(const ge::OpDescPtr &op_desc, const RunInfoPtr &tiling_info) {
  op_desc->SetExtAttr(ge::ATTR_NAME_OP_RUN_INFO, tiling_info);
  if (op_desc->GetType() != MEMSET_OP_TYPE) {
    op_desc->SetWorkspaceBytes(tiling_info->GetAllWorkspaces());
  }
  (void)ge::AttrUtils::SetStr(op_desc, kAttrTilingDataStr, tiling_info->GetAllTilingData().str());
  (void)ge::AttrUtils::SetInt(op_desc, ge::TVM_ATTR_NAME_BLOCKDIM, tiling_info->GetBlockDim());
  (void)ge::AttrUtils::SetInt(op_desc, kAicpuBlockDim, tiling_info->GetAicpuBlockDim());
  (void)ge::AttrUtils::SetInt(op_desc, kAttrScheduleMode, tiling_info->GetScheduleMode());
  (void)ge::AttrUtils::SetInt(op_desc, kLocalMemorySize, tiling_info->GetLocalMemorySize());
  // ...
}
```

---

## 四、调用链关键阶段说明

### 1. Session 层（API 入口）
- `Session::CompileGraph` - 用户 API 入口 [ge_api.cc:859](file:///home/wuzheng/workspace/ge/api/session/client/ge_api.cc#L859-L859)
- `UserGraphsManager::CompileGraph` - 用户图管理器 [user_graphs_manager.cc:76](file:///home/wuzheng/workspace/ge/api/session/jit_execution/user_graphs_manager.cc#L76-L76)
- `InnerSession::CompileGraph` - 内部会话层 [inner_session.cc:991](file:///home/wuzheng/workspace/ge/api/session/session/inner_session.cc#L991-L991)

### 2. GraphManager 层（图管理）
- `GraphManager::CompileGraph` - 图编译入口 [graph_manager.cc:4691](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L4691-L4691)
- `GraphManager::PreRun` - 编译前处理 [graph_manager.cc:1178](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L1178-L1178)
- `GraphManager::BuildModel` - 模型构建 [graph_manager.cc:1215](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L1215-L1215)
- `GraphManager::DoBuildModel` - 执行模型构建 [graph_manager.cc:1240](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L1240-L1240)
- `GraphManager::OptimizeGraph` - 图优化 [graph_manager.cc:4112](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L4112-L4112)
- `GraphManager::PreRunOptimizeOriginalGraph` - 原始图优化 [graph_manager.cc:1007](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L1007-L1007)
- `GraphManager::PreRunOptimizeSubGraph` - 子图优化 [graph_manager.cc:1060](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L1060-L1060)
- `GraphManager::PreRunAfterOptimizeSubGraph` - 子图优化后处理 [graph_manager.cc:1077](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L1077-L1077)
- `GraphManager::Build` - 图构建 [graph_manager.cc:3863](file:///home/wuzheng/workspace/ge/compiler/graph/manager/graph_manager.cc#L3863-L3863)

### 3. GraphBuilder 层（图构建）
- `GraphBuilder::Build` - 图构建入口 [graph_builder.cc:278](file:///home/wuzheng/workspace/ge/compiler/graph/build/graph_builder.cc#L278-L278)
- `GraphBuilder::BuildForKnownShapeGraph` - 已知形状图构建 [graph_builder.cc:317](file:///home/wuzheng/workspace/ge/compiler/graph/build/graph_builder.cc#L317-L317)
- `GraphBuilder::CalcOpParam` - 计算算子参数 [graph_builder.cc:184](file:///home/wuzheng/workspace/ge/compiler/graph/build/graph_builder.cc#L184-L184)

### 4. OpsKernelBuilder 层（算子内核构建）
- `OpsKernelBuilderManager::CalcOpRunningParam` - 算子运行参数计算管理 [ops_kernel_builder_manager.cc:132](file:///home/wuzheng/workspace/ge/compiler/engines/manager/opskernel_manager/ops_kernel_builder_manager.cc#L132-L132)
- `AICoreOpsKernelBuilder::CalcOpRunningParam` - AI Core 算子运行参数计算 [aicore_ops_kernel_builder.cc:194](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/ops_kernel_builder/aicore_ops_kernel_builder.cc#L194-L194)
- `AICoreOpsKernelBuilder::CalcTilingSinkRunningParam` - Tiling Sink 运行参数计算 [aicore_ops_kernel_builder.cc:220](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/ops_kernel_builder/aicore_ops_kernel_builder.cc#L220-L220)

### 5. Tiling 层（Tiling 计算）
- `CalculateTilingSinkWorkspace` - 计算 Tiling Sink 工作空间 [aicore_ops_kernel_builder.cc:247](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/ops_kernel_builder/aicore_ops_kernel_builder.cc#L247-L247)
- `TilingForOneNode` - 单节点 Tiling [fe_op_info_common.cc:255](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/common/fe_op_info_common.cc#L255-L255)
- `GetRunInfoFromGe` - 从 GE 获取运行信息 [fe_op_info_common.cc:189](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/common/fe_op_info_common.cc#L189-L189)
- `AicoreRtParseAndTiling` - AI Core 运行时 Tiling 解析 [fe_op_info_common.cc:197](file:///home/wuzheng/workspace/ge/compiler/engines/nn_engine/optimizer/common/fe_op_info_common.cc#L197-L197)
- `RtParseAndTiling` - 运行时 Tiling 解析 [op_tiling_rt2.cc:524](file:///home/wuzheng/workspace/ge/base/common/op_tiling/op_tiling_rt2.cc#L524-L524)
- `RtTilingParse` - 运行时 Tiling 解析 [op_tiling_rt2.cc:127](file:///home/wuzheng/workspace/ge/base/common/op_tiling/op_tiling_rt2.cc#L127-L127)
- `ConvertFromContextToRunInfo` - 从上下文转换为运行信息 [op_tiling_rt2.cc:122](file:///home/wuzheng/workspace/ge/base/common/op_tiling/op_tiling_rt2.cc#L122-L122)

### 6. OpRunInfo 层（运行信息设置）
- `OpRunInfo::SetScheduleMode` - 设置调度模式 [op_tiling_info.cc:219](file:///home/wuzheng/workspace/ge/graph_metadef/register/op_tiling/op_tiling_info.cc#L219-L219)
- `OpRunInfoImpl::SetScheduleMode` - 实现设置调度模式 [op_tiling_info.cc:43](file:///home/wuzheng/workspace/ge/graph_metadef/register/op_tiling/op_tiling_info.cc#L43-L43)

---

## 五、总结

在静态图编译过程中，`SetScheduleMode` 主要通过以下路径被调用：

1. **编译时 Tiling 计算**：`OptimizeFusedGraph` → `OptimizeGraphForTiling` → `TilingForOneNode` → `GetRunInfoFromGe` → `AicoreRtParseAndTiling` → `RtTilingParse`
```angular2html
Session::CompileGraph [ge_api.cc:859]
  └─> UserGraphsManager::CompileGraph [user_graphs_manager.cc:76]
       └─> InnerSession::CompileGraph [inner_session.cc:991]
            └─> GraphManager::CompileGraph [graph_manager.cc:4691]
                 └─> GraphManager::PreRun [graph_manager.cc:1178]
                      └─> GraphManager::BuildModel [graph_manager.cc:1215]
                           └─> GraphManager::DoBuildModel [graph_manager.cc:1240]
                                └─> GraphManager::OptimizeGraph [graph_manager.cc:4112]
                                     └─> GraphManager::PreRunOptimizeOriginalGraph [graph_manager.cc:1007]
                                          └─> GraphManager::PreRunOptimizeSubGraph [graph_manager.cc:1060]
                                               └─> GraphManager::OptimizeSubgraph [graph_manager.cc:3610]
                                                    └─> GraphManager::SubgraphPartitionAndOptimization [graph_manager.cc:3682]
                                                         └─> GraphManager::SetSubgraph [graph_manager.cc:979]
                                                              └─> GraphManager::OptimizeSubGraphWithMultiThreads [graph_manager.cc:918]
                                                                   └─> GraphOptimize::OptimizeSubGraph [graph_optimize.cc:84]
                                                                        └─> FEGraphOptimizer::OptimizeFusedGraph [fe_graph_optimizer.cc:1533]
                                                                             └─> FEGraphOptimizer::OptimizeGraphForTiling [fe_graph_optimizer.cc:1853]
                                                                                  └─> RecoverIrDefinitions [graph_manager.cc:3621]
                                                                                  └─> TilingForOneNode [fe_op_info_common.cc:1868]
                                                                                       └─> GetRunInfoFromGe [fe_op_info_common.cc:189]
                                                                                            └─> AicoreRtParseAndTiling [fe_op_info_common.cc:197]
                                                                                                 └─> RtParseAndTiling [op_tiling_rt2.cc:524]
                                                                                                      └─> RtTilingParse [op_tiling_rt2.cc:127]
                                                                                                           └─> ConvertFromContextToRunInfo [op_tiling_rt2.cc:122]
                                                                                                                └─> run_info.SetScheduleMode() [op_tiling_rt2.cc:122]
                                                                                                                     └─> OpRunInfo::SetScheduleMode [op_tiling_info.cc:219]
                                                                                                                          └─> impl_->SetScheduleMode() [op_tiling_info.cc:220]
                                                                                                                               └─> OpRunInfoImpl::SetScheduleMode [op_tiling_info.cc:43]
```
2. **单算子编译**：`CompileOp` → `CompileSingleOp` → `CompileOpTiling` → `TilingForOneNode`
3. **任务生成**：`CalcOpRunningParam` → `CalculateTilingSinkWorkspace` → `TilingForOneNode`
4. **模型加载**：`LoadModel` → `GenerateGeModel` → `LoadTilingData` → `DeSerializeTilingData` → `InitNewOpRunInfo`

这些调用链覆盖了静态图编译的各个关键阶段，确保 `ScheduleMode` 信息能够正确设置和传递。`SetScheduleMode` 在 Tiling 计算阶段被调用，用于设置算子的调度模式信息。

---


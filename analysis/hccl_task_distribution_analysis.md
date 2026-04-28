# HCCL Task下沉过程深度分析

## 1. 概述

HCCL（Huawei Collective Communication Library）任务下沉是GE（Graph Engine）中实现分布式通信操作的关键流程。本文将详细解读`HcclTaskInfo::Distribute()`和`HcomOpsKernelInfoStore::LoadTask()`两个核心函数，分析HCCL任务从GE Runtime到HCOM引擎的完整下沉过程。

## 2. 核心函数分析

### 2.1 HcclTaskInfo::Distribute()

**位置**：`/home/wuzheng/workspace/ge/runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.cc:335`

**功能**：将HCCL任务信息转换为GETaskInfo格式，并提交给HCOM操作内核信息存储进行处理，是HCCL任务从GE Runtime下沉到HCOM引擎的入口函数。

**详细流程**：

```cpp
Status HcclTaskInfo::Distribute() {
  // 1. 参数验证和初始化
  GE_ASSERT_NOTNULL(hccl_op_desc_);
  GELOGI("HcclTaskInfo Distribute Start, op %s, type %s",
      hccl_op_desc_->GetName().c_str(), hccl_op_desc_->GetType().c_str());
  
  if (ops_kernel_store_ == nullptr) {
    REPORT_INNER_ERR_MSG("E19999", "Check param ops_kernel_store_ nullptr");
    GELOGE(INTERNAL_ERROR, "[Check][Param] ops kernel store is null.");
    return INTERNAL_ERROR;
  }
  
  // 2. 性能监控
  const TaskProfGuarder prof_guarder(this);
  
  // 3. 任务信息转换
  GETaskInfo ge_task;
  TransToGETaskInfo(ge_task);
  
  // 4. 组装附属流信息
  GE_ASSERT_SUCCESS(AssembleAttachedRtStream(ge_task));
  
  // 5. 插入输入dump操作
  if (InsertDumpOp(kDumpInput) != SUCCESS) {
    REPORT_INNER_ERR_MSG("E19999", "Insert hccl input dump op fail");
    GELOGE(INTERNAL_ERROR, "Insert hccl input dump op fail");
    return INTERNAL_ERROR;
  }
  
  // 6. 调用HCOM操作内核信息存储的LoadTask方法
  const auto result = ops_kernel_store_->LoadTask(ge_task);
  GE_CHK_BOOL_RET_STATUS((result == HCCL_SUCCESS), INTERNAL_ERROR, "call hccl op:%s(%s) load task fail",
      hccl_op_desc_->GetName().c_str(), hccl_op_desc_->GetType().c_str());
  
  // 7. 插入输出dump操作
  if (InsertDumpOp(kDumpOutput) != SUCCESS) {
    REPORT_INNER_ERR_MSG("E19999", "Insert hccl output dump op fail");
    GELOGE(INTERNAL_ERROR, "Insert hccl input dump op fail");
    return INTERNAL_ERROR;
  }
  
  // 8. 保存HCCL dump信息
  if (ge_task.kernelHcclInfo.size() > kZeroIndex) {
    hccl_dump_infos_ = ge_task.kernelHcclInfo[kZeroIndex].hccl_dump_info;
  }
  
  // 9. 设置重分配标志并返回成功
  is_support_redistribute_ = true;
  GELOGI("HcclTaskInfo %s(%s) Distribute Success, stream: %p.",
    hccl_op_desc_->GetNamePtr(), hccl_op_desc_->GetTypePtr(), stream_);
  return SUCCESS;
}
```

### 2.1.1 关键子函数分析

#### TransToGETaskInfo()

**位置**：`/home/wuzheng/workspace/ge/runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.cc:649`

**功能**：将HcclTaskInfo内部状态转换为GETaskInfo结构体，是任务信息从GE Runtime传递到HCOM引擎的关键转换函数。

```cpp
void HcclTaskInfo::TransToGETaskInfo(GETaskInfo &ge_task) const {
  ge_task.id = id_;
  ge_task.type = static_cast<uint16_t>(ModelTaskType::MODEL_TASK_HCCL);
  ge_task.stream = stream_;
  ge_task.kernelHcclInfo = kernel_hccl_infos_;
  ge_task.privateDef = private_def_;
  ge_task.privateDefLen = private_def_len_;
  ge_task.opsKernelStorePtr = ops_kernel_store_;
  ge_task.needRefresh = IsFeatureBaseRefreshable(davinci_model_);
  
  // 为每个kernelHcclInfo设置HCCL流列表
  for (size_t i = 0U; i < ge_task.kernelHcclInfo.size(); i++) {
    ge_task.kernelHcclInfo[i].hcclStreamList = hccl_stream_list_;
  }
}
```

**关键转换内容**：
- 任务ID、类型、流信息的传递
- kernelHcclInfo数组的复制（包含输入输出地址、工作空间地址等关键信息）
- privateDef私有定义的传递（包含HCCL算子的具体配置）
- needRefresh标志的设置（用于动态形状场景）

#### CreateKernelHcclInfo()

**位置**：`/home/wuzheng/workspace/ge/runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.cc:683`

**功能**：根据算子类型创建合适数量的GETaskKernelHcclInfo对象，是HCCL任务信息初始化的关键步骤。

```cpp
void HcclTaskInfo::CreateKernelHcclInfo(const ConstOpDescPtr &op_desc) {
  GE_CHECK_NOTNULL_JUST_RETURN(op_desc);
  if (HcomOmeUtil::IsHCOMOp(op_desc->GetType())) {
    // HCOM算子只需要一个GETaskKernelHcclInfo
    GETaskKernelHcclInfo kernel_hccl_info;
    kernel_hccl_infos_.emplace_back(kernel_hccl_info);
  } else if (HcomOmeUtil::IsHorovodOp(op_desc->GetType())) {
    // Horovod wait没有输入，但需要创建一个GETaskKernelHcclInfo来记录hccl_type
    if (op_desc->GetType() == HVDWAIT) {
      GETaskKernelHcclInfo kernel_hccl_info;
      kernel_hccl_infos_.emplace_back(kernel_hccl_info);
      return;
    }
    // 其他Horovod算子每个输入需要一个GETaskKernelHcclInfo
    for (size_t i = 0U; i < op_desc->GetInputsSize(); i++) {
      GETaskKernelHcclInfo kernel_hccl_info;
      kernel_hccl_infos_.emplace_back(kernel_hccl_info);
    }
  } else {
    // 不支持的算子类型，不创建
  }
}
```

#### SetAddrs()

**位置**：`/home/wuzheng/workspace/ge/runtime/v1/graph/load/model_manager/task_info/hccl/hccl_task_info.cc:596`

**功能**：设置HCCL任务的输入输出地址，支持静态和动态地址两种模式。

```cpp
Status HcclTaskInfo::SetAddrs(const std::shared_ptr<OpDesc> &op_desc,
                              std::vector<GETaskKernelHcclInfo> &kernel_hccl_infos) {
  GE_CHECK_NOTNULL(op_desc);
  GE_CHK_STATUS_RET(HcomOmeUtil::CheckKernelHcclInfo(op_desc, kernel_hccl_infos),
                    "[Check][Param] HcomOmeUtil: the number of GETaskKernelHcclInfo is invalid, node:%s(%s).",
                    op_desc->GetName().c_str(), op_desc->GetType().c_str());
  
  GELOGI("Set hccl task input output address, node[%s], type[%s] kernel_hccl_infos.size[%zu].",
         op_desc->GetName().c_str(), op_desc->GetType().c_str(), kernel_hccl_infos.size());
  
  // Horovod wait不需要设置地址
  if (op_desc->GetType() == HVDWAIT) {
    return SUCCESS;
  }

  HcclReduceOp op_type = HCCL_REDUCE_SUM;
  GE_CHECK_NOTNULL(davinci_model_);
  GELOGI("Calc opType[%s] input address before. Node name[%s]", op_desc->GetType().c_str(), op_desc->GetName().c_str());
  void *input_data_addr = nullptr;
  void *output_data_addr = nullptr;
  
  // 为每个kernel_hccl_info初始化输入输出地址
  for (size_t i = 0U; i < kernel_hccl_infos.size(); i++) {
    const std::string hccl_type = kernel_hccl_infos[i].hccl_type;
    
    // 动态地址模式：从args_中获取地址指针
    if (IsFeatureBaseRefreshable(davinci_model_)) {
      input_data_addr = ValueToPtr(PtrToValue(args_) + (i * sizeof(uint64_t)));
      output_data_addr = ValueToPtr(PtrToValue(args_) + ((op_desc->GetInputsSize() + i) * sizeof(uint64_t)));
      GELOGI("Hccl task info known input addr %p, output addr %p.", input_data_addr, output_data_addr);
    } else {
      // 静态地址模式：直接使用预分配的地址
      input_data_addr = input_data_addrs_.empty() ? nullptr : input_data_addrs_[i];
      output_data_addr = output_data_addrs_.empty() ? nullptr : output_data_addrs_[i];
    }
    
    kernel_hccl_infos[i].inputDataAddr = input_data_addr;
    
    // 根据算子类型设置输出地址
    if (UpdateOutputAddr(hccl_type)) {
      kernel_hccl_infos[i].outputDataAddr = output_data_addr;
    } else if (IsReduceOp(hccl_type)) {
      GE_CHK_STATUS_RET(HcomOmeUtil::GetHcclOperationType(op_desc, op_type),
                        "[Get][HcomOperationType] fail! op:%s", op_desc->GetName().c_str());
      kernel_hccl_infos[i].outputDataAddr = output_data_addr;
      kernel_hccl_infos[i].opType = op_type;
    } else {
      // 其他算子类型不需要设置输出地址
    }

    // 静态地址模式下，设置地址列表
    if (!IsFeatureBaseRefreshable(davinci_model_)) {
      kernel_hccl_infos[i].inputDataAddrs.assign(input_data_addrs_.begin(), input_data_addrs_.end());
      kernel_hccl_infos[i].outputDataAddrs.assign(output_data_addrs_.begin(), output_data_addrs_.end());
    }

    // 非零拷贝模式下，禁用零拷贝
    if (!support_zero_copy_) {
      GE_ASSERT_SUCCESS(davinci_model_->DisableZeroCopy(input_data_addr));
      GE_ASSERT_SUCCESS(davinci_model_->DisableZeroCopy(output_data_addr));
    }
  }
  
  // 设置零拷贝地址（如果支持）
  return SetZeroCopyAddrs(op_desc, kernel_hccl_infos);
}

**关键步骤说明**：
- **参数验证**：确保hccl_op_desc_和ops_kernel_store_不为空
- **任务信息转换**：调用`TransToGETaskInfo()`将HcclTaskInfo转换为GETaskInfo格式，包含完整的任务配置和资源信息
- **附属流处理**：调用`AssembleAttachedRtStream()`组装附属流信息，确保HCCL操作与其他操作的正确同步
- **Dump操作**：在任务执行前后插入输入输出dump操作，用于调试和性能分析
- **任务加载**：调用`ops_kernel_store_->LoadTask(ge_task)`将任务提交给HCOM引擎执行实际的分布式通信操作

### 2.2 HcomOpsKernelInfoStore::LoadTask()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc:2795`

**功能**：负责HCCL任务的具体加载和执行准备工作，包括环境初始化、资源分配、算子加载等，是HCCL任务下沉到硬件执行的核心处理函数。

**详细流程**：

```cpp
g::Status HcomOpsKernelInfoStore::LoadTask(ge::GETaskInfo &task) {
  // 1. 刷新设备逻辑ID，防止编译和加载阶段设备ID变更
  s32 deviceLogicId;
  CHK_RET(hrtGetDeviceRefresh(&deviceLogicId));
  
  // 2. 离线编译场景初始化
  CHK_RET(CheckOfflineDevTypeIsSame(task));  // 检查离线编译设备类型一致性
  CHK_RET(InitHcom());       // 初始化HCOM环境
  CHK_RET(InitGroup());      // 初始化通信组
  
  // 3. 日志记录
  HCCL_INFO("LoadTask Start. taskID[%u].", task.id);
  
  // 4. 通信信息获取
  std::string group;
  int64_t comm = 0;
  CHK_RET(GetCommFromTaskInfo(task, comm));
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    CHK_RET(GetGroupFromTaskInfo(task, group));
  }
  CHK_RET(CheckCommunicatorValidity(group.c_str(), task));  // 验证通信器有效性
  
  // 5. 设置工作流程模式为算子信息库模式
  HcclWorkflowMode lastWorkflowMode = HcomGetWorkflowMode();
  CHK_RET(HcomSetWorkflowMode(HcclWorkflowMode::HCCL_WORKFLOW_MODE_OPS_KERNEL_INFO_LIB));
  
  // 6. 任务信息验证
  std::vector<ge::GETaskKernelHcclInfo> &hcclInfos = task.kernelHcclInfo;
  CHK_PRT_RET((hcclInfos.size() != 1),  // HCOM场景下只能有一个任务
              HCCL_ERROR("[Load][Task]errNo[0x%016llx] GETaskInfo size[%zu] in HCOM should be 1",
                         HCOM_ERROR_CODE(HCCL_E_PARA), hcclInfos.size()),
              HCCL_E_PARA);
  
  ge::GETaskKernelHcclInfo hcclInfo = hcclInfos[0];  // HCOM场景下只会有一个
  CHK_PRT_RET((task.type != RT_MODEL_TASK_HCCL),  // 任务类型必须是HCCL
              HCCL_ERROR("[Load][Task]errNo[0x%016llx] TaskType[%u] from taskinfo is invalid.",
                         HCOM_ERROR_CODE(HCCL_E_PARA), task.type),
              ge::INTERNAL_ERROR);
  
  ret = CheckPrivateDef(task);  // 检查私有定义有效性
  CHK_PRT_RET(ret != HCCL_SUCCESS,
              HCCL_ERROR("[Load][Task]errNo[0x%016llx] load task failed. privateDef is invalid.", HCOM_ERROR_CODE(ret)),
              ge::INTERNAL_ERROR);
  
  // 7. Rank ID转换和标签获取
  ret = TransfromRealRankId(task);  // 转换真实Rank ID
  CHK_PRT_RET(ret != HCCL_SUCCESS,
              HCCL_ERROR("[Load][Task]errNo[0x%016llx] transfrom real rank id failed.", HCOM_ERROR_CODE(ret)),
              ge::INTERNAL_ERROR);
  
  std::string sCollectiveType;
  ret = GetCollectiveTypeFromTaskInfo(hcclInfo, sCollectiveType);  // 获取集合通信类型
  CHK_PRT_RET(
      ret != HCCL_SUCCESS,
      HCCL_ERROR("[Load][Task]errNo[0x%016llx] load task failed. (get collective type fail)", HCOM_ERROR_CODE(ret)),
      ge::INTERNAL_ERROR);
  
  std::vector<std::string> tagVec;
  ret = GetTagVectorInfo(task, sCollectiveType, tagVec);  // 获取标签向量信息
  CHK_PRT_RET(
      ret != HCCL_SUCCESS,
      HCCL_ERROR("[Load][Task]errNo[0x%016llx] load task failed. (get tag vector info fail)", HCOM_ERROR_CODE(ret)),
      ge::INTERNAL_ERROR);
  
  // 8. 任务ID管理
  std::unique_lock<std::mutex> taskIdLock(taskIDtoTagMutex_);
  CHK_PRT_RET(taskIDtoTag_.find(task.id) != taskIDtoTag_.end(),
              HCCL_ERROR("[Load][Task]load task failed. (task id [%u] already exists)", task.id), ge::INTERNAL_ERROR);
  taskIDtoTag_[task.id] = tagVec;
  taskIdLock.unlock();
  HCCL_INFO("LoadTask Start. add taskID[%u].", task.id);
  
  // 9. 工作空间资源设置
  u32 shapeType;
  ret = GetOriginalGraphShapeTypeFromTaskInfo(task, shapeType);
  CHK_PRT_RET(ret != HCCL_SUCCESS, HCCL_ERROR("[Load][Task]errNo[0x%016llx] get shapeType fail", HCOM_ERROR_CODE(ret)),
              ge::INTERNAL_ERROR);
  
  if (!IsRefresh(task, sCollectiveType, shapeType)) {
    ret = SetKnownShapeWorkspaceResource(task, sCollectiveType, tagVec);  // 已知形状工作空间设置
  } else {
    ret = SetUnknownShapeWorkspaceResource(task, sCollectiveType, tagVec);  // 未知形状工作空间设置
  }
  CHK_PRT_RET(
      ret != HCCL_SUCCESS,
      HCCL_ERROR("[Load][Task]errNo[0x%016llx] load task failed. (set workspace/stream fail)", HCOM_ERROR_CODE(ret)),
      ge::INTERNAL_ERROR);
  
  // 10. 调试模式配置和附属流设置
  ret = ConfigHcclDumpDebugMode();  // 配置HCCL dump调试模式
  CHK_PRT_RET(ret != HCCL_SUCCESS,
              HCCL_ERROR("[Load][Load]errNo[0x%016llx] ConfigHcclDumpDebugMode error", HCOM_ERROR_CODE(ret)), ret);
  
  CHK_RET(SetAttachedStream(task));  // 设置附属流信息
  
  // 11. AIV buffer管理
  rtStream_t streamMain;
  CHK_RET(GetStreamMainFromTaskInfo(task, streamMain));
  
  // 清空AIV buffer的逻辑
  HCCL_KERNEL_INFO_PRIVATE_DEF *privateDefBuf = reinterpret_cast<HCCL_KERNEL_INFO_PRIVATE_DEF *>(task.privateDef);
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    if (graphIdByGroup_.find(group) == graphIdByGroup_.end() || graphIdByGroup_[group] != privateDefBuf->graphId) {
      graphIdByGroup_[group] = privateDefBuf->graphId;
      CHK_RET(HcomClearAivSyncBuf(group.c_str(), true));  // 清空AIV同步buffer
    }
  } else {
    if (graphIdByCommId_.find(comm) == graphIdByCommId_.end() || graphIdByCommId_[comm] != privateDefBuf->graphId) {
      graphIdByCommId_[comm] = privateDefBuf->graphId;
      char *groupname = nullptr;
      CHK_RET(GetGroupNameByOpBaseHcom(comm, &groupname));
      CHK_RET(HcomClearAivSyncBuf(groupname, true));  // 清空AIV同步buffer
    }
  }
  
  CHK_RET(SetAivCoreLimit(task));  // 设置AIV核心限制
  
  // 12. 加载HCCL算子
  ret = HCCLOpsKernel(task, sCollectiveType, tagVec);
  CHK_PRT_RET(ret != HCCL_SUCCESS,
              HCCL_ERROR("[Load][Task]errNo[0x%016llx] load task failed. (load op[%s] fail)", HCOM_ERROR_CODE(ret),
                         sCollectiveType.c_str()),
              ge::INTERNAL_ERROR);
  
  // 13. 注册AICPU/MC2内核流
  CHK_RET(HcomAicpuStreamRegister(task));
  
  // 14. 记录溢出任务信息
  hccl::HcclDumpInfo *hcclDumpInfoPtr = nullptr;
  s32 len = 0;
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    CHK_RET(HcceGetandClearOverFlowTasks(group.c_str(), &hcclDumpInfoPtr, &len));
  } else {
    char *groupname = nullptr;
    CHK_RET(GetGroupNameByOpBaseHcom(comm, &groupname));
    CHK_RET(HcceGetandClearOverFlowTasks(groupname, &hcclDumpInfoPtr, &len));
  }
  
  HCCL_DEBUG("hcclDumpInfo.size = %d", len);
  if (len > 0 && !task.kernelHcclInfo.empty()) {
    // HCOM场景下只会有一个kernelHcclInfo
    std::vector<hccl::HcclDumpInfo> hcclDumpInfo =
        std::vector<hccl::HcclDumpInfo>(hcclDumpInfoPtr, hcclDumpInfoPtr + len);
    SaveReduceDumpTask(task.kernelHcclInfo[0].hccl_dump_info, hcclDumpInfo);
    if (hcclDumpInfoPtr != nullptr) {
      free(hcclDumpInfoPtr);
      hcclDumpInfoPtr = nullptr;
    }
  }
  
  // 15. 恢复工作流程模式
  CHK_RET(HcomSetWorkflowMode(lastWorkflowMode));
  
  // 16. 返回成功
  HCCL_INFO("LoadTask success taskID[%u].", task.id);
  return ge::SUCCESS;
}
```

### 2.2.1 关键子函数分析

#### HCCLOpsKernel()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc:355`

**功能**：根据集合通信类型调用对应的HCCL算子处理函数，是HCCL算子加载的核心分发函数。

```cpp
HcclResult HcomOpsKernelInfoStore::HCCLOpsKernel(const ge::GETaskInfo &task, const std::string &sCollectiveType,
                                                 const std::vector<std::string> &tagVec) {
  CHK_RET(kernelFuncTable_.at(sCollectiveType)(task, tagVec));
  return HCCL_SUCCESS;
}
```

**kernelFuncTable_定义**：
```cpp
const std::map<std::string,
               std::function<HcclResult(const ge::GETaskInfo &task, const std::vector<std::string> &tagVec)>>
    kernelFuncTable_ = {
        {HCCL_KERNEL_OP_TYPE_BROADCAST, std::bind(&HcomOpsKernelInfoStore::HcomBroadcastOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_ALLREDUCE, std::bind(&HcomOpsKernelInfoStore::HcomAllReduceOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_ALLGATHER, std::bind(&HcomOpsKernelInfoStore::HcomAllGatherOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_ALLGATHERV, std::bind(&HcomOpsKernelInfoStore::HcomAllGatherVOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_REDUCESCATTER, std::bind(&HcomOpsKernelInfoStore::HcomReduceScatterOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_REDUCESCATTERV, std::bind(&HcomOpsKernelInfoStore::HcomReduceScatterVOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_REDUCE, std::bind(&HcomOpsKernelInfoStore::HcomReduceOpKernel, this, std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_SEND, std::bind(&HcomOpsKernelInfoStore::HcomSendOpKernel, this, std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_RECEIVE, std::bind(&HcomOpsKernelInfoStore::HcomReceiveOpKernel, this, std::placeholders::_1, std::placeholders::_2)},
        {HCCL_KERNEL_OP_TYPE_ALLTOALLV, std::bind(&HcomOpsKernelInfoStore::HcomAlltoAllVOpKernel, this,
                                                  std::placeholders::_1, std::placeholders::_2)},
    };
```

#### 工作空间资源分配

##### SetKnownShapeWorkspaceResource()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc:2353`

**功能**：已知形状场景下的工作空间资源分配。

```cpp
HcclResult HcomOpsKernelInfoStore::SetKnownShapeWorkspaceResource(const ge::GETaskInfo &task,
                                                                  const std::string &sCollectiveType,
                                                                  const std::vector<std::string> &tagVec) {
  std::string group;
  int64_t comm = 0;
  CHK_RET(GetCommFromTaskInfo(task, comm));
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    CHK_RET(GetGroupFromTaskInfo(task, group));
  }
  
  std::vector<ge::GETaskKernelHcclInfo> hcclInfos = task.kernelHcclInfo;
  CHK_PRT_RET((hcclInfos.size() != 1),
              HCCL_ERROR("[Set][KnownShapeWorkspaceResource]errNo[0x%016llx] GETaskInfo" 
                         "size in HCOM should be 1",
                         HCOM_ERROR_CODE(HCCL_E_PARA)),
              HCCL_E_PARA);
  
  ge::GETaskKernelHcclInfo hcclInfo = hcclInfos[0];  // HCOM场景下只会有一个
  
  // 验证工作空间地址和大小有效性
  if ((hcclInfo.workSpaceAddr == nullptr) || (hcclInfo.workSpaceMemSize == 0)) {
    HCCL_ERROR(
        "[Set][KnownShapeWorkspaceResource]errNo[0x%016llx] load task failed. "
        "workspace memory ptr is null or size is [%llu]",
        HCOM_ERROR_CODE(HCCL_E_PARA), hcclInfo.workSpaceMemSize);
    return HCCL_E_PARA;
  }

  // 验证流资源有效性
  for (auto stream : hcclInfo.hcclStreamList) {
    CHK_PRT_RET((stream == nullptr),
                HCCL_ERROR("[Set][KnownShapeWorkspaceResource]errNo[0x%016llx] load" 
                           "task failed. (stream from taskinfo is null)",
                           HCOM_ERROR_CODE(HCCL_E_PARA)),
                HCCL_E_PARA);
  }

  // 设置工作空间资源
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    CHK_RET(
        SetWorkspaceResourceFromtagVec(task, group.c_str(), tagVec, hcclInfo.workSpaceAddr, hcclInfo.workSpaceMemSize));
  } else {
    char *groupname = nullptr;
    CHK_RET(GetGroupNameByOpBaseHcom(comm, &groupname));
    CHK_RET(SetWorkspaceResourceFromtagVec(task, groupname, tagVec, hcclInfo.workSpaceAddr, hcclInfo.workSpaceMemSize));
  }

  return HCCL_SUCCESS;
}
```

##### SetUnknownShapeWorkspaceResource()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc:2270`

**功能**：未知形状场景下的工作空间资源分配，需要动态计算和分配内存。

```cpp
HcclResult HcomOpsKernelInfoStore::SetUnknownShapeWorkspaceResource(const ge::GETaskInfo &task,
                                                                    const std::string &sCollectiveType,
                                                                    const std::vector<std::string> &tagVec) {
  std::string sGroup;
  int64_t comm = 0;
  CHK_PRT_RET(task.kernelHcclInfo.empty(),
              HCCL_ERROR("[Set][UnknownShapeWorkspaceResource]kernelHcclInfo is empty"),
              HCCL_E_PARA);
  
  CHK_RET(GetCommFromTaskInfo(task, comm));
  std::unique_lock<std::mutex> workSpaceLock(workSpaceMemMutex_);
  
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    CHK_RET(GetGroupFromTaskInfo(task, sGroup));
    auto workSpaceIter = workSpaceMemInfo_.find(sGroup);
    if (workSpaceIter != workSpaceMemInfo_.end()) {
      // 工作空间已存在，直接使用
      CHK_RET(SetWorkspaceResourceFromtagVec(task, sGroup.c_str(), tagVec, std::get<0>(workSpaceMemInfo_[sGroup]),
                                             std::get<1>(workSpaceMemInfo_[sGroup])));
    } else {
      // 工作空间不存在，需要创建
      bool isDeterministicOptim = false;
      CHK_RET(HcomSupportDeterministicOptim(sGroup.c_str(), &isDeterministicOptim));
      
      if (sCollectiveType == HCCL_KERNEL_OP_TYPE_REDUCESCATTER || isDeterministicOptim) {
        // ReduceScatter和确定性计算需要额外的缓冲区用于接收对端数据
        u64 inCclSize = 0;
        void *ptr = nullptr;
        CHK_RET(GetInCCLbuffer(sGroup.c_str(), ptr, inCclSize));
        u64 workSpaceMemSize = HCCL_WORKSPACE_MEM_32_KB + inCclSize;

        // 内存对齐
        workSpaceMemSize = (workSpaceMemSize + HCCL_ALIGN_SIZE - 1) / HCCL_ALIGN_SIZE * HCCL_ALIGN_SIZE;
        HCCL_INFO("workspace memory size: group[%s],mem size[%llu]", sGroup.c_str(), workSpaceMemSize);

        void *workSpaceMemPtr = nullptr;
        CHK_RET(hrtMalloc(&workSpaceMemPtr, workSpaceMemSize));  // 分配工作空间内存
        CHK_RET(SetWorkspaceResourceFromtagVec(task, sGroup.c_str(), tagVec, workSpaceMemPtr, workSpaceMemSize));

        // 保存工作空间信息
        std::tuple<void *, u64> workSpaceMemInfo = std::make_tuple(workSpaceMemPtr, workSpaceMemSize);
        workSpaceMemInfo_.insert(std::make_pair(sGroup, workSpaceMemInfo));
      } else {
        // 其他算子类型的工作空间设置
        void *workSpaceMemPtr = nullptr;
        u64 workSpaceMemSize = 0;
        CHK_RET(SetWorkspaceResourceFromtagVec(task, sGroup.c_str(), tagVec, workSpaceMemPtr, workSpaceMemSize));
      }
    }
  } else {
    // 处理指定comm的情况，逻辑与group类似
    ...
  }
  
  return HCCL_SUCCESS;
}
```

#### AIV Buffer管理

##### HcomClearAivSyncBuf()

**功能**：清空AIV同步缓冲区，确保不同图之间的AIV资源隔离。

```cpp
// 调用位置：HcomOpsKernelInfoStore::LoadTask()
if (graphIdByGroup_.find(group) == graphIdByGroup_.end() || graphIdByGroup_[group] != privateDefBuf->graphId) {
  graphIdByGroup_[group] = privateDefBuf->graphId;
  CHK_RET(HcomClearAivSyncBuf(group.c_str(), true));  // 清空AIV同步buffer
}
```

##### SetAivCoreLimit()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc:3095`

**功能**：设置AIV核心限制，控制HCCL操作使用的AIV核心数量。

```cpp
HcclResult HcomOpsKernelInfoStore::SetAivCoreLimit(const ge::GETaskInfo &task) {
  HCCL_KERNEL_INFO_PRIVATE_DEF *privateDefBuf = reinterpret_cast<HCCL_KERNEL_INFO_PRIVATE_DEF *>(task.privateDef);
  std::string group;
  int64_t comm = 0;

  CHK_PRT_RET(privateDefBuf->aivCoreLimit == 0,
              HCCL_ERROR("[HcomOpsKernelInfoStore][SetAivCoreLimit] aivCoreLimit shouledn't be 0"), HCCL_E_PARA);
  
  CHK_RET(GetCommFromTaskInfo(task, comm));
  
  if (comm == static_cast<int64_t>(CommNumHcom::COMM_VALUE_DEFAULT)) {
    CHK_RET(GetGroupFromTaskInfo(task, group));
    CHK_RET(HcomSetAivCoreLimit(group.c_str(), privateDefBuf->aivCoreLimit));
  } else {
    char *groupname = nullptr;
    CHK_RET(GetGroupNameByOpBaseHcom(comm, &groupname));
    CHK_RET(HcomSetAivCoreLimit(groupname, privateDefBuf->aivCoreLimit));
  }

  return HCCL_SUCCESS;
}
```

#### 通信组初始化

##### InitGroup()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/hcom_base_funs.cc:61`

**功能**：初始化HCCL通信组，从配置中获取组信息并创建通信组。

```cpp
HcclResult InitGroup() {
  std::string groupConf;
  nlohmann::json groupListConf;
  ge::graphStatus geRet = ge::GetThreadLocalContext().GetOption(ge::OPTION_EXEC_HCOM_GROUPLIST, groupConf);
  CHK_PRT_RET((geRet != ge::GRAPH_SUCCESS),
              HCCL_WARNING("[HcomOpsKernelInfoStore][InitHcom]OPTION_EXEC_HCOM_GROUPLIST is not found."), HCCL_SUCCESS);
  
  HCCL_DEBUG("groupList:%s", groupConf.c_str());
  CHK_RET(SalParseInformation(groupListConf, groupConf));
  std::vector<nlohmann::json> groupList = groupListConf.get<std::vector<nlohmann::json>>();
  
  for (auto &groupInfo : groupList) {
    HCCL_DEBUG("groupInfo:%s", groupInfo.dump().c_str());
    std::vector<u32> ranks = groupInfo["group_rank_list"];
    std::string groupName = groupInfo["group_name"];
    HCCL_DEBUG("groupName:%s", groupName.c_str());

    u32 curRank = 0;
    CHK_RET(HcomGetRankId(HCCL_WORLD_GROUP, &curRank));
    
    // 如果当前rank在该组中且组不存在，则创建组
    if (!HcomFindGroup(groupName.c_str()) && find(ranks.begin(), ranks.end(), curRank) != ranks.end()) {
      if (!strncmp(groupName.c_str(), HCCL_WORLD_GROUP, sizeof(HCCL_WORLD_GROUP))) {
        HCCL_WARNING("[HcomOpsKernelInfoStore][InitHcom]cur groupname is HCCL_WORLD_GROUP.");
        continue;
      }
      CHK_RET(HcomCreateGroup(groupName.c_str(), ranks.size(), ranks.data()));  // 创建通信组
    }
  }
  
  return HCCL_SUCCESS;
}
```

#### HCCL算子类型和标签处理

##### GetCollectiveTypeFromTaskInfo()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/common/ops_kernel_info_store_base.cc:86`

**功能**：从任务信息中获取集合通信类型，并验证其有效性。

```cpp
HcclResult HCCLOpsKernelInfoStore::GetCollectiveTypeFromTaskInfo(const ge::GETaskKernelHcclInfo &hcclInfo,
                                                                 std::string &sCollectiveType) {
  if (CheckSupportedOP(hcclInfo.hccl_type) == HCCL_SUCCESS) {
    sCollectiveType = hcclInfo.hccl_type;
  } else {
    HCCL_ERROR(
        "[Get][CollectiveType]errNo[0x%016llx] get collective type from task info failed. HcclType[%s] is" 
        "invalid.",
        HCOM_ERROR_CODE(HCCL_E_PARA), hcclInfo.hccl_type.c_str());
    return HCCL_E_PARA;
  }
  
  HCCL_INFO("get collective type[%s] from task info success.", hcclInfo.hccl_type.c_str());
  return HCCL_SUCCESS;
}
```

##### GetTagVectorInfo()

**位置**：`/home/wuzheng/workspace/ge/compiler/engines/hccl_engine/hcom_graph_adaptor/ge_plugin/hcom/hcom_ops_kernel_info_store.cc:2774`

**功能**：生成并获取HCCL算子的标签向量，用于标识不同的HCCL操作实例。

```cpp
HcclResult HcomOpsKernelInfoStore::GetTagVectorInfo(const ge::GETaskInfo &task, const std::string &sCollectiveType,
                                                    std::vector<std::string> &tagVec) {
  std::string tag;
  u32 loopMaxTime = 0;

  // 从任务信息生成标签
  HcclResult ret = GenerateOpTagFromTaskInfo(task, sCollectiveType, tag, loopMaxTime);
  CHK_PRT_RET(ret != HCCL_SUCCESS,
              HCCL_ERROR("[Load][Task]load task failed. (set generate op tag[%s] fail)", tag.c_str()), HCCL_E_INTERNAL);

  if (loopMaxTime == 0) {
    // 不需要循环，直接添加标签
    tagVec.push_back(tag);
  } else {
    // 需要循环，为每个循环生成不同的标签
    for (u32 loopTime = 0; loopTime < loopMaxTime; loopTime++) {
      std::string tagTemp = tag + "_looptime_" + std::to_string(loopTime);
      tagVec.push_back(tagTemp);
    }
  }

  return HCCL_SUCCESS;
}
```

**关键步骤说明**：
- **设备初始化**：刷新设备逻辑ID，确保设备信息正确
- **HCOM环境初始化**：调用`InitHcom()`和`InitGroup()`初始化HCOM环境和通信组，为分布式通信奠定基础
- **通信信息处理**：获取通信器ID或组名，并验证有效性，确保通信资源可用
- **工作流程模式**：设置为算子信息库工作流程模式，切换到适合GE集成的HCCL工作模式
- **任务验证**：检查任务类型、私有定义等有效性，确保任务参数正确
- **资源管理**：根据已知或未知形状设置工作空间资源，支持动态内存分配
- **算子加载**：通过`HCCLOpsKernel()`分发到具体的HCCL算子处理函数，执行实际的分布式通信操作
- **流管理**：注册AICPU/MC2内核流，管理附属流信息，确保操作间的正确同步
- **AIV buffer管理**：清空AIV同步缓冲区并设置核心限制，优化AIV资源使用
- **调试支持**：配置dump调试模式，记录溢出任务信息，便于问题定位和性能分析

## 3. 关键数据结构

### 3.1 GETaskInfo

```cpp
struct GETaskInfo {
  uint32_t id;                     // 任务ID
  uint16_t type;                   // 任务类型
  uint32_t streamID;               // 流ID
  void *stream;                    // rtKernelLaunch输入参数
  void *event;                     // 事件指针
  void *privateDef;                // 私有定义指针
  uint32_t privateDefLen;          // 私有定义长度
  void *opsKernelStorePtr;         // 操作内核存储指针
  std::vector<GETaskKernelHcclInfo> kernelHcclInfo;  // HCCL内核信息
  DvppInfo dvpp_info;              // DVPP信息
  bool needRefresh{false};         // 是否需要刷新
  std::vector<void *> rt_attached_streams;  // 附属流列表
};
```

### 3.2 GETaskKernelHcclInfo

```cpp
struct GETaskKernelHcclInfo {
  std::string input_name;          // 输入名称
  std::string hccl_type;           // HCCL类型
  void *inputDataAddr;             // 输入数据地址
  void *outputDataAddr;            // 输出数据地址
  void *workSpaceAddr;             // 工作空间地址
  int64_t count;                   // 数据计数
  int32_t dataType;                // 数据类型
  int32_t opType;                  // 操作类型
  int64_t rootId;                  // 根节点ID
  uint64_t workSpaceMemSize;       // 工作空间大小
  std::vector<int64_t> dims;       // 数据维度
  std::vector<rtStream_t> hcclStreamList;  // HCCL流列表
  std::vector<HcclDumpInfo> hccl_dump_info;  // HCCL dump信息
  std::vector<void *> global_workspace_addr;  // 全局工作空间地址
  uint32_t hcclQosCfg;             // HCCL QoS配置
  std::vector<void *> inputDataAddrs;  // 输入数据地址列表
  std::vector<void *> outputDataAddrs; // 输出数据地址列表
  std::vector<void *> workSpaceAddrs;  // 工作空间地址列表
  std::vector<uint64_t> workSpaceMemSizes;  // 工作空间大小列表
  std::vector<int32_t> inputZeroCopyFlags;  // 输入零拷贝标志
  std::vector<int32_t> outputZeroCopyFlags; // 输出零拷贝标志
};
```

## 4. HCCL任务下沉完整流程

### 4.1 整体架构

HCCL任务下沉过程涉及GE Runtime和HCOM引擎两个主要组件：
- **GE Runtime**：负责任务的准备和调度
- **HCOM引擎**：负责HCCL算子的实际加载和执行

### 4.2 详细流程

1. **任务初始化**：
   - GE Runtime创建HcclTaskInfo对象
   - 初始化任务基本信息，包括算子描述、流信息等

2. **任务分配（HcclTaskInfo::Distribute()）**：
   - 验证参数有效性
   - 将HcclTaskInfo转换为GETaskInfo格式
   - 组装附属流信息
   - 插入输入dump操作
   - 调用HcomOpsKernelInfoStore::LoadTask()
   - 插入输出dump操作
   - 保存HCCL dump信息

3. **任务加载（HcomOpsKernelInfoStore::LoadTask()）**：
   - 刷新设备逻辑ID
   - 初始化HCOM环境和通信组
   - 获取并验证通信信息
   - 设置工作流程模式
   - 验证任务信息
   - 转换真实rank ID
   - 获取集合类型和标签信息
   - 管理任务ID
   - 设置工作空间资源
   - 配置调试模式
   - 设置附属流信息
   - 管理AIV buffer
   - 加载HCCL算子
   - 注册内核流
   - 记录溢出任务信息
   - 恢复工作流程模式

4. **任务执行**：
   - HCCL算子在设备上执行分布式通信操作
   - 执行完成后触发相关事件

5. **任务清理**：
   - 调用UnloadTask()释放资源
   - 清理任务相关的内存和状态

## 5. 技术特点与设计考虑

### 5.1 模块化设计
- 将任务分配和任务加载分离，提高代码的可维护性和扩展性
- HcclTaskInfo负责GE Runtime层面的任务管理
- HcomOpsKernelInfoStore负责HCOM引擎层面的任务加载

### 5.2 资源管理
- 精细化管理工作空间资源，支持已知和未知形状两种模式
- 合理分配和释放内存资源，避免内存泄漏
- 统一管理任务ID和标签信息，确保任务的唯一性

### 5.3 调试与监控
- 提供丰富的日志记录，便于问题定位和性能分析
- 支持输入输出dump操作，方便调试分布式通信过程
- 记录HCCL算子溢出的任务信息，便于性能优化

### 5.4 容错设计
- 全面的参数验证，确保任务信息的有效性
- 异常情况下的错误处理和资源清理
- 支持任务的重分配，提高系统的可靠性

## 6. 总结

HCCL任务下沉过程是GE实现分布式通信操作的核心流程，通过`HcclTaskInfo::Distribute()`和`HcomOpsKernelInfoStore::LoadTask()`两个核心函数，实现了从GE Runtime到HCOM引擎的任务传递和加载。

该流程设计考虑了模块化、资源管理、调试监控和容错设计等方面，确保了HCCL任务的高效、可靠执行。理解这一流程对于深入掌握GE的分布式计算能力和性能优化具有重要意义。

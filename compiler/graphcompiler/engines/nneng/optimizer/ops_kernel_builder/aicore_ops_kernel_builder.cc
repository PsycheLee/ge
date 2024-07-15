/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ops_kernel_builder/aicore_ops_kernel_builder.h"

#include "common/fe_log.h"
#include "common/op_tensor_utils.h"
#include "common/aicore_util_attr_define.h"
#include "common/aicore_util_constants.h"
#include "common/scope_allocator.h"
#include "common/util/op_info_util.h"
#include "param_calculate/tensorsize_calculator.h"
#include "ops_kernel_builder/task_builder/task_builder.h"
#include "ops_kernel_builder/task_builder/ffts_task_builder.h"
#include "ops_kernel_builder/task_builder/superkernel_task_builder.h"
#include "inc/ffts_param_calculator.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "register/graph_optimizer/fusion_common/unknown_shape_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "register/ops_kernel_builder_registry.h"
#include "register/op_ext_gentask_registry.h"
#include "register/op_ext_calc_param_registry.h"

namespace fe {
REGISTER_OPS_KERNEL_BUILDER(AI_CORE_NAME, AICoreOpsKernelBuilder);
REGISTER_OPS_KERNEL_BUILDER(VECTOR_CORE_NAME, AICoreOpsKernelBuilder);

AICoreOpsKernelBuilder::AICoreOpsKernelBuilder() {}

AICoreOpsKernelBuilder::~AICoreOpsKernelBuilder() {}

Status AICoreOpsKernelBuilder::Initialize(const std::map<std::string, std::string> &options) { return SUCCESS; }

Status AICoreOpsKernelBuilder::Finalize() { return SUCCESS; }

Status AICoreOpsKernelBuilder::CalcOpRunningParam(ge::Node &node) {
  ge::OpDescPtr op_desc_ptr = node.GetOpDesc();
  FE_LOGD("Begin to calculate input and output size of op [%s].", op_desc_ptr->GetName().c_str());

  if (TensorSizeCalculator::CalculateOpTensorSize(node.shared_from_this()) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][CalcOpRunningParam][Node %s, type %s] Fail to calculate running parameters.",
                    op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str());
    return FAILED;
  }

  if (node.GetOpDesc()->HasAttr(ge::ATTR_NAME_UNREGST_OPPATH)) {
    if (!ge::AttrUtils::SetInt(op_desc_ptr, FE_IMPLY_TYPE, EN_IMPL_HW_TBE)) {
      REPORT_FE_ERROR("[GenTask][CalcOpRunningParam][Node %s, type %s] Fail to set fe_impl_type!",
                      op_desc_ptr->GetName().c_str(), op_desc_ptr->GetType().c_str());
      return FAILED;
    }
  }
  if (op_desc_ptr->GetType() == OP_TYPE_ROIPOOLING || op_desc_ptr->GetType() == OP_TYPE_SSD_DETECTION_OUTPUT) {
    bool has_reuse_mem_attr = true;
    (void)ge::AttrUtils::SetBool(op_desc_ptr, kLxNoReuseMemFlag, has_reuse_mem_attr);
    FE_LOGD("op:%s set no_reuse_mem_flag true.", op_desc_ptr->GetName().c_str());
  }

  ge::NodePtr nodePtr = node.shared_from_this();
  FE_LOGD("[GenTask][CalcOpRunningParam] Node:%s start.", nodePtr->GetName().c_str());
  ge::OpDescPtr opDescPtr = nodePtr->GetOpDesc();
  FE_CHECK_NOTNULL(opDescPtr);
  if (UnknownShapeUtils::IsUnknownShapeOp(*opDescPtr)) {
    FE_LOGI("[GenTask][CalcOpRunningParam] Node: %s is unknown shape, This has to be static shape.",
            nodePtr->GetName().c_str());
    return SUCCESS;
  }
  if (CalcExtOpRunningParam(node) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][CalcOpRunningParam] CalcExtOpRunningParam failed.");
    return FAILED;
  }
  ffts::ThreadSliceMapPtr slice_info_ptr = nullptr;
  slice_info_ptr = opDescPtr->TryGetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr);
  if (slice_info_ptr == nullptr) {
    FE_LOGI("[GenTask][CalcOpRunningParam] There must have slice info in Node: %s.", nodePtr->GetName().c_str());
    return SUCCESS;
  }

  if (slice_info_ptr->thread_mode == 0) {
    FE_LOGI("[GenTask][CalcOpRunningParam] Node: %s This has to be auto thread mode.", nodePtr->GetName().c_str());
    return SUCCESS;
  }

  if (slice_info_ptr->slice_instance_num == 0) {
    REPORT_FE_ERROR("[GenTask][CalcOpRunningParam] Node: %s slice num is zero.",
                    nodePtr->GetName().c_str());
    return FAILED;
  }
  vector<vector<vector<int64_t>>> tensor_slice;
  vector<uint64_t> task_addr_offset;

  ffts::ParamCalculator::ConvertTensorSlice(slice_info_ptr->output_tensor_slice, tensor_slice);
  if (ffts::ParamCalculator::CalcAutoThreadOutput(nodePtr, tensor_slice, task_addr_offset,
                                                  slice_info_ptr->output_tensor_indexes) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][CalcOpRunningParam] Node: %s calculate thread output failed.",
                    nodePtr->GetName().c_str());
    return FAILED;
  }

  return SUCCESS;
}

Status AICoreOpsKernelBuilder::CalcExtOpRunningParam(ge::Node &node) {
  auto func = OpExtCalcParamRegistry::GetInstance().FindRegisterFunc(node.GetType());
  if (func == nullptr) {
    FE_LOGD("Node[%s] type[%s] do not register self op running param.", node.GetNamePtr(), node.GetTypePtr());
    return SUCCESS;
  }
  FE_LOGD("Node[%s] type[%s] calc self op running param.", node.GetNamePtr(), node.GetTypePtr());
  auto ret = func(node);
  if (ret != ge::SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateExtTask] Op[%s][%s] failed calc self op running param.",
                    node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  return SUCCESS;
}

Status GenerateExtTask(const ge::Node &node, ge::RunContext &context, std::vector<domi::TaskDef> &task_defs) {
  auto func = OpExtGenTaskRegistry::GetInstance().FindRegisterFunc(node.GetType());
  if (func == nullptr) {
    return SUCCESS;
  }
  FE_LOGD("Node[%s] type[%s] generate extra task.", node.GetNamePtr(), node.GetTypePtr());
  auto ret = func(node, context, task_defs);
  if (ret != ge::SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateExtTask] Op[%s][%s] failed gen extra task.",
                    node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  return SUCCESS;
}

Status AICoreOpsKernelBuilder::GenerateTask(const ge::Node &node, ge::RunContext &context,
                                            std::vector<domi::TaskDef> &tasks) {
  FE_LOGD("Begin to generate task for node[%s, %s].", node.GetName().c_str(), node.GetType().c_str());
  const ge::ComputeGraphPtr owner_graph = node.GetOwnerComputeGraph();
  FE_CHECK_NOTNULL(owner_graph);
  ge::OpDescPtr op_desc_ptr = node.GetOpDesc();

  // ffts task
  bool ffts_flag = false;
  (void)ge::AttrUtils::GetBool(op_desc_ptr, kTypeFFTSPlus, ffts_flag);
  if (ffts_flag || op_desc_ptr->HasAttr(ATTR_NAME_ALIAS_ENGINE_NAME)) {
    FftsTaskBuilder ffts_task_builder;
    return ffts_task_builder.GenerateFFTSPlusCtx(node, context, AI_CORE_NAME);
  }

  // superkernel task
  if (ScopeAllocator::HasSkpScopeAttr(op_desc_ptr)) {
    return SuperkernelTaskBuilder::GenerateKernelTask(node, context, tasks);
  }

  // memset and normal task
  if (TaskBuilder::GenerateKernelTask(node, context, tasks) != SUCCESS) {
    REPORT_FE_ERROR("[GenTask][GenerateTask] Op[%s][%s] failed gen task.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  return GenerateExtTask(node, context, tasks);
}
}  // namespace fe

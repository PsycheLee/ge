/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/load/model_manager/task_info/rts/model_exit_task_info.h"

#include "graph/load/model_manager/davinci_model.h"

namespace ge {
Status ModelExitTaskInfo::Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                               const PisToArgs &args, const PisToPersistentWorkspace &persistent_workspace,
                               const IowAddrs &iow_addrs) {
  GELOGI("InitModelExitTaskInfo Init Start.");
  (void)args;
  (void)persistent_workspace;
  (void)iow_addrs;
  GE_CHECK_NOTNULL(davinci_model);
  GE_CHK_STATUS_RET_NOLOG(SetStream(task_def.stream_id(), davinci_model->GetStreamList()));

  model_ = davinci_model->GetRtModelHandle();
  GELOGI("InitModelExitTaskInfo Init Success, model: %p, logic stream id: %u, stream: %p",
    model_, task_def.stream_id(), stream_);
  return SUCCESS;
}

Status ModelExitTaskInfo::Distribute() {
  GELOGI("ModelExitTaskInfo Distribute Start.");
  const rtError_t rt_ret = rtModelExit(model_, stream_);
  if (rt_ret != RT_ERROR_NONE) {
    REPORT_INNER_ERR_MSG("E19999", "Call rtModelExit failed, ret:%d", rt_ret);
    GELOGE(RT_FAILED, "[Call][RtModelExit] failed, ret:%d", rt_ret);
    return RT_ERROR_TO_GE_STATUS(rt_ret);
  }
  is_support_redistribute_ = true;
  GELOGI("ModelExitTaskInfo Distribute Success, stream: %p.", stream_);
  return SUCCESS;
}

REGISTER_TASK_INFO(RT_MODEL_TASK_MODEL_EXIT, ModelExitTaskInfo);
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "common/fe_gentask_utils.h"
#include "exe_graph/lowering/exe_res_generation_ctx_builder.h"
#include "register/op_impl_space_registry.h"
namespace fe {
Status GenerateOpExtTask(const ge::Node &node, std::vector<domi::TaskDef> &task_defs, bool &reg_flag) {
  const auto space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance()
                                  .GetDefaultSpaceRegistry(node.GetOpDesc()->GetOppImplVersion());
  if (space_registry == nullptr) {
    FE_LOGW("Get default space registry failed.");
    return SUCCESS;
  }
  auto funcs_ptr = space_registry->GetOpCtImpl(node.GetType());
  if (funcs_ptr == nullptr || funcs_ptr->gen_task == nullptr) {
    reg_flag = false;
    return SUCCESS;
  }
  reg_flag = true;
  FE_LOGD("Node[%s][%s] find new gen task func with ori task size:%zu.", node.GetNamePtr(), node.GetTypePtr(),
          task_defs.size());
  gert::ExeResGenerationCtxBuilder exe_ctx_builder;
  auto res_ptr_holder = exe_ctx_builder.CreateOpExeContext(const_cast<ge::Node&>(node));
  FE_CHECK_NOTNULL(res_ptr_holder);
  auto op_exe_res_ctx = reinterpret_cast<gert::ExeResGenerationContext *>(res_ptr_holder->context_);
  std::vector<std::vector<uint8_t>> serialize_tasks;
  for (const auto &task : task_defs) {
    size_t pb_size = task.ByteSizeLong();
    FE_CHECK(pb_size == 0U, FE_LOGE("pb_size is 0."), return FAILED);
    std::vector<uint8_t> pb_buff(pb_size, 0);
    FE_CHECK(task.SerializeToArray(pb_buff.data(), pb_size) != true, FE_LOGE("Serialize pb failed."), return FAILED);
    serialize_tasks.emplace_back(std::move(pb_buff));
  }
  if (funcs_ptr->gen_task(op_exe_res_ctx, serialize_tasks) != ge::GRAPH_SUCCESS) {
    FE_LOGE("Op[%s][%s] failed gen extra task.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  FE_LOGI("Node[%s][%s] after gen task size is:%zu.", node.GetNamePtr(), node.GetTypePtr(), serialize_tasks.size());
  FE_CHECK(serialize_tasks.size() == 0U, FE_LOGE("Serialize pb size is 0."), return FAILED);
  task_defs.clear();
  task_defs.reserve(serialize_tasks.size());
  for (const auto &serialize_task : serialize_tasks) {
    domi::TaskDef task;
    FE_CHECK(task.ParseFromArray(serialize_task.data(), serialize_task.size()) != true,
             FE_LOGE("Parse pb failed."), return FAILED);
    FE_LOGD("After gen task emplace type:%d.", task.type());
    task_defs.emplace_back(std::move(task));
  }
  return SUCCESS;
}
}

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/cast_reshard_task_handler.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
Status CastReshardTaskHandler::CreateReshardOp(OpDescPtr &op_desc) {
  GE_CHK_STATUS_RET(CreateOpDesc("cast" + GetNameSuffix(), CAST, op_desc), "Failed to create op");
  const auto *const cast_reshard_task = context_->GetCommTask()->cast_reshard_task.get();
  GE_CHECK_NOTNULL(cast_reshard_task);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(op_desc,
                                           CAST_ATTR_DST_TYPE,
                                           static_cast<int32_t>(cast_reshard_task->dst_type)),
                         FAILED, "Failed to set attr %s", CAST_ATTR_DST_TYPE.c_str());
  GELOGI("Cast reshard op [%s] created, dst type = %d",
         op_desc->GetName().c_str(),
         static_cast<int32_t>(cast_reshard_task->dst_type));
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

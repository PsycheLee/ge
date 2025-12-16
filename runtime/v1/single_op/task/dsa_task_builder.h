/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_SINGLE_OP_TASK_DSA_TASK_BUILDER_H_
#define GE_SINGLE_OP_TASK_DSA_TASK_BUILDER_H_

#include "single_op/task/op_task.h"
namespace ge {
using GetOpDescFunc = std::function<ge::Status(uint32_t, std::shared_ptr<ge::OpDesc> &)>;
class DsaTaskBuilder {
 public:
  static Status BuildDsaTask(const GetOpDescFunc &get_op_desc_func, const SingleOpModelParam &param,
                             const domi::TaskDef &task_def, OpTask *&op_task, const StreamResource &resource);
};
}  // namespace ge

#endif  // GE_SINGLE_OP_TASK_DSA_TASK_BUILDER_H

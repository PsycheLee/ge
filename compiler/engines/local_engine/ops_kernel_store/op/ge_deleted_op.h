/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GE_LOCAL_ENGINE_OPS_KERNEL_STORE_OP_GE_DELETED_OP_H_
#define GE_GE_LOCAL_ENGINE_OPS_KERNEL_STORE_OP_GE_DELETED_OP_H_

#include "engines/local_engine/ops_kernel_store/op/op.h"

namespace ge {
namespace ge_local {
class GE_FUNC_VISIBILITY GeDeletedOp : public Op {
 public:
  GeDeletedOp(const Node &node, RunContext &run_context);

  ~GeDeletedOp() override = default;

  GeDeletedOp &operator=(const GeDeletedOp &op) = delete;

  GeDeletedOp(const GeDeletedOp &op) = delete;

  /**
   *  @brief generate task.
   *  @return result
   */
  ge::Status Run() override;
};
}  // namespace ge_local
}  // namespace ge

#endif  // GE_GE_LOCAL_ENGINE_OPS_KERNEL_STORE_OP_GE_DELETED_OP_H_

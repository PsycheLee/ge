/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef _RTS_ENGINE_OP_MODELEXIT_OP_H_
#define _RTS_ENGINE_OP_MODELEXIT_OP_H_

#include "op.h"

namespace cce {
namespace runtime {
class ModelExitOp : public Op {
public:
    ModelExitOp(const ge::Node &node, ge::RunContext &runContext);

    ~ModelExitOp() override = default;

    ModelExitOp &operator=(const ModelExitOp &op) = delete;

    ModelExitOp(const ModelExitOp &op) = delete;

    /**
     *  @brief init param.
     *  @return SUCCESS: init success
     *          other: init failed
     */
    ge::Status Init() override;

    /**
     *  @brief generate task
     *  @return SUCCESS: run success
     *          other: run failed
     */
    ge::Status Run(vector<TaskDef> &tasks) override;
};
}  // namespace runtime
}  // namespace cce

#endif  // _RTS_ENGINE_OP_MODELEXIT_OP_H_

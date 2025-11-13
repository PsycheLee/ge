/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef _RTS_ENGINE_OP_SEND_NOTIFY_OP_H_
#define _RTS_ENGINE_OP_SEND_NOTIFY_OP_H_
#include "op.h"

namespace cce {
namespace runtime {
class SendNotifyOp : public Op {
public:
    SendNotifyOp(const ge::Node &node, ge::RunContext &runContext);

    ~SendNotifyOp() override = default;

    SendNotifyOp &operator=(const SendNotifyOp &op) = delete;

    SendNotifyOp(const SendNotifyOp &op) = delete;

    /**
     *  @brief init param for generate task
     *  @return SUCCESS init success
     *  @return other init failed
     */
    ge::Status Init() override;

    /**
     *  @brief generate task
     *  @return SUCCESS run success
     *  @return other run failed
     */
    ge::Status Run(vector<TaskDef> &tasks) override;

private:
    // logic notify id
    uint32_t notifyId_;
};
}  // namespace runtime
}  // namespace cce
#endif  // _RTS_ENGINE_OP_SEND_NOTIFY_OP_H_
/**
 * @file op_task.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef TRUNK_PROJ_OP_TASK_H
#define TRUNK_PROJ_OP_TASK_H

#include "types/acl_op.h"

namespace acl {
class OpTask {
public:
    virtual aclError ExecuteAsync(const int32_t numInputs,
                                  const aclDataBuffer *const inputs[],
                                  const int32_t numOutputs,
                                  aclDataBuffer *const outputs[],
                                  const aclrtStream stream) = 0;

    void SetArgs(std::unique_ptr<uint8_t[]> &&args, const uint32_t argSize);

protected:
    uint32_t argSize_ = 0U;
    std::unique_ptr<uint8_t[]> args_ = nullptr;
};

class TbeOpTask : public OpTask {
public:
    TbeOpTask(const void *const stubFunction, const uint32_t block);
    ~TbeOpTask() = default;

    aclError ExecuteAsync(const int32_t numInputs,
                          const aclDataBuffer *const inputs[],
                          const int32_t numOutputs,
                          aclDataBuffer *const outputs[],
                          const aclrtStream stream) override;

private:
    const void *stubFunc_;
    uint32_t blockDim_;
};
} // namespace acl
#endif // TRUNK_PROJ_OP_TASK_H

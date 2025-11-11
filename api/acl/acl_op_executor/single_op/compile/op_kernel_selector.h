/**
 * @file op_kernel_selector.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef TRUNK_PROJ_OP_KERNEL_SELECTOR_H
#define TRUNK_PROJ_OP_KERNEL_SELECTOR_H

#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <climits>

#include "types/acl_op.h"
#include "utils/acl_op_map.h"
#include "types/acl_op_executor_op_attr.h"

struct aclopKernelDesc {
    std::string kernelId;
    const void *stubFunc = nullptr; // no need for deallocating
    uint32_t blockDim = 0U;
    std::vector<size_t> workspaceSizes;
    std::string extendArgs;
    uint64_t timestamp = ULLONG_MAX;

    std::string opType;
    std::vector<aclTensorDesc> inputDescArr;
    std::vector<aclTensorDesc> outputDescArr;
    uint64_t seq = 0U;
    aclopAttr opAttr;
};

namespace acl {
using OpKernelDesc = aclopKernelDesc;

class OpKernelSelector {
public:
    ~OpKernelSelector() = default;
    static OpKernelSelector &GetInstance()
    {
        static OpKernelSelector instance;
        return instance;
    }

    bool HasSelectFunc(const std::string &opType) const;

    bool Register(const std::string &opType, aclopCompileFunc func);

    void Unregister(const std::string &opType);

    aclError SelectOpKernel(const AclOp &op);

    aclError GetOpKernelDesc(const AclOp &op, std::shared_ptr<OpKernelDesc> &desc);

    void SetMaxOpNum(const uint64_t maxOpNum);

private:
    OpKernelSelector();
    aclopCompileFunc GetSelectFunc(const std::string &opType);

    aclError InsertAclop2KernelDesc(const AclOp &op, const std::shared_ptr<OpKernelDesc> &desc) const;

    std::mutex mu_;
    std::map<std::string, aclopCompileFunc> selectors_;

    AclOpMap<std::shared_ptr<OpKernelDesc>> kernelDescMap_;
};
} // namespace acl

#endif // TRUNK_PROJ_OP_KERNEL_SELECTOR_H

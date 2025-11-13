/**
 * @file op_compile_processor.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef OP_COMPILE_PROCESSOR_H_
#define OP_COMPILE_PROCESSOR_H_

#include <mutex>

#include "types/acl_op.h"

struct aclGraphDumpOption {
    std::string stage;
};

namespace acl {
class OpCompileProcessor {
public:
    ~OpCompileProcessor();

    static OpCompileProcessor &GetInstance()
    {
        static OpCompileProcessor instance;
        return instance;
    }

    aclError OpCompile(AclOp &aclOp);
    aclError OpCompileAndDump(AclOp &aclOp, const char_t *const graphDumpPath,
        const aclGraphDumpOption *const dumpOpt) const;
    aclError SetCompileOpt(std::string &opt, std::string &value);
    aclError GetCompileOpt(const std::string &opt, std::string &value);
    aclError GetGlobalCompileOpts(std::map<std::string, std::string> &currentOptions);
    aclError SetCompileFlag(int32_t flag) const;
    aclError SetJitCompileFlag(int32_t flag) const;

private:
    OpCompileProcessor();

    aclError SetOption();

    aclError Init();

    bool isInit_ = false;
    std::mutex mutex_;

    std::map<std::string, std::string> globalCompileOpts{};
    std::mutex globalCompileOptsMutex;
};
} // namespace acl

#endif // OP_COMPILE_PROCESSOR_H_

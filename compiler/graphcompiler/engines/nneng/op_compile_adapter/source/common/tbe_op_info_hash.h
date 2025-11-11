/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2024. All rights reserved.
 * Description: tbe_op_info_hash.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TBE_OP_INFO_HASH_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TBE_OP_INFO_HASH_H_

#include "tensor_engine/tbe_op_info.h"

namespace te {
namespace fusion {
// Hash function for TbeInfo
struct HashTbeOpInfo {
    size_t operator()(const TbeOpInfo &tbeOpInfo) const;
    size_t operator()(const TbeOpInfoPtr &tbeOpInfo) const;
};

// EqualTo function for TbeOpInfo
struct EqualToTbeOpInfo {
    bool operator()(const TbeOpInfo &a, const TbeOpInfo &b) const;
    bool operator()(const TbeOpInfoPtr &a, const TbeOpInfoPtr &b) const;
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_TBE_OP_INFO_HASH_H_
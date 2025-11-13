/**
 * @file ge_tensor_cache.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2021. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ACL_OP_GE_TENSOR_CACHE_H
#define ACL_OP_GE_TENSOR_CACHE_H

#include <vector>
#include <mutex>
#include "graph/ge_tensor.h"
#include "graph/utils/attr_utils.h"
#include "graph/small_vector.h"
#include "graph/ascend_limits.h"

namespace acl {

inline void WrapGeShape(ge::GeShape &geShape,
    const ge::SmallVector<int64_t, static_cast<size_t>(ge::kDefaultMaxInputNum)> &dims)
{
    geShape.SetDimNum(dims.size());
    for (size_t i = 0U; i < dims.size(); ++i) {
        (void)geShape.SetDim(i, dims[i]);
    }
}

using GeTensorDescVecPtr = std::vector<ge::GeTensorDesc>*;

class GeTensorDescCache {
public:
    GeTensorDescCache() = default;
    ~GeTensorDescCache();
    // must use GetInstance when we need use this calss, otherwise memory error may happen
    static GeTensorDescCache& GetInstance();
    GeTensorDescVecPtr GetDescVecPtr(const size_t size);
    void ReleaseDescVecPtr(const GeTensorDescVecPtr ptr);
private:
    std::vector<GeTensorDescVecPtr> descCache_;
    std::mutex cacheMutex_;
};
} // namespace acl

#endif // ACL_OP_GE_TENSOR_CACHE_H

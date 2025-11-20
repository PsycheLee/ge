/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2023. All rights reserved.
 * Description: te_cache_manager.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_CACHE_TE_CACHE_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_CACHE_TE_CACHE_UTILS_H_

#include <string>
#include <map>
#include <vector>

namespace te {
namespace fusion {
class TeCacheUtils {
public:
    static FILE* LockAndOpenCacheFile(const std::string &cacheDirPath, const std::string &cacheKernelName);
    static void UnlockAndCloseCacheFile(FILE *fp);
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_CACHE_TE_CACHE_UTILS_H_

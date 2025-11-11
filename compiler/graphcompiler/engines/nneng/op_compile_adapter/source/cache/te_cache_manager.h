/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2023. All rights reserved.
 * Description: te_cache_manager.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_CACHE_TE_CACHE_MANAGER_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_CACHE_TE_CACHE_MANAGER_H_

#include <string>
#include <vector>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include "inc/te_fusion_types.h"

namespace te {
namespace fusion {
class TeCacheManager {
public:
    static TeCacheManager& Instance();
    bool Initialize();
    bool IsCacheEnable() const;
    CompileResultPtr MatchCompileCache(const std::string &kernelName, bool spkMode);
    bool SetCompileResult(const CompileResultPtr &compileResultPtr);
    PreCompileResultPtr MatchPreCompileCache(const std::string &kernelName);
    bool SetPreCompileResult(const std::string &kernelName, const PreCompileResultPtr &preCompileResultPtr);
    void CheckAndMakeCacheDir();
    void Finalize();

private:
    TeCacheManager() : cache_mode_(CompileCacheMode::Disable) {}
    ~TeCacheManager()
    {
        cache_mode_ = CompileCacheMode::Disable;
    }

    CompileResultPtr GetCompileResultFromCacheMap(const std::string &kernelName);
    void SetCompileResultIntoCacheMap(const std::string &kernelName, const CompileResultPtr &compileResultPtr);
    PreCompileResultPtr GetPreCompileResultFromCacheMap(const std::string &kernelName);
    void SetPreCompileResultIntoCacheMap(const std::string &kernelName, const PreCompileResultPtr &preCompileResultPtr);
    static bool CopyCompileRetIntoCacheDir(const CompileResultPtr &compileResultPtr,
                                           const std::string &cacheJsonFilePath, const std::string &cacheBinFilePath);
    static bool SavePreCompileRetIntoCacheDir(const PreCompileResultPtr &preCompileResultPtr,
                                              const std::string &jsonCachePath);

    static bool VerifyBinFileSha256(const CompileResultPtr &compileResultPtr);

    bool SetCacheDirPath();

private:
    CompileCacheMode cache_mode_;
    mutable std::mutex cache_param_mutex_;
    std::string cache_dir_path_;
    std::string cache_parent_dir_path_;
    mutable std::mutex compile_cache_mutex_;
    std::map<std::string, CompileResultPtr> compile_ret_cache_map_;
    mutable std::mutex precompile_cache_mutex_;
    std::map<std::string, PreCompileResultPtr> precompile_ret_cache_map_;
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_CACHE_TE_CACHE_MANAGER_H_
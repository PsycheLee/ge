/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2023. All rights reserved.
 * Description: prebuild_manager.h
 */

#ifndef TE_PREBUILD_MANAGER_H
#define TE_PREBUILD_MANAGER_H

#include <string>
#include <mutex>
#include <map>
#include <Python.h>
#include "inc/te_fusion_types.h"

namespace te {
namespace fusion {
class PreBuildManager {
public:
    PreBuildManager() {};
    ~PreBuildManager() {};

    static PreBuildManager& GetInstance();

    /**
     * @brief pre build tbe op
     * @return [out] bool
     */
    bool PreBuildTbeOpInner(TbeOpInfo &opinfo, uint64_t taskId, uint64_t graphId);

private:
    bool DoPrebuildOp(const OpBuildTaskPtr &opTask);

    void CheckOpImplMode(const TbeOpInfoPtr &tbeOpInfo);

    static bool NeedSkipPrebuild(const OpBuildTaskPtr &opTask, TbeOpInfo &tbeOpInfo);

    static bool CanReusePreBuildCache(const TbeOpInfoPtr &tbeOpInfoPtr, const OpBuildTaskPtr &opTask,
                                      OpBuildTaskResultPtr &opRes);
    static void UpdateOpTaskForPreBuildCache(const OpBuildTaskPtr &opTask, const OpBuildTaskResultPtr &opResPtr);
    static bool CanReusePreBuildDiskCache(const OpBuildTaskPtr &opTask);

    static bool SetPrebuildTargetsToCtx(const TbeOpInfo &tbeOpInfo, PyObject *contextDict);

private:
    mutable std::mutex opImplModeSupportedMapMutex_;
    std::map<std::string, bool> opImplModeSupportedMap_;
};
} // namespace fusion
} // namespace te
#endif
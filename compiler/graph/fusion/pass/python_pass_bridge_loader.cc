/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "python_pass_pybind_bridge.h"

#include <dlfcn.h>

#include <mutex>
#include <string>
#include <vector>

#include "ge/ge_api_types.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/scope_guard.h"
#include "graph_metadef/graph/utils/file_utils.h"
#include "pass_registry.h"
#include "python_pass_adapter.h"
#include "python_pass_bridge_c_api.h"
#include "python_pass_bridge_loader_detail.h"

namespace ge {
namespace fusion {
namespace {

using detail::BridgeLibraryCandidate;
using detail::PythonPassArtifactSet;
using detail::PythonRuntimeKey;
using detail::kPythonFusionPassBridgeLibName;

using detail::BaseName;
using detail::AppendMatchedArtifactCandidate;
using detail::BuildArtifactManifestCandidates;
using detail::BuildGePackageDirCandidates;
using detail::CheckLoadedPythonRuntimeKey;
using detail::CurrentPlatformTag;
using detail::DirName;
using detail::GetLoaderLibraryPathBySymbol;
using detail::JoinPath;
using detail::LoadArtifactManifest;
using detail::ResolveTargetPythonRuntimeKey;

std::string GetLoaderLibraryPath() {
  return GetLoaderLibraryPathBySymbol(reinterpret_cast<const void *>(&RegisterPythonPassesFromPlugin));
}

std::vector<BridgeLibraryCandidate> BuildPrebuiltBridgeLibraryCandidates(const PythonRuntimeKey &runtime_key,
                                                                         const std::string &loader_library_path) {
  std::vector<BridgeLibraryCandidate> candidates;
  if (runtime_key.python_tag.empty()) {
    GELOGI("Skip python pass prebuilt artifact selection because runtime python tag is unresolved.");
    return candidates;
  }

  const auto platform_tag = CurrentPlatformTag();
  for (const auto &manifest_path : BuildArtifactManifestCandidates(loader_library_path)) {
    PythonPassArtifactSet artifact;
    if (!LoadArtifactManifest(manifest_path, artifact)) {
      continue;
    }
    AppendMatchedArtifactCandidate(runtime_key, artifact, platform_tag, candidates);
  }
  return candidates;
}

std::vector<BridgeLibraryCandidate> BuildBridgeLibraryCandidates(const PythonRuntimeKey &runtime_key) {
  const auto loader_library_path = GetLoaderLibraryPath();
  std::vector<BridgeLibraryCandidate> candidates =
      BuildPrebuiltBridgeLibraryCandidates(runtime_key, loader_library_path);
  if (!loader_library_path.empty()) {
    candidates.push_back(BridgeLibraryCandidate{
        JoinPath(DirName(loader_library_path), kPythonFusionPassBridgeLibName),
        "",
        "",
    });
  }
  candidates.push_back(BridgeLibraryCandidate{kPythonFusionPassBridgeLibName, "", ""});
  return candidates;
}

bool RegisterPythonPassFromBridge(const PythonPassDescriptor *pass_desc,
                                            const PythonFusionPassCallbacks *callbacks) {
  if ((pass_desc == nullptr) || (callbacks == nullptr)) {
    return false;
  }
  return RegisterPythonPass(*pass_desc, *callbacks);
}

class PythonFusionPassBridgeLoader {
 public:
  static PythonFusionPassBridgeLoader &GetInstance() {
    static PythonFusionPassBridgeLoader loader;
    return loader;
  }

  Status Register() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto ret = EnsureLoaded();
    if (ret != SUCCESS) {
      return ret;
    }
    static constexpr PythonFusionPassRegistrar kRegistrar = {
        &RegisterPythonPassFromBridge,
    };
    GELOGI("Register python passes with bridge library[%s].", loaded_path_.c_str());
    return api_->register_passes(&kRegistrar);
  }

  void Unload() {
    std::lock_guard<std::mutex> lock(mutex_);
    GELOGI("Unload python passes with bridge library[%s], keep bridge loaded for process reuse.",
           loaded_path_.c_str());
    if ((api_ != nullptr) && (api_->reset_bridge_state != nullptr)) {
      api_->reset_bridge_state();
    }
    // 这里只清理本轮 Python pass 注册态与 C++ runtime 状态，
    // 不接管进程级 Python 解释器生命周期，也不热卸载 bridge so。
    ClearPythonPassRuntimeRegistry();
    PassRegistry::GetInstance().ClearPythonPasses();
  }

  void ShutdownForProcess() {
    std::lock_guard<std::mutex> lock(mutex_);
    GELOGI("Shutdown python pass bridge for process, current library[%s].", loaded_path_.c_str());
    if ((api_ != nullptr) && (api_->shutdown_bridge != nullptr)) {
      api_->shutdown_bridge();
    }
    // 进程级 shutdown 后再显式 dlclose bridge so，
    // 既满足资源释放要求，也避免每轮业务 Unload 都热卸载 bridge。
    api_ = nullptr;
    if (handle_ != nullptr) {
      if (dlclose(handle_) != 0) {
        GELOGW("Close python pass bridge library failed: %s", dlerror());
      }
      handle_ = nullptr;
    }
    loaded_path_.clear();
  }

 private:
  static const PythonFusionPassBridgeApi *ResolveApi(void *handle, const std::string &real_path,
                                                     const BridgeLibraryCandidate &candidate) {
    auto *get_api = reinterpret_cast<const PythonFusionPassBridgeApi *(*)()>(
        dlsym(handle, kPythonFusionPassBridgeGetApiSymbol));
    if (get_api == nullptr) {
      GELOGW("Get python pass bridge api symbol failed from [%s]: %s",
             real_path.c_str(), dlerror());
      return nullptr;
    }
    const auto *api = get_api();
    if ((api == nullptr) || (api->abi_version != kPythonFusionPassBridgeAbiVersion) ||
        (api->set_artifact_config == nullptr) || (api->register_passes == nullptr) ||
        (api->reset_bridge_state == nullptr) || (api->shutdown_bridge == nullptr)) {
      GELOGW("Python pass bridge api is invalid from [%s].", real_path.c_str());
      return nullptr;
    }
    const PythonFusionPassBridgeArtifactConfig artifact_config = {
        candidate.artifact_root.empty() ? nullptr : candidate.artifact_root.c_str(),
        candidate.native_module_path.empty() ? nullptr : candidate.native_module_path.c_str(),
    };
    if (api->set_artifact_config(&artifact_config) != SUCCESS) {
      GELOGW("Set python pass bridge artifact config failed from [%s].", real_path.c_str()); return nullptr;
    }
    return api;
  }

  static bool TryLoadCandidate(const BridgeLibraryCandidate &candidate,
                        const PythonRuntimeKey &runtime_key,
                        void *&out_handle, const PythonFusionPassBridgeApi *&out_api,
                        std::string &out_path) {
    const auto real_path = RealPath(candidate.bridge_path.c_str());
    if (real_path.empty()) {
      GELOGI("Skip loading python pass bridge candidate[%s] because real path is invalid.",
             candidate.bridge_path.c_str());
      return false;
    }
    // bridge 会把 libpython 一并拉起并嵌入 CPython。这里使用 RTLD_GLOBAL，
    // 这样 embedded interpreter 后续导入标准库或 native extension 时，
    // 才能从已加载的 libpython 中继续解析 Python C-API 符号。
    void *handle = dlopen(real_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
      GELOGI("Skip loading python pass bridge candidate[%s]: %s",
             real_path.c_str(), dlerror());
      return false;
    }
    GE_DISMISSABLE_GUARD(dl_guard, [&handle]() { (void)dlclose(handle); });
    if (!CheckLoadedPythonRuntimeKey(runtime_key, real_path)) { return false; }
    const auto *api = ResolveApi(handle, real_path, candidate);
    if (api == nullptr) { return false; }
    GE_DISMISS_GUARD(dl_guard);
    out_handle = handle;
    out_api = api;
    out_path = real_path;
    return true;
  }

  Status EnsureLoaded() {
    if (api_ != nullptr) {
      GELOGI("Reuse already loaded python pass bridge library[%s].", loaded_path_.c_str());
      return SUCCESS;
    }

    const auto runtime_key = ResolveTargetPythonRuntimeKey();
    GELOGI("Python pass runtime key before loading bridge: %s.", runtime_key.ToString().c_str());
    const auto candidates = BuildBridgeLibraryCandidates(runtime_key);
    for (const auto &candidate : candidates) {
      void *handle = nullptr;
      const PythonFusionPassBridgeApi *api = nullptr;
      std::string loaded_path;
      if (TryLoadCandidate(candidate, runtime_key, handle, api, loaded_path)) {
        handle_ = handle;
        api_ = api;
        loaded_path_ = loaded_path;
        GELOGI("Load python pass bridge from [%s] success.", loaded_path_.c_str());
        return SUCCESS;
      }
    }
    GELOGE(FAILED, "Load python pass bridge library failed.");
    return FAILED;
  }

  std::mutex mutex_;
  void *handle_{nullptr};
  const PythonFusionPassBridgeApi *api_{nullptr};
  std::string loaded_path_;
};
}  // namespace

Status RegisterPythonPassesFromPlugin() {
  return PythonFusionPassBridgeLoader::GetInstance().Register();
}

void UnloadPythonPasses() {
  PythonFusionPassBridgeLoader::GetInstance().Unload();
}

void ShutdownPythonPassesForProcess() {
  PythonFusionPassBridgeLoader::GetInstance().ShutdownForProcess();
}
}  // namespace fusion
}  // namespace ge

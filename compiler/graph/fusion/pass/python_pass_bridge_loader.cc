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

#include <dirent.h>
#include <dlfcn.h>
#include <sys/utsname.h>

#include <cctype>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "ge/ge_api_types.h"
#include "framework/common/debug/ge_log.h"
#include "graph_metadef/graph/utils/file_utils.h"
#include "pass_registry.h"
#include "python_pass_adapter.h"
#include "python_pass_bridge_c_api.h"

namespace ge {
namespace fusion {
namespace {
constexpr const char *kPythonFusionPassBridgeLibName = "libge_python_pass_bridge.so";
constexpr const char *kArtifactManifestName = "manifest.json";
constexpr const char *kGePackageRelativePath = "python/site-packages/ge";
constexpr const char *kPythonPassArtifactsRelativePath = "passes/python_pass_artifacts";
constexpr const char *kPyIsInitializedSymbol = "Py_IsInitialized";
constexpr const char *kPyGetVersionSymbol = "Py_GetVersion";
constexpr const char *kPythonRuntimeProbeScript =
    " -c \"import sys; print('cp%d%d' % sys.version_info[:2]); print(sys.version.split()[0])\" 2>/dev/null";

struct BridgeLibraryCandidate {
  std::string bridge_path;
  std::string artifact_root;
  std::string native_module_path;
};

struct PythonPassArtifactSet {
  std::string root;
  std::string manifest_path;
  std::string python_tag;
  std::string platform;
  uint32_t bridge_abi{0U};
  std::string bridge_path;
  std::string native_module_path;
};

struct PythonRuntimeKey {
  bool has_python_symbols{false};
  bool is_initialized{false};
  std::string python_tag;
  std::string version;
  std::string source;

  std::string ToString() const {
    if (python_tag.empty() && version.empty()) {
      return source.empty() ? "unresolved" : source;
    }
    return "source[" + (source.empty() ? "unknown" : source) + "], python_tag[" +
           (python_tag.empty() ? "unknown" : python_tag) + "], initialized[" +
           (is_initialized ? "1" : "0") + "], version[" + version + "]";
  }
};

bool ParseLeadingNumber(const char *&cursor, int &value) {
  if ((cursor == nullptr) || (std::isdigit(static_cast<unsigned char>(*cursor)) == 0)) {
    return false;
  }
  int result = 0;
  while (std::isdigit(static_cast<unsigned char>(*cursor)) != 0) {
    result = (result * 10) + (*cursor - '0');
    ++cursor;
  }
  value = result;
  return true;
}

std::string ParsePythonTag(const char *version) {
  if (version == nullptr) {
    return "";
  }
  const char *cursor = version;
  int major = 0;
  int minor = 0;
  if (!ParseLeadingNumber(cursor, major) || (*cursor != '.')) {
    return "";
  }
  ++cursor;
  if (!ParseLeadingNumber(cursor, minor)) {
    return "";
  }
  return "cp" + std::to_string(major) + std::to_string(minor);
}

PythonRuntimeKey ResolveLoadedPythonRuntimeKey() {
  using PyIsInitializedFn = int (*)();
  using PyGetVersionFn = const char *(*)();
  auto *py_is_initialized = reinterpret_cast<PyIsInitializedFn>(dlsym(RTLD_DEFAULT, kPyIsInitializedSymbol));
  auto *py_get_version = reinterpret_cast<PyGetVersionFn>(dlsym(RTLD_DEFAULT, kPyGetVersionSymbol));
  PythonRuntimeKey runtime_key;
  runtime_key.has_python_symbols = (py_is_initialized != nullptr) && (py_get_version != nullptr);
  if (!runtime_key.has_python_symbols) {
    runtime_key.source = "unresolved(no loaded Py_* symbols)";
    return runtime_key;
  }
  runtime_key.source = "loaded Py_* symbols";
  runtime_key.is_initialized = (py_is_initialized() != 0);
  const char *version = py_get_version();
  runtime_key.version = (version == nullptr) ? "" : version;
  runtime_key.python_tag = ParsePythonTag(version);
  return runtime_key;
}

std::string FirstLine(const std::string &content) {
  const auto pos = content.find('\n');
  return (pos == std::string::npos) ? content : content.substr(0U, pos);
}

std::string SecondLine(const std::string &content) {
  const auto first_end = content.find('\n');
  if (first_end == std::string::npos) {
    return "";
  }
  const auto second_end = content.find('\n', first_end + 1U);
  if (second_end == std::string::npos) {
    return content.substr(first_end + 1U);
  }
  return content.substr(first_end + 1U, second_end - first_end - 1U);
}

bool ReadCommandOutput(const std::string &command, std::string &output) {
  FILE *fp = popen(command.c_str(), "r");
  if (fp == nullptr) {
    return false;
  }
  char buffer[256] = {0};
  while (fgets(buffer, sizeof(buffer), fp) != nullptr) {
    output += buffer;
  }
  const auto ret = pclose(fp);
  return (ret == 0) && (!output.empty());
}

bool ProbePythonRuntimeFromCommand(const char *python_command, PythonRuntimeKey &runtime_key) {
  std::string output;
  if (!ReadCommandOutput(std::string(python_command) + kPythonRuntimeProbeScript, output)) {
    return false;
  }
  const auto python_tag = FirstLine(output);
  if (python_tag.empty()) {
    return false;
  }
  runtime_key = PythonRuntimeKey {};
  runtime_key.python_tag = python_tag;
  runtime_key.version = SecondLine(output);
  runtime_key.source = std::string("PATH command[") + python_command + "]";
  return true;
}

PythonRuntimeKey ResolveTargetPythonRuntimeKey() {
  auto runtime_key = ResolveLoadedPythonRuntimeKey();
  if (!runtime_key.python_tag.empty()) {
    return runtime_key;
  }
  PythonRuntimeKey probed_key;
  if (ProbePythonRuntimeFromCommand("python3", probed_key) || ProbePythonRuntimeFromCommand("python", probed_key)) {
    return probed_key;
  }
  return runtime_key;
}

bool CheckLoadedPythonRuntimeKey(const PythonRuntimeKey &expected_key, const std::string &bridge_path) {
  const auto loaded_key = ResolveLoadedPythonRuntimeKey();
  GELOGI("Python pass runtime key after loading bridge candidate[%s]: %s.",
         bridge_path.c_str(), loaded_key.ToString().c_str());
  if (expected_key.python_tag.empty() || loaded_key.python_tag.empty()) {
    return true;
  }
  if (loaded_key.python_tag == expected_key.python_tag) {
    return true;
  }
  GELOGW("Loaded python pass bridge[%s] resolved python tag[%s], but expected[%s].",
         bridge_path.c_str(), loaded_key.python_tag.c_str(), expected_key.python_tag.c_str());
  return false;
}

std::string DirName(const std::string &path) {
  const auto pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0U) {
    return "/";
  }
  return path.substr(0U, pos);
}

std::string BaseName(const std::string &path) {
  const auto pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return path;
  }
  return path.substr(pos + 1U);
}

std::string JoinPath(const std::string &dir, const std::string &name) {
  if (dir.empty()) {
    return name;
  }
  if (dir.back() == '/') {
    return dir + name;
  }
  return dir + "/" + name;
}

std::string CurrentPlatformTag() {
  struct utsname uts {};
  if ((uname(&uts) != 0) || (uts.machine[0] == '\0')) {
    return "linux-unknown";
  }
  return "linux-" + std::string(uts.machine);
}

bool ReadTextFile(const std::string &file_path, std::string &content) {
  const auto real_path = RealPath(file_path.c_str());
  if (real_path.empty()) {
    return false;
  }
  std::ifstream input(real_path);
  if (!input.is_open()) {
    return false;
  }
  content.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
  return true;
}

bool GetJsonString(const nlohmann::json &json_obj, const char *field_name, std::string &value) {
  const auto iter = json_obj.find(field_name);
  if ((iter == json_obj.end()) || (!iter->is_string())) {
    return false;
  }
  value = iter->get<std::string>();
  return !value.empty();
}

bool GetJsonUint32(const nlohmann::json &json_obj, const char *field_name, uint32_t &value) {
  const auto iter = json_obj.find(field_name);
  if ((iter == json_obj.end()) || (!iter->is_number_unsigned())) {
    return false;
  }
  value = iter->get<uint32_t>();
  return true;
}

bool LoadArtifactManifest(const std::string &manifest_path, PythonPassArtifactSet &artifact) {
  std::string manifest_content;
  if (!ReadTextFile(manifest_path, manifest_content)) {
    GELOGI("Skip python pass artifact manifest[%s] because it cannot be read.", manifest_path.c_str());
    return false;
  }

  nlohmann::json manifest;
  try {
    manifest = nlohmann::json::parse(manifest_content);
  } catch (const nlohmann::json::exception &err) {
    GELOGW("Skip python pass artifact manifest[%s] because json parse failed: %s",
           manifest_path.c_str(), err.what());
    return false;
  }

  const auto real_manifest_path = RealPath(manifest_path.c_str());
  artifact = PythonPassArtifactSet {};
  artifact.manifest_path = real_manifest_path;
  artifact.root = DirName(real_manifest_path);
  std::string bridge_rel_path;
  std::string native_rel_path;
  if (!GetJsonString(manifest, "python_tag", artifact.python_tag) ||
      !GetJsonString(manifest, "platform", artifact.platform) ||
      !GetJsonUint32(manifest, "bridge_abi", artifact.bridge_abi)) {
    GELOGW("Skip python pass artifact manifest[%s] because required fields are missing.", manifest_path.c_str());
    return false;
  }
  const auto artifact_iter = manifest.find("artifacts");
  if ((artifact_iter == manifest.end()) || (!artifact_iter->is_object()) ||
      !GetJsonString(*artifact_iter, "bridge", bridge_rel_path) ||
      !GetJsonString(*artifact_iter, "native", native_rel_path)) {
    GELOGW("Skip python pass artifact manifest[%s] because artifact paths are invalid.", manifest_path.c_str());
    return false;
  }

  artifact.bridge_path = RealPath(JoinPath(artifact.root, bridge_rel_path).c_str());
  artifact.native_module_path = RealPath(JoinPath(artifact.root, native_rel_path).c_str());
  if (artifact.bridge_path.empty() || artifact.native_module_path.empty()) {
    GELOGW("Skip python pass artifact manifest[%s] because bridge or native artifact is missing.",
           manifest_path.c_str());
    return false;
  }
  return true;
}

void AppendManifestCandidatesFromRoot(const std::string &root_path, std::vector<std::string> &manifest_paths) {
  const auto real_root = RealPath(root_path.c_str());
  if (real_root.empty()) {
    GELOGI("Skip python pass artifact path[%s] because real path is invalid.", root_path.c_str());
    return;
  }

  const auto root_manifest_path = JoinPath(real_root, kArtifactManifestName);
  if (!RealPath(root_manifest_path.c_str()).empty()) {
    manifest_paths.emplace_back(root_manifest_path);
  }

  DIR *dir = opendir(real_root.c_str());
  if (dir == nullptr) {
    return;
  }
  while (true) {
    const auto *entry = readdir(dir);
    if (entry == nullptr) {
      break;
    }
    const std::string name = entry->d_name;
    if ((name == ".") || (name == "..")) {
      continue;
    }
    const auto child_manifest_path = JoinPath(JoinPath(real_root, name), kArtifactManifestName);
    if (!RealPath(child_manifest_path.c_str()).empty()) {
      manifest_paths.emplace_back(child_manifest_path);
    }
  }
  (void)closedir(dir);
}

void AppendUniquePath(const std::string &path, std::vector<std::string> &paths) {
  const auto real_path = RealPath(path.c_str());
  if (real_path.empty()) {
    return;
  }
  for (const auto &existing_path : paths) {
    if (existing_path == real_path) {
      return;
    }
  }
  paths.emplace_back(real_path);
}

std::string GetLoaderLibraryPath() {
  Dl_info dl_info{};
  if ((dladdr(reinterpret_cast<void *>(&RegisterPythonPassesFromPlugin), &dl_info) == 0) ||
      (dl_info.dli_fname == nullptr) || (dl_info.dli_fname[0] == '\0')) {
    return "";
  }
  const auto real_path = RealPath(dl_info.dli_fname);
  return real_path.empty() ? std::string(dl_info.dli_fname) : real_path;
}

std::vector<std::string> BuildGePackageDirCandidates(const std::string &loader_library_path) {
  std::vector<std::string> ge_package_dirs;
  if (loader_library_path.empty()) {
    return ge_package_dirs;
  }

  const auto lib_dir = DirName(loader_library_path);
  const auto install_root = DirName(lib_dir);
  AppendUniquePath(JoinPath(install_root, kGePackageRelativePath), ge_package_dirs);
  if (BaseName(lib_dir) == "_capi") {
    AppendUniquePath(DirName(lib_dir), ge_package_dirs);
  }
  if (BaseName(lib_dir) == "ge") {
    AppendUniquePath(lib_dir, ge_package_dirs);
  }
  return ge_package_dirs;
}

std::vector<std::string> BuildArtifactManifestCandidates(const std::string &loader_library_path) {
  std::vector<std::string> manifest_paths;
  for (const auto &ge_package_dir : BuildGePackageDirCandidates(loader_library_path)) {
    AppendManifestCandidatesFromRoot(JoinPath(ge_package_dir, kPythonPassArtifactsRelativePath), manifest_paths);
  }
  return manifest_paths;
}

void AppendMatchedArtifactCandidate(const PythonRuntimeKey &runtime_key, const PythonPassArtifactSet &artifact,
                                    const std::string &platform_tag,
                                    std::vector<BridgeLibraryCandidate> &candidates) {
  if (artifact.python_tag != runtime_key.python_tag) {
    GELOGI("Skip python pass artifact[%s] because python tag[%s] does not match runtime[%s].",
           artifact.root.c_str(), artifact.python_tag.c_str(), runtime_key.python_tag.c_str());
    return;
  }
  if (artifact.platform != platform_tag) {
    GELOGI("Skip python pass artifact[%s] because platform[%s] does not match runtime[%s].",
           artifact.root.c_str(), artifact.platform.c_str(), platform_tag.c_str());
    return;
  }
  if (artifact.bridge_abi != kPythonFusionPassBridgeAbiVersion) {
    GELOGI("Skip python pass artifact[%s] because bridge abi[%u] does not match runtime[%u].",
           artifact.root.c_str(), artifact.bridge_abi, kPythonFusionPassBridgeAbiVersion);
    return;
  }
  candidates.push_back(BridgeLibraryCandidate{
      artifact.bridge_path,
      artifact.root,
      artifact.native_module_path,
  });
  GELOGI("Found matching python pass artifact set root[%s], bridge[%s], native[%s].",
         artifact.root.c_str(), artifact.bridge_path.c_str(), artifact.native_module_path.c_str());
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
      GELOGW("Set python pass bridge artifact config failed from [%s].", real_path.c_str());
      return nullptr;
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
    if (!CheckLoadedPythonRuntimeKey(runtime_key, real_path)) {
      (void)dlclose(handle);
      return false;
    }
    const auto *api = ResolveApi(handle, real_path, candidate);
    if (api == nullptr) {
      (void)dlclose(handle);
      return false;
    }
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

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "python_fusion_base_pass_adapter.h"

#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "framework/common/debug/ge_log.h"

namespace ge {
namespace fusion {
namespace {
struct PythonFusionBasePassRuntimeEntry {
  explicit PythonFusionBasePassRuntimeEntry(PythonPassDescriptor desc, PythonFusionBasePassCallbacks cb)
      : pass_desc(std::move(desc)), callbacks(cb) {}

  PythonPassDescriptor pass_desc;
  PythonFusionBasePassCallbacks callbacks;
  void *holder{nullptr};
  size_t adapter_ref_count{0U};
  std::recursive_mutex mutex;
};

class PythonFusionBasePassRuntimeRegistryImpl {
 public:
  bool Register(const PythonPassDescriptor &pass_desc, const PythonFusionBasePassCallbacks &callbacks) {
    if ((pass_desc.kind != PythonPassKind::kFusionBase) || (!callbacks.IsValid())) {
      GELOGW("Register python fusion base runtime failed, holder key[%s].", pass_desc.holder_key.c_str());
      return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (holder_key_2_runtime_entry_.find(pass_desc.holder_key) != holder_key_2_runtime_entry_.cend()) {
      GELOGI("Python fusion base runtime holder key [%s] has already registered.", pass_desc.holder_key.c_str());
      return false;
    }

    holder_key_2_runtime_entry_.emplace(
        pass_desc.holder_key, std::make_shared<PythonFusionBasePassRuntimeEntry>(pass_desc, callbacks));
    return true;
  }

  bool Unregister(const std::string &holder_key) {
    const std::lock_guard<std::mutex> map_lock(mutex_);
    const auto iter = holder_key_2_runtime_entry_.find(holder_key);
    if (iter == holder_key_2_runtime_entry_.cend()) {
      return false;
    }
    const auto &runtime_entry = iter->second;
    std::lock_guard<std::recursive_mutex> runtime_lock(runtime_entry->mutex);
    if (runtime_entry->adapter_ref_count != 0U) {
      GELOGW("Python fusion base runtime holder key [%s] is still in use.", holder_key.c_str());
      return false;
    }
    DestroyHolder(runtime_entry);
    holder_key_2_runtime_entry_.erase(iter);
    return true;
  }

  bool Acquire(const PythonPassDescriptor &pass_desc) {
    auto runtime_entry = Get(pass_desc.holder_key);
    if (runtime_entry == nullptr) {
      GELOGW("Acquire python fusion base runtime failed because holder key [%s] is not registered.",
             pass_desc.holder_key.c_str());
      return false;
    }

    std::lock_guard<std::recursive_mutex> lock(runtime_entry->mutex);
    if ((runtime_entry->holder == nullptr) && (!CreateHolder(runtime_entry))) {
      return false;
    }
    ++runtime_entry->adapter_ref_count;
    return true;
  }

  void Release(const PythonPassDescriptor &pass_desc) {
    auto runtime_entry = Get(pass_desc.holder_key);
    if (runtime_entry == nullptr) {
      return;
    }

    std::lock_guard<std::recursive_mutex> lock(runtime_entry->mutex);
    if (runtime_entry->adapter_ref_count == 0U) {
      return;
    }
    --runtime_entry->adapter_ref_count;
    if (runtime_entry->adapter_ref_count == 0U) {
      DestroyHolder(runtime_entry);
    }
  }

  Status Run(const PythonPassDescriptor &pass_desc, GraphPtr &graph, CustomPassContext &pass_context) {
    auto runtime_entry = Get(pass_desc.holder_key);
    if (runtime_entry == nullptr) {
      pass_context.SetErrorMessage("python fusion base runtime is not registered");
      return FAILED;
    }

    std::lock_guard<std::recursive_mutex> lock(runtime_entry->mutex);
    if ((runtime_entry->holder == nullptr) && (!CreateHolder(runtime_entry))) {
      pass_context.SetErrorMessage("python fusion base holder create failed");
      return FAILED;
    }
    if (runtime_entry->callbacks.run == nullptr) {
      pass_context.SetErrorMessage("python fusion base run callback is null");
      return FAILED;
    }
    return runtime_entry->callbacks.run(runtime_entry->holder, graph, pass_context);
  }

  void Clear() {
    std::vector<std::shared_ptr<PythonFusionBasePassRuntimeEntry>> runtime_entries;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (const auto &item : holder_key_2_runtime_entry_) {
        runtime_entries.emplace_back(item.second);
      }
      holder_key_2_runtime_entry_.clear();
    }

    for (const auto &runtime_entry : runtime_entries) {
      std::lock_guard<std::recursive_mutex> lock(runtime_entry->mutex);
      runtime_entry->adapter_ref_count = 0U;
      DestroyHolder(runtime_entry);
    }
  }

 private:
  std::shared_ptr<PythonFusionBasePassRuntimeEntry> Get(const std::string &holder_key) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto iter = holder_key_2_runtime_entry_.find(holder_key);
    if (iter == holder_key_2_runtime_entry_.cend()) {
      return nullptr;
    }
    return iter->second;
  }

  bool CreateHolder(const std::shared_ptr<PythonFusionBasePassRuntimeEntry> &runtime_entry) const {
    if (runtime_entry->callbacks.create == nullptr) {
      return false;
    }

    runtime_entry->holder = runtime_entry->callbacks.create(&runtime_entry->pass_desc);
    if (runtime_entry->holder == nullptr) {
      GELOGW("Create python fusion base holder failed, pass name[%s].",
             runtime_entry->pass_desc.pass_name.c_str());
      return false;
    }
    return true;
  }

  void DestroyHolder(const std::shared_ptr<PythonFusionBasePassRuntimeEntry> &runtime_entry) const {
    if ((runtime_entry->holder == nullptr) || (runtime_entry->callbacks.destroy == nullptr)) {
      runtime_entry->holder = nullptr;
      return;
    }
    runtime_entry->callbacks.destroy(runtime_entry->holder);
    runtime_entry->holder = nullptr;
  }

  std::mutex mutex_;
  std::map<std::string, std::shared_ptr<PythonFusionBasePassRuntimeEntry>> holder_key_2_runtime_entry_;
};

PythonFusionBasePassRuntimeRegistryImpl &GetPythonFusionBasePassRuntimeRegistryImpl() {
  static PythonFusionBasePassRuntimeRegistryImpl runtime_registry;
  return runtime_registry;
}
}  // namespace

struct PythonFusionBasePassAdapter::Impl {
  explicit Impl(PythonPassDescriptor desc) : pass_desc(std::move(desc)) {}

  PythonPassDescriptor pass_desc;
  bool valid{false};
};

PythonFusionBasePassRuntimeRegistry &PythonFusionBasePassRuntimeRegistry::GetInstance() {
  static PythonFusionBasePassRuntimeRegistry runtime_registry;
  return runtime_registry;
}

bool PythonFusionBasePassRuntimeRegistry::Register(const PythonPassDescriptor &pass_desc,
                                                   const PythonFusionBasePassCallbacks &callbacks) {
  return GetPythonFusionBasePassRuntimeRegistryImpl().Register(pass_desc, callbacks);
}

bool PythonFusionBasePassRuntimeRegistry::Unregister(const std::string &holder_key) {
  return GetPythonFusionBasePassRuntimeRegistryImpl().Unregister(holder_key);
}

bool PythonFusionBasePassRuntimeRegistry::Acquire(const PythonPassDescriptor &pass_desc) {
  return GetPythonFusionBasePassRuntimeRegistryImpl().Acquire(pass_desc);
}

void PythonFusionBasePassRuntimeRegistry::Release(const PythonPassDescriptor &pass_desc) {
  GetPythonFusionBasePassRuntimeRegistryImpl().Release(pass_desc);
}

Status PythonFusionBasePassRuntimeRegistry::Run(const PythonPassDescriptor &pass_desc, GraphPtr &graph,
                                                CustomPassContext &pass_context) {
  return GetPythonFusionBasePassRuntimeRegistryImpl().Run(pass_desc, graph, pass_context);
}

void PythonFusionBasePassRuntimeRegistry::Clear() {
  GetPythonFusionBasePassRuntimeRegistryImpl().Clear();
}

PythonFusionBasePassAdapter::PythonFusionBasePassAdapter(const PythonPassDescriptor &pass_desc)
    : impl_(new (std::nothrow) Impl(pass_desc)) {
  if (impl_ == nullptr) {
    return;
  }
  impl_->valid = PythonFusionBasePassRuntimeRegistry::GetInstance().Acquire(impl_->pass_desc);
}

PythonFusionBasePassAdapter::~PythonFusionBasePassAdapter() {
  if ((impl_ != nullptr) && impl_->valid) {
    PythonFusionBasePassRuntimeRegistry::GetInstance().Release(impl_->pass_desc);
  }
}

Status PythonFusionBasePassAdapter::Run(GraphPtr &graph, CustomPassContext &pass_context) {
  if ((impl_ == nullptr) || (!impl_->valid)) {
    pass_context.SetErrorMessage("python fusion base adapter is invalid");
    return FAILED;
  }
  return PythonFusionBasePassRuntimeRegistry::GetInstance().Run(impl_->pass_desc, graph, pass_context);
}

bool PythonFusionBasePassAdapter::IsValid() const {
  return (impl_ != nullptr) && impl_->valid;
}

FusionBasePass *CreatePythonFusionBasePassAdapter() {
  PythonPassDescriptor pass_desc;
  if (!PassRegistry::GetInstance().ResolveCurrentPythonPassDescriptor(pass_desc)) {
    GELOGW("Create python fusion base adapter failed because current python pass descriptor is missing.");
    return nullptr;
  }
  if (pass_desc.kind != PythonPassKind::kFusionBase) {
    GELOGW("Create python fusion base adapter failed because pass kind[%u] is unsupported.",
           static_cast<uint32_t>(pass_desc.kind));
    return nullptr;
  }

  auto *adapter = new (std::nothrow) PythonFusionBasePassAdapter(pass_desc);
  if ((adapter == nullptr) || (!adapter->IsValid())) {
    delete adapter;
    return nullptr;
  }
  return adapter;
}

bool RegisterPythonFusionBasePass(const PythonPassDescriptor &pass_desc,
                                  const PythonFusionBasePassCallbacks &callbacks) {
  if (!PythonFusionBasePassRuntimeRegistry::GetInstance().Register(pass_desc, callbacks)) {
    return false;
  }
  if (PassRegistry::GetInstance().RegisterPythonPass(pass_desc, CreatePythonFusionBasePassAdapter)) {
    return true;
  }
  (void)PythonFusionBasePassRuntimeRegistry::GetInstance().Unregister(pass_desc.holder_key);
  return false;
}

void ClearPythonFusionBasePassRuntimeRegistry() {
  PythonFusionBasePassRuntimeRegistry::GetInstance().Clear();
}
}  // namespace fusion
}  // namespace ge

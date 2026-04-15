/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "python_fusion_base_pass_adapter.h"

#include <memory>
#include <utility>
#include <vector>

#include "framework/common/debug/ge_log.h"

namespace ge {
namespace fusion {
struct PythonPatternFusionPassAdapter::Impl {
  explicit Impl(PythonPassDescriptor desc) : pass_desc(std::move(desc)) {}

  PythonPassDescriptor pass_desc;
  PythonFusionPassCallbacks callbacks;
  void *holder{nullptr};
  bool valid{false};
};

PythonPatternFusionPassAdapter::PythonPatternFusionPassAdapter(const PythonPassDescriptor &pass_desc)
    : impl_(new (std::nothrow) Impl(pass_desc)) {
  if (impl_ == nullptr) {
    return;
  }
  if (!PythonFusionPassRuntimeRegistry::GetInstance().Acquire(impl_->pass_desc, impl_->callbacks)) {
    return;
  }
  if (impl_->callbacks.create == nullptr) {
    PythonFusionPassRuntimeRegistry::GetInstance().Release(impl_->pass_desc);
    return;
  }
  impl_->holder = impl_->callbacks.create(&impl_->pass_desc);
  if (impl_->holder == nullptr) {
    PythonFusionPassRuntimeRegistry::GetInstance().Release(impl_->pass_desc);
    return;
  }
  impl_->valid = true;
}

PythonPatternFusionPassAdapter::~PythonPatternFusionPassAdapter() {
  if ((impl_ != nullptr) && impl_->valid) {
    if ((impl_->holder != nullptr) && (impl_->callbacks.destroy != nullptr)) {
      impl_->callbacks.destroy(impl_->holder);
      impl_->holder = nullptr;
    }
    PythonFusionPassRuntimeRegistry::GetInstance().Release(impl_->pass_desc);
  }
}

bool PythonPatternFusionPassAdapter::IsValid() const {
  return (impl_ != nullptr) && impl_->valid;
}

std::vector<PatternUniqPtr> PythonPatternFusionPassAdapter::Patterns() {
  if ((impl_ == nullptr) || (!impl_->valid) || (impl_->holder == nullptr) || (impl_->callbacks.patterns == nullptr)) {
    GELOGW("PythonPatternFusionPassAdapter::Patterns() is invalid.");
    return {};
  }
  std::vector<PatternUniqPtr> patterns;
  const auto ret = impl_->callbacks.patterns(impl_->holder, patterns);
  if (ret != SUCCESS) {
    GELOGW("Python pattern fusion adapter Patterns callback failed, ret[%u].", static_cast<uint32_t>(ret));
    return {};
  }
  return patterns;
}

bool PythonPatternFusionPassAdapter::MeetRequirements(const std::unique_ptr<MatchResult> &match_result) {
  if ((impl_ == nullptr) || (!impl_->valid) || (impl_->holder == nullptr)) {
    return false;
  }
  if (impl_->callbacks.meet_requirements == nullptr) {
    return PatternFusionPass::MeetRequirements(match_result);
  }
  return impl_->callbacks.meet_requirements(impl_->holder, match_result);
}

GraphUniqPtr PythonPatternFusionPassAdapter::Replacement(const std::unique_ptr<MatchResult> &match_result) {
  if ((impl_ == nullptr) || (!impl_->valid) || (impl_->holder == nullptr) || (impl_->callbacks.replacement == nullptr)) {
    GELOGW("PythonPatternFusionPassAdapter::Replacement() is invalid.");
    return nullptr;
  }
  GraphUniqPtr replacement_graph;
  const auto ret = impl_->callbacks.replacement(impl_->holder, match_result, replacement_graph);
  if (ret != SUCCESS) {
    GELOGW("Python pattern fusion adapter Replacement callback failed, ret[%u].", static_cast<uint32_t>(ret));
    return nullptr;
  }
  return replacement_graph;
}
}  // namespace fusion
}  // namespace ge

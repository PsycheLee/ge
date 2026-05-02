/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/update_host_args_context.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace gert {
class UpdateHostArgsContextImpl {
 public:
  UpdateHostArgsContextImpl(size_t input_count, size_t output_count, size_t workspace_count)
      : input_addrs_(input_count, nullptr),
        output_addrs_(output_count, nullptr),
        workspace_addrs_(workspace_count, nullptr) {}

  void UpdateActiveAddrs(const std::vector<void *> &input_addrs,
                         const std::vector<void *> &output_addrs,
                         const std::vector<void *> &workspace_addrs) {
    input_addrs_ = input_addrs;
    output_addrs_ = output_addrs;
    workspace_addrs_ = workspace_addrs;
  }

  void SetHostArgsBuffer(void *buf, size_t size) {
    host_args_buffer_ = buf;
    host_args_size_ = size;
  }

  void *GetInputTensorAddr(size_t index) const {
    return index < input_addrs_.size() ? input_addrs_[index] : nullptr;
  }
  void *GetOutputTensorAddr(size_t index) const {
    return index < output_addrs_.size() ? output_addrs_[index] : nullptr;
  }
  void *GetWorkspaceAddr(size_t index) const {
    return index < workspace_addrs_.size() ? workspace_addrs_[index] : nullptr;
  }
  void *GetHostArgsBuffer() const { return host_args_buffer_; }
  size_t GetHostArgsSize() const { return host_args_size_; }
  size_t GetInputCount() const { return input_addrs_.size(); }
  size_t GetOutputCount() const { return output_addrs_.size(); }
  size_t GetWorkspaceCount() const { return workspace_addrs_.size(); }

 private:
  static constexpr uint32_t kCurrentVersion = 1;
  std::vector<void *> input_addrs_;
  std::vector<void *> output_addrs_;
  std::vector<void *> workspace_addrs_;
  void *host_args_buffer_ = nullptr;
  size_t host_args_size_ = 0;
};

UpdateHostArgsContext::UpdateHostArgsContext(size_t input_count, size_t output_count, size_t workspace_count)
    : impl_(new UpdateHostArgsContextImpl(input_count, output_count, workspace_count)) {}

UpdateHostArgsContext::~UpdateHostArgsContext() {
  delete static_cast<UpdateHostArgsContextImpl *>(impl_);
  impl_ = nullptr;
}

UpdateHostArgsContext::UpdateHostArgsContext(UpdateHostArgsContext &&other) noexcept : impl_(other.impl_) {
  other.impl_ = nullptr;
}

UpdateHostArgsContext &UpdateHostArgsContext::operator=(UpdateHostArgsContext &&other) noexcept {
  if (this != &other) {
    delete static_cast<UpdateHostArgsContextImpl *>(impl_);
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

void *UpdateHostArgsContext::GetInputTensorAddr(size_t index) const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return nullptr;
  }
  return impl->GetInputTensorAddr(index);
}

void *UpdateHostArgsContext::GetOutputTensorAddr(size_t index) const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return nullptr;
  }
  return impl->GetOutputTensorAddr(index);
}

void *UpdateHostArgsContext::GetWorkspaceAddr(size_t index) const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return nullptr;
  }
  return impl->GetWorkspaceAddr(index);
}

void *UpdateHostArgsContext::GetHostArgsBuffer() const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return nullptr;
  }
  return impl->GetHostArgsBuffer();
}

size_t UpdateHostArgsContext::GetHostArgsSize() const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return 0U;
  }
  return impl->GetHostArgsSize();
}

size_t UpdateHostArgsContext::GetInputCount() const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return 0U;
  }
  return impl->GetInputCount();
}

size_t UpdateHostArgsContext::GetOutputCount() const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return 0U;
  }
  return impl->GetOutputCount();
}

size_t UpdateHostArgsContext::GetWorkspaceCount() const {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl == nullptr) {
    return 0U;
  }
  return impl->GetWorkspaceCount();
}

uint32_t UpdateHostArgsContext::GetVersion() const {
  return 1U;
}

void UpdateHostArgsContext::UpdateActiveAddrs(const std::vector<void *> &input_addrs,
                                               const std::vector<void *> &output_addrs,
                                               const std::vector<void *> &workspace_addrs) {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl != nullptr) {
    impl->UpdateActiveAddrs(input_addrs, output_addrs, workspace_addrs);
  }
}

void UpdateHostArgsContext::SetHostArgsBuffer(void *buf, size_t size) {
  auto *impl = static_cast<UpdateHostArgsContextImpl *>(impl_);
  if (impl != nullptr) {
    impl->SetHostArgsBuffer(buf, size);
  }
}
}  // namespace gert

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "graph/graph.h"
#include "utils/graph_utils.h"
#include "graph/tensor.h"
#include "ge/ge_api.h"
#include "utils/graph_utils_ex.h"
#include "common/checker.h"
#include "ge_api_c_wrapper_utils.h"
#include "ge/ge_allocator.h"
#include "acl/acl_rt.h"
#include <memory>
#include <mutex>
#include <unordered_map>

#ifdef __cplusplus
using namespace ge;
using namespace ge::c_wrapper;
using Status = uint32_t;
using Tensor = ge::Tensor;
namespace {
class PyRetainedMemBlock : public ge::MemBlock {
 public:
  PyRetainedMemBlock(const ge::AllocatorPtr &allocator, void *addr, size_t block_size)
      : ge::MemBlock(*allocator, addr, block_size), allocator_(allocator) {}
  ~PyRetainedMemBlock() override = default;

 private:
  ge::AllocatorPtr allocator_;
};

class PyDefaultExternalAllocator : public ge::Allocator,
                                   public std::enable_shared_from_this<PyDefaultExternalAllocator> {
 public:
  ge::MemBlock *Malloc(size_t size) override {
    void *mem = nullptr;
    const auto ret = aclrtMalloc(&mem, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_SUCCESS) {
      return nullptr;
    }

    auto block = new (std::nothrow) PyRetainedMemBlock(shared_from_this(), mem, size);
    if (block == nullptr) {
      (void)aclrtFree(mem);
      return nullptr;
    }
    return block;
  }

  ge::MemBlock *MallocAdvise(size_t size, void *addr) override {
    (void)addr;
    return Malloc(size);
  }

  void Free(ge::MemBlock *block) override {
    if (block == nullptr) {
      return;
    }
    (void)aclrtFree(block->GetAddr());
    delete block;
  }
};

std::mutex &GetStreamLocksMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<void *, std::shared_ptr<std::mutex>> &GetStreamLocks() {
  static std::unordered_map<void *, std::shared_ptr<std::mutex>> locks;
  return locks;
}

std::shared_ptr<std::mutex> GetOrCreateStreamLock(void *stream) {
  std::lock_guard<std::mutex> lock(GetStreamLocksMutex());
  auto &locks = GetStreamLocks();
  auto &stream_lock = locks[stream];
  if (stream_lock == nullptr) {
    stream_lock = std::make_shared<std::mutex>();
  }
  return stream_lock;
}

class ScopedExecutionAllocatorRegistration {
 public:
  ScopedExecutionAllocatorRegistration(Session *session, void *stream) : session_(session), stream_(stream) {
    allocator_ = std::make_shared<PyDefaultExternalAllocator>();
    status_ = session->RegisterExternalAllocator(stream_, allocator_);
    registered_ = (status_ == GRAPH_SUCCESS);
  }

  ~ScopedExecutionAllocatorRegistration() {
    if (registered_) {
      (void)session_->UnregisterExternalAllocator(stream_);
    }
  }

  Status GetStatus() const {
    return status_;
  }

 private:
  Session *session_;
  void *stream_;
  ge::AllocatorPtr allocator_;
  Status status_{GRAPH_FAILED};
  bool registered_{false};
};
}  // namespace
extern "C" {
#endif

Session *GeApiWrapper_Session_CreateSession() {
  std::map<ge::AscendString, ge::AscendString> options;
  auto *session = new (std::nothrow) ge::Session(options);
  return session;
}

Session *GeApiWrapper_Session_CreateSessionWithOptions(char **keys, char **values, int size) {
  GE_ASSERT_NOTNULL(keys);
  GE_ASSERT_NOTNULL(values);
  std::map<AscendString, AscendString> options;
  for (int i = 0; i < size; i++) {
    GE_ASSERT_NOTNULL(keys[i]);
    GE_ASSERT_NOTNULL(values[i]);
    options.emplace(keys[i], values[i]);
  }
  auto *session = new (std::nothrow) ge::Session(options);
  return session;
}

Status GeApiWrapper_Session_AddGraph(Session *session, uint32_t graph_id, Graph *graph) {
  GE_ASSERT_NOTNULL(session);
  GE_ASSERT_NOTNULL(graph);
  return session->AddGraph(graph_id, *graph);
}

Status GeApiWrapper_Session_AddGraphWithOptions(Session *session, uint32_t graph_id, Graph *graph, char **keys, char **values, int size) {
  GE_ASSERT_NOTNULL(session);
  GE_ASSERT_NOTNULL(graph);
  GE_ASSERT_NOTNULL(keys);
  GE_ASSERT_NOTNULL(values);
  std::map<AscendString, AscendString> options;
  for (int i = 0; i < size; i++) {
    GE_ASSERT_NOTNULL(keys[i]);
    GE_ASSERT_NOTNULL(values[i]);
    options.emplace(keys[i], values[i]);
  }
  return session->AddGraph(graph_id, *graph, options);
}

Status GeApiWrapper_Session_RemoveGraph(Session *session, uint32_t graph_id) {
  GE_ASSERT_NOTNULL(session);
  return session->RemoveGraph(graph_id);
}

Status GeApiWrapper_Session_CompileGraph(Session *session, uint32_t graph_id) {
  GE_ASSERT_NOTNULL(session);
  return session->CompileGraph(graph_id);
}

Tensor** GeApiWrapper_Session_RunGraph(Session *session, uint32_t graph_id, void **inputs, int input_count, size_t *tensor_num) {
  GE_ASSERT_NOTNULL(session);
  GE_ASSERT_NOTNULL(inputs);
  GE_ASSERT_NOTNULL(tensor_num);
  std::vector<Tensor> inputs_vector;
  for (int i = 0; i < input_count; i++) {
    auto *tn = static_cast<Tensor *>(inputs[i]);
    inputs_vector.push_back(*tn);
  }
  std::vector<Tensor> outputs_vector;
  GE_ASSERT_GRAPH_SUCCESS(session->RunGraph(graph_id, inputs_vector, outputs_vector));
  return VecTensorToArray(outputs_vector, tensor_num);
}

Tensor** GeApiWrapper_Session_RunGraphWithStreamAsync(Session *session, uint32_t graph_id, void *stream, void **inputs,
                                                      int input_count, size_t *tensor_num) {
  GE_ASSERT_NOTNULL(session);
  GE_ASSERT_NOTNULL(stream);
  GE_ASSERT_NOTNULL(inputs);
  GE_ASSERT_NOTNULL(tensor_num);
  std::vector<Tensor> inputs_vector;
  inputs_vector.reserve(static_cast<size_t>(input_count));
  for (int i = 0; i < input_count; i++) {
    GE_ASSERT_NOTNULL(inputs[i]);
    auto *tn = static_cast<Tensor *>(inputs[i]);
    inputs_vector.push_back(*tn);
  }

  const auto stream_lock = GetOrCreateStreamLock(stream);
  const std::lock_guard<std::mutex> lock(*stream_lock);
  ScopedExecutionAllocatorRegistration scoped_allocator(session, stream);
  GE_ASSERT_GRAPH_SUCCESS(scoped_allocator.GetStatus());
  std::vector<Tensor> outputs_vector;
  GE_ASSERT_GRAPH_SUCCESS(session->RunGraphWithStreamAsync(graph_id, stream, inputs_vector, outputs_vector));
  return VecTensorToArray(outputs_vector, tensor_num);
}

void GeApiWrapper_Session_FreeTensorArray(Tensor **tensors) {
  delete[] tensors;
}

void GeApiWrapper_Session_DestroySession(Session *session) {
  delete session;
}

#ifdef __cplusplus
}
#endif

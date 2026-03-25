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
// #include "framework/common/debug/ge_log.h"
#include "acl/acl_rt.h"
#include <memory>
#include <mutex>
#include <unordered_map>
#include <iostream>

#ifdef __cplusplus
using namespace ge;
using namespace ge::c_wrapper;
using Status = uint32_t;
using Tensor = ge::Tensor;
namespace {
class PyDefaultExternalAllocator : public ge::Allocator {
 public:
  ge::MemBlock *Malloc(size_t size) override {
    void *mem = nullptr;
    const auto ret = aclrtMalloc(&mem, size, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (ret != ACL_SUCCESS) {
      return nullptr;
    }
    return new (std::nothrow) ge::MemBlock(*this, mem, size);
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

struct PySessionAutoOutputContext {
  std::unordered_map<void *, ge::AllocatorPtr> allocators;
};

std::mutex &GetAutoOutputContextMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_map<Session *, PySessionAutoOutputContext> &GetAutoOutputContexts() {
  static std::unordered_map<Session *, PySessionAutoOutputContext> contexts;
  return contexts;
}

Status EnsureAutoOutputAllocatorRegistered(Session *session, void *stream) {
  std::lock_guard<std::mutex> lock(GetAutoOutputContextMutex());
  auto &contexts = GetAutoOutputContexts();
  auto &context = contexts[session];
  if (context.allocators.find(stream) != context.allocators.end()) {
    return GRAPH_SUCCESS;
  }

  auto allocator = std::make_shared<PyDefaultExternalAllocator>();
  GE_ASSERT_NOTNULL(allocator);
  const auto ret = session->RegisterExternalAllocator(stream, allocator);
  if (ret != GRAPH_SUCCESS) {
    return ret;
  }
  context.allocators.emplace(stream, std::move(allocator));
  return GRAPH_SUCCESS;
}

void CleanupAutoOutputAllocator(Session *session) {
  std::lock_guard<std::mutex> lock(GetAutoOutputContextMutex());
  auto &contexts = GetAutoOutputContexts();
  const auto it = contexts.find(session);
  if (it == contexts.end()) {
    return;
  }

  for (const auto &stream_and_allocator : it->second.allocators) {
    (void)session->UnregisterExternalAllocator(stream_and_allocator.first);
  }
  contexts.erase(it);
}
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

  GE_ASSERT_GRAPH_SUCCESS(EnsureAutoOutputAllocatorRegistered(session, stream));
  std::vector<Tensor> outputs_vector;
  GE_ASSERT_GRAPH_SUCCESS(session->RunGraphWithStreamAsync(graph_id, stream, inputs_vector, outputs_vector));
  return VecTensorToArray(outputs_vector, tensor_num);
}

void GeApiWrapper_Session_FreeTensorArray(Tensor **tensors) {
  delete[] tensors;
}

void GeApiWrapper_Session_DestroySession(Session *session) {
  CleanupAutoOutputAllocator(session);
  delete session;
}

#ifdef __cplusplus
}
#endif

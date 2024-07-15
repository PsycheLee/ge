/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "single_op/single_op.h"
#include "single_op/single_op_manager.h"
#include "stream_resource.h"

namespace ge {
SingleOp::SingleOp(StreamResource *const stream_resource, std::mutex *const stream_mutex, const rtStream_t stream) {
  (void)stream_resource;
  (void)stream_mutex;
  (void)stream;
}

SingleOp::~SingleOp() {
}

Status SingleOp::ExecuteAsync(const std::vector<DataBuffer> &inputs, const std::vector<DataBuffer> &outputs) {
  (void)inputs;
  (void)outputs;
  return UNSUPPORTED;
}

int64_t SingleOp::GetProfilingNodeIndex() const noexcept {
  return -1;
}

DynamicSingleOp::DynamicSingleOp(ObjectPool<GeTensor> *const tensor_pool, const uintptr_t resource_id,
                                 std::mutex *const stream_mutex, const rtStream_t stream) {
  (void)tensor_pool;
  (void)resource_id;
  (void)stream_mutex;
  (void)stream;
}

DynamicSingleOp::~DynamicSingleOp() {
}

Status DynamicSingleOp::ExecuteAsync(const std::vector<GeTensorDesc> &input_desc,
                                     const std::vector<DataBuffer> &input_buffers,
                                     std::vector<GeTensorDesc> &output_desc,
                                     std::vector<DataBuffer> &output_buffers) {
  (void)input_desc;
  (void)input_buffers;
  (void)output_desc;
  (void)output_buffers;
  return UNSUPPORTED;
}

int64_t DynamicSingleOp::GetProfilingNodeIndex() const noexcept {
  return -1;
}

Status SingleOpManager::GetOpFromModel(const std::string &model_name, const ModelData &model_data,
                                       void *const stream, SingleOp **const single_op, const uint64_t model_id) {
  (void)model_name;
  (void)model_data;
  (void)stream;
  (void)single_op;
  (void)model_id;
  return UNSUPPORTED;
}

Status SingleOpManager::ReleaseResource(const void *const stream) {
  (void)stream;
  return UNSUPPORTED;
}

StreamResource *SingleOpManager::GetResource(const uintptr_t resource_id, rtStream_t const stream) {
  (void)resource_id;
  (void)stream;
  return nullptr;
}

Status SingleOpManager::GetDynamicOpFromModel(const std::string &model_name, const ModelData &model_data,
                                              void *const stream, DynamicSingleOp **const single_op,
                                              const uint64_t model_id) {
  (void)model_name;
  (void)model_data;
  (void)stream;
  (void)single_op;
  (void)model_id;
  return UNSUPPORTED;
}

Status SingleOpManager::DeleteSingleOp(const uint64_t op_id) {
  (void)op_id;
  return UNSUPPORTED;
}

Status SingleOpManager::DeleteDynamicSingleOp(const uint64_t op_id) {
  (void)op_id;
  return UNSUPPORTED;
}

StreamResource::StreamResource(const uintptr_t resource_id) {
  (void)resource_id;
}

StreamResource::~StreamResource() {
}
}  // namespace ge

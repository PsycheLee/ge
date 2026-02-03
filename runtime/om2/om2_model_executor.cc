/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <string>
#include "registry/op_impl_space_registry_v2.h"
#include "runtime/om2_model_executor.h"
#include "common/checker.h"
#include "common/helper/om2/om2_utils.h"
#include "graph/utils/type_utils.h"

namespace gert {
ge::graphStatus Om2ModelExecutor::Load(const std::string &model_path) {
  GE_ASSERT_SUCCESS(container_.ParseModel(model_path));
  GE_ASSERT_SUCCESS(container_.LoadSharedObject());
  GE_ASSERT_SUCCESS(container_.ResolveSymbols());
  GE_ASSERT_SUCCESS(container_.CreateModel());
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Om2ModelExecutor::Run(std::vector<ge::DataBuffer *> &inputs, std::vector<ge::DataBuffer *> &outputs) {
  return container_.Run(inputs, outputs);
}

ge::graphStatus Om2ModelExecutor::RunAsync(void *const stream, std::vector<ge::DataBuffer *> &inputs,
                                           std::vector<ge::DataBuffer *> &outputs) {
  return container_.RunAsync(stream, inputs, outputs);
}

ge::graphStatus Om2ModelExecutor::GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info,
                                                      int32_t &dynamic_type) {
  return container_.GetDynamicBatchInfo(dynamic_batch_info, dynamic_type);
}

ge::graphStatus Om2ModelExecutor::GetModelAttrs(std::vector<std::string> &dynamic_output_shape) {
  return container_.GetModelAttrs(dynamic_output_shape);
}

ge::graphStatus Om2ModelExecutor::GetModelDescInfo(std::vector<ge::TensorDesc> &input_desc,
                                                   std::vector<ge::TensorDesc> &output_desc,
                                                   const bool new_model_desc) {
  return container_.GetModelDescInfo(input_desc, output_desc, new_model_desc);
}

ge::graphStatus Om2ModelExecutor::GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order) {
  return container_.GetUserDesignateShapeOrder(user_designate_shape_order);
}

std::unique_ptr<Om2ModelExecutor> LoadOm2Executor(const std::string &archive_path, ge::graphStatus &error_code) {
  auto executor = std::unique_ptr<Om2ModelExecutor>(new (std::nothrow) Om2ModelExecutor());
  if (executor == nullptr) {
    error_code = ge::FAILED;
    GELOGE(ge::FAILED, "Constructing Om2ModelExecutor failed.");
    return executor;
  }
  error_code = executor->Load(archive_path);
  GE_ASSERT_SUCCESS(error_code);
  return executor;
}
}  // namespace gert
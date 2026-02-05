/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_EXECUTOR_H_
#define AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_EXECUTOR_H_
#include "om2_model_container.h"
#include "common/ge_visibility.h"

namespace gert {
class VISIBILITY_EXPORT Om2ModelExecutor {
 public:
  Om2ModelExecutor() = default;
  Om2ModelExecutor(const Om2ModelExecutor &) = delete;
  Om2ModelExecutor(Om2ModelExecutor &&) = delete;
  Om2ModelExecutor &operator=(const Om2ModelExecutor &) = delete;
  Om2ModelExecutor &operator=(Om2ModelExecutor &&) = delete;
  ge::graphStatus Load(ge::ModelData &model_data);
  ge::graphStatus Run(std::vector<ge::DataBuffer *> &inputs, std::vector<ge::DataBuffer *> &outputs);
  ge::graphStatus RunAsync(void *stream, std::vector<ge::DataBuffer *> &inputs, std::vector<ge::DataBuffer *> &outputs);
  ge::graphStatus GetModelDescInfo(std::vector<ge::TensorDesc> &input_desc, std::vector<ge::TensorDesc> &output_desc,
                                   bool new_model_desc = false);
  ge::graphStatus GetModelAttrs(std::vector<std::string> &dynamic_output_shape);
  ge::graphStatus GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info, int32_t &dynamic_type);
  ge::graphStatus GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order);

 private:
  Om2ModelContainer container_;
};

VISIBILITY_EXPORT ge::Status LoadOm2DataFromFile(const std::string &model_path, ge::ModelData &model_data);
VISIBILITY_EXPORT std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(ge::ModelData &model_data,
                                                                            ge::graphStatus &error_code);
}  // namespace gert

namespace om2 {
VISIBILITY_EXPORT int32_t MemcpyTensorData(void *tensor_data, void *dev_io_ptr, bool is_copied_to_tensor_data = false);
VISIBILITY_EXPORT int32_t MemcpyTensorDataAsync(void *tensor_data, void *dev_io_ptr, void *stm,
                                                bool is_copied_to_tensor_data = false);
}  // namespace om2

#endif  // AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_EXECUTOR_H_

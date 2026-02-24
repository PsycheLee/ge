/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_CONTAINER_H_
#define AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_CONTAINER_H_
#include <mutex>
#include "common/ge_visibility.h"
#include "common/ge_common/ge_types.h"
#include "graph/ge_tensor.h"
#include "graph/tensor.h"
#include <memory>

namespace gert {
class VISIBILITY_EXPORT Om2ModelContainer {
 public:
  Om2ModelContainer();
  ~Om2ModelContainer();
  ge::Status ParseModel(ge::ModelData &model_data) const;
  ge::Status LoadSharedObject() const;
  ge::Status ResolveSymbols() const;
  ge::graphStatus CreateModel() const;
  ge::graphStatus Run(std::vector<gert::Tensor *> &inputs, std::vector<gert::Tensor *> &outputs) const;
  ge::graphStatus RunAsync(void *stream, std::vector<gert::Tensor *> &inputs,
                           std::vector<gert::Tensor *> &outputs) const;
  ge::Status GetModelDescInfo(std::vector<ge::TensorDesc> &input_desc, std::vector<ge::TensorDesc> &output_desc,
                                   bool new_model_desc = false) const;
  ge::Status GetModelAttrs(std::vector<std::string> &dynamic_output_shape) const;
  ge::Status GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info, int32_t &dynamic_type) const;
  ge::Status GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order) const;
  uint64_t GetSessionId(uint64_t &session_id);
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_CONTAINER_H_
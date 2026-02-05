/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <string>
#include <fstream>
#include "registry/op_impl_space_registry_v2.h"
#include "runtime/om2_model_executor.h"
#include "common/checker.h"
#include "mmpa/mmpa_api.h"
#include "ge/ge_error_codes.h"
#include "graph/utils/file_utils.h"
#include "common/helper/om2/om2_utils.h"
#include "graph/utils/type_utils.h"
#include "runtime/mem.h"
#include "common/helper/om2/zip_archive.h"

namespace gert {
namespace {
constexpr size_t kMaxErrorStringLen = 128U;
}
ge::Status Om2ModelExecutor::Load(ge::ModelData &model_data) {
  GE_ASSERT_SUCCESS(container_.ParseModel(model_data));
  GE_ASSERT_SUCCESS(container_.LoadSharedObject());
  GE_ASSERT_SUCCESS(container_.ResolveSymbols());
  GE_ASSERT_SUCCESS(container_.CreateModel());
  return ge::SUCCESS;
}

ge::Status Om2ModelExecutor::Run(std::vector<ge::DataBuffer *> &inputs, std::vector<ge::DataBuffer *> &outputs) {
  return container_.Run(inputs, outputs);
}

ge::Status Om2ModelExecutor::RunAsync(void *const stream, std::vector<ge::DataBuffer *> &inputs,
                                      std::vector<ge::DataBuffer *> &outputs) {
  return container_.RunAsync(stream, inputs, outputs);
}

ge::Status Om2ModelExecutor::GetDynamicBatchInfo(std::vector<std::vector<int64_t>> &dynamic_batch_info,
                                                 int32_t &dynamic_type) {
  return container_.GetDynamicBatchInfo(dynamic_batch_info, dynamic_type);
}

ge::Status Om2ModelExecutor::GetModelAttrs(std::vector<std::string> &dynamic_output_shape) {
  return container_.GetModelAttrs(dynamic_output_shape);
}

ge::Status Om2ModelExecutor::GetModelDescInfo(std::vector<ge::TensorDesc> &input_desc,
                                              std::vector<ge::TensorDesc> &output_desc, const bool new_model_desc) {
  return container_.GetModelDescInfo(input_desc, output_desc, new_model_desc);
}

ge::Status Om2ModelExecutor::GetUserDesignateShapeOrder(std::vector<std::string> &user_designate_shape_order) {
  return container_.GetUserDesignateShapeOrder(user_designate_shape_order);
}

ge::Status LoadOm2DataFromFile(const std::string &model_path, ge::ModelData &model_data) {
  GELOGI("Begin to load om2 model data from file, path: [%s]", model_path.c_str());
  const std::string file_path = ge::RealPath(model_path.c_str());
  if (file_path.empty()) {
    REPORT_PREDEFINED_ERR_MSG(
        "E13026", std::vector<const char_t *>({"pathname", "reason"}),
        std::vector<const char_t *>({model_path.c_str(), "It is not a real path. Please check your model path."}));
    GELOGE(ACL_ERROR_GE_EXEC_MODEL_PATH_INVALID,
           "[Call][RealPath] File path is invalid. Please check your text file '%s'.", model_path.c_str());
    return ACL_ERROR_GE_EXEC_MODEL_PATH_INVALID;
  }

  std::ifstream fs(file_path, std::ios::binary);
  if (!fs.is_open()) {
    std::array<char_t, kMaxErrorStringLen + 1U> err_buf = {};
    const auto err_msg = mmGetErrorFormatMessage(mmGetErrorCode(), &err_buf[0], kMaxErrorStringLen);
    GELOGE(ACL_ERROR_GE_EXEC_MODEL_PATH_INVALID, "[Open][File]Failed, file %s, error %s", model_path.c_str(), err_msg);
    REPORT_INNER_ERR_MSG("E19999", "Open file %s failed, error %s", model_path.c_str(), err_msg);
    return ACL_ERROR_GE_EXEC_MODEL_PATH_INVALID;
  }

  (void)fs.seekg(0, std::ifstream::end);
  const int64_t len = fs.tellg();
  GE_ASSERT_TRUE(len > 1U);
  (void)fs.seekg(0, std::ifstream::beg);

  auto *buffer = new (std::nothrow) char_t[static_cast<size_t>(len)];
  if (buffer == nullptr) {
    GELOGE(ge::FAILED, "[Alloc][Mem] Failed to alloc memory for om2, size: %lld", len);
    return ge::FAILED;
  }

  // 4. 回到文件头读取数据
  (void)fs.read(buffer, len);

  // 5. 填充返回结构体
  model_data.model_data = buffer;
  model_data.model_len = len;
  GELOGI("Load om2 model data success, path: %s, size: %zu", model_path.c_str(), static_cast<size_t>(len));

  return ge::SUCCESS;
}

std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(ge::ModelData &model_data, ge::Status &error_code) {
  auto executor = std::unique_ptr<Om2ModelExecutor>(new (std::nothrow) Om2ModelExecutor());
  if (executor == nullptr) {
    error_code = ge::FAILED;
    GELOGE(ge::FAILED, "Constructing Om2ModelExecutor failed.");
    return executor;
  }
  error_code = executor->Load(model_data);
  GE_ASSERT_SUCCESS(error_code);
  return executor;
}

}  // namespace gert

namespace om2 {
int32_t MemcpyTensorData(void *tensor_data, void *dev_io_ptr, bool is_copied_to_tensor_data) {
  auto data_buffer = reinterpret_cast<ge::DataBuffer *>(tensor_data);
  GE_ASSERT_NOTNULL(data_buffer->data);
  if (is_copied_to_tensor_data) {
    GE_CHK_RT_RET(
        rtMemcpy(data_buffer->data, data_buffer->length, dev_io_ptr, data_buffer->length, RT_MEMCPY_DEVICE_TO_DEVICE));
  } else {
    GE_CHK_RT_RET(
        rtMemcpy(dev_io_ptr, data_buffer->length, data_buffer->data, data_buffer->length, RT_MEMCPY_DEVICE_TO_DEVICE));
  }
  return ge::SUCCESS;
}

int32_t MemcpyTensorDataAsync(void *tensor_data, void *dev_io_ptr, void *stm, bool is_copied_to_tensor_data) {
  auto data_buffer = reinterpret_cast<ge::DataBuffer *>(tensor_data);
  GE_ASSERT_NOTNULL(data_buffer->data);
  if (is_copied_to_tensor_data) {
    GE_CHK_RT_RET(rtMemcpyAsync(data_buffer->data, data_buffer->length, dev_io_ptr, data_buffer->length,
                                RT_MEMCPY_DEVICE_TO_DEVICE, stm));
  } else {
    GE_CHK_RT_RET(rtMemcpyAsync(dev_io_ptr, data_buffer->length, data_buffer->data, data_buffer->length,
                                RT_MEMCPY_DEVICE_TO_DEVICE, stm));
  }
  return ge::SUCCESS;
}
}  // namespace om2
/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/deployer/deployer_model_memory_validator.h"
#include "external/ge/ge_api_error_codes.h"
#include "common/utils/deploy_location.h"
#include "common/math/math_util.h"

namespace ge {
DeployerModelMemoryValidator &DeployerModelMemoryValidator::GetInstance() {
  static DeployerModelMemoryValidator instance;
  return instance;
}

DeployerModelMemoryValidator::~DeployerModelMemoryValidator() {
  std::lock_guard<std::mutex> lk(mu_);
  model_mem_size_.clear();
}

void DeployerModelMemoryValidator::DeleteModelMemSize(int32_t deployer_pid) {
  std::lock_guard<std::mutex> lk(mu_);
  (void)model_mem_size_.erase(deployer_pid);
}

void DeployerModelMemoryValidator::DeleteModelMemSize(int32_t deployer_pid, uint32_t root_model_id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto client_info = model_mem_size_.find(deployer_pid);
  if (client_info == model_mem_size_.end()) {
    return;
  }
  auto &mem_size = client_info->second;
  (void)mem_size.erase(root_model_id);
}

Status DeployerModelMemoryValidator::CheckAndAddModelMemSize(int32_t deployer_pid,
                                                             const deployer::UpdateDeployPlanRequest &request) {
  if (!DeployLocation::IsNpu()) {
    return SUCCESS;
  }
  std::lock_guard<std::mutex> lk(mu_);
  uint64_t loaded_model_std_mem_size = 0UL;
  uint64_t loaded_model_shared_mem_size = 0UL;
  uint32_t number_of_loaded_models = 0U;
  for (const auto &client : model_mem_size_) {
    const auto &client_loaded_model_size = client.second;
    for (const auto &model_size : client_loaded_model_size) {
      // The unit of model_mem_size is Mb
      GE_CHK_STATUS_RET(
          ge::CheckUint64AddOverflow(loaded_model_std_mem_size, static_cast<uint64_t>(model_size.second.first)),
          "Add overflow loaded size %lu, model size %u.", loaded_model_std_mem_size, model_size.second.first);
      GE_CHK_STATUS_RET(
          ge::CheckUint64AddOverflow(loaded_model_shared_mem_size, static_cast<uint64_t>(model_size.second.second)),
          "Add overflow loaded size %lu, model size %u.", loaded_model_shared_mem_size, model_size.second.second);
      loaded_model_std_mem_size += static_cast<uint64_t>(model_size.second.first);
      loaded_model_shared_mem_size += static_cast<uint64_t>(model_size.second.second);
      number_of_loaded_models++;
    }
  }

  const auto &model_mem_size = request.model_mem_size();
  const uint64_t current_model_mem_size =
      static_cast<uint64_t>(model_mem_size.std_mem_size()) + static_cast<uint64_t>(model_mem_size.shared_mem_size());
  GE_CHK_STATUS_RET(ge::CheckUint64AddOverflow(loaded_model_std_mem_size, loaded_model_shared_mem_size),
                    "Add overflow std mem %lu, shared mem %lu.", loaded_model_std_mem_size,
                    loaded_model_shared_mem_size);
  const uint64_t loaded_model_mem_size = loaded_model_std_mem_size + loaded_model_shared_mem_size;
  const bool mem_config_not_matched =
      (number_of_loaded_models > 0) && ((loaded_model_mem_size > 0) != (current_model_mem_size > 0));
  GEEVENT(
      "Number of loaded model is [%d], all loaded model std size is [%lu] Mb, all loaded model shared size is [%lu] "
      "Mb, current model std size is [%u] Mb ,current model shared size is [%u] Mb",
      number_of_loaded_models, loaded_model_std_mem_size, loaded_model_shared_mem_size, model_mem_size.std_mem_size(),
      model_mem_size.shared_mem_size());
  GE_CHK_BOOL_RET_STATUS(
      !mem_config_not_matched, FAILED,
      "The memory configuration of the new model does not match the memory configuration of the loaded model");

  // Unit is Mb
  GE_CHK_STATUS_RET(
      ge::CheckUint64AddOverflow(loaded_model_std_mem_size, static_cast<uint64_t>(model_mem_size.std_mem_size())),
      "Add overflow.");
  GE_CHK_STATUS_RET(
      ge::CheckUint64AddOverflow(loaded_model_shared_mem_size, static_cast<uint64_t>(model_mem_size.shared_mem_size())),
      "Add overflow.");
  const bool is_out_of_std_mem = ((loaded_model_std_mem_size + static_cast<uint64_t>(model_mem_size.std_mem_size())) >
                                  (MemoryGroupManager::GetNpuMaxStdMemSize() / 1024));
  const bool is_out_of_shared_mem =
      ((loaded_model_shared_mem_size + static_cast<uint64_t>(model_mem_size.shared_mem_size())) >
       (MemoryGroupManager::GetNpuMaxGroupMemSize() / 1024));

  GE_CHK_BOOL_RET_STATUS(
      ((!is_out_of_std_mem) && (!is_out_of_shared_mem)), FAILED,
      "Loading the new model will result in insufficient memory, model std mem size is [%u] Mb, model "
      "shared mem size is [%u] Mb,"
      "loaded mode std mem size is [%lu] Mb, loaded mode shared mem size is [%lu] Mb, is_out_of_std_mem "
      "is [%d], is_out_of_shared_mem is [%d]",
      model_mem_size.std_mem_size(), model_mem_size.shared_mem_size(), loaded_model_std_mem_size,
      loaded_model_shared_mem_size, static_cast<int32_t>(is_out_of_std_mem),
      static_cast<int32_t>(is_out_of_shared_mem));
  model_mem_size_[deployer_pid][request.root_model_id()] =
      std::make_pair(model_mem_size.std_mem_size(), model_mem_size.shared_mem_size());
  return SUCCESS;
}

}  // namespace ge

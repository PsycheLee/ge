/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_DEPLOY_EXECUTOR_SERVER_MODEL_EXECUTOR_H_
#define AIR_RUNTIME_DEPLOY_EXECUTOR_SERVER_MODEL_EXECUTOR_H_

#include <vector>
#include "ge/ge_api_error_codes.h"
#include "common/model/ge_root_model.h"
#include "executor/ge_executor.h"
#include "exec_runtime/deploy/model_events_builder.h"


namespace ge {
class ServerModelExecutor {
 public:
  ServerModelExecutor();
  virtual ~ServerModelExecutor();

  Status LoadModel(const GeRootModelPtr &root_model, int32_t load_mode, uint32_t &model_id);
  void UnloadModel() const;
  Status SetExecRankMapOption(const std::vector<uint64_t> &inputs,
                              const std::vector<uint64_t> &outputs) const;

 private:
  virtual Status DoLoadModel(const shared_ptr<GeRootModel> &root_model, int32_t load_mode);
  Status DoLoadModelOnline(const shared_ptr<GeRootModel> &root_model);
  Status DoLoadModelRepeat(const shared_ptr<GeRootModel> &root_model);

  int32_t device_id_ = 0;
  uint32_t model_id_ = UINT32_MAX;
  GeExecutor ge_executor_;
};
}  // namespace ge

#endif  // AIR_RUNTIME_DEPLOY_EXECUTOR_SERVER_MODEL_EXECUTOR_H_

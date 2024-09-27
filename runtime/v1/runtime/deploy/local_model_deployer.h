/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_DEPLOY_LOCAL_MODEL_DEPLOYER_H_
#define EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_DEPLOY_LOCAL_MODEL_DEPLOYER_H_

#include <atomic>
#include "exec_runtime/deploy/deploy_planner.h"
#include "exec_runtime/deploy/model_deployer.h"
#include "local_exchange_deployer.h"

namespace ge {
class LocalModelDeployer : public ModelDeployer {
 public:
  Status Finalize();

  Status DeployModel(const FlowModelPtr &flow_model,
                     const std::vector<uint32_t> &input_queue_ids,
                     const std::vector<uint32_t> &output_queue_ids,
                     DeployResult &deploy_result) override;

  Status Undeploy(const uint32_t model_id) override;

  bool EverDeployedModel() const override;

  Status UpdateProfilingInfo(const bool is_prof_start) override;

 protected:
  virtual Status LoadSubmodelWithQueue(const GeRootModelPtr &root_model,
                                       const std::vector<uint32_t> &input_queue_ids,
                                       const std::vector<uint32_t> &output_queue_ids,
                                       uint32_t &model_id);

  virtual Status UnloadSubmodel(const uint32_t model_id);

 private:
  struct DeployedModel {
    ModelExchangeInfo deployed_exchange;
    std::vector<uint32_t> submodel_ids;
  };

  Status UndeployModel(const DeployedModel &deployed_model);

  Status LoadSubmodels(const DeployPlan &deploy_plan, DeployedModel &deployed_model);

  std::mutex mu_;
  std::map<uint32_t, DeployedModel> deployed_models_;
  std::atomic<uint32_t> model_id_gen_{0U};
  std::atomic_bool ever_deployed_model_{false};
};
}  // namespace ge
#endif  // EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_DEPLOY_LOCAL_MODEL_DEPLOYER_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_DEPLOY_EXECUTOR_PS_MODEL_EXECUTOR_H_
#define AIR_RUNTIME_DEPLOY_EXECUTOR_PS_MODEL_EXECUTOR_H_

#include "executor/dynamic_model_executor.h"
#include "executor/ps_model_builder.h"

namespace ge {
class PsModelExecutor : public DynamicModelExecutor {
 public:
  explicit PsModelExecutor(int32_t ps_id);
  ~PsModelExecutor() override = default;

  Status ExecuteDirectly(const GeRootModelPtr &root_model) override;
  Status LoadModel(const GeRootModelPtr &root_model, const ModelQueueParam &model_queue_param) override;
  void UnloadModel() override;

 protected:
  Status LoadWithAicpuSd(const GeRootModelPtr &root_model, const ModelQueueParam &model_queue_param) override;
  Status PrepareOutputs(RunModelData &model_outputs) override;
  Status GetInputAndOutputNum(const GeRootModelPtr &root_model, const ModelQueueParam &model_queue_param) override;
  void ClearOutputs() override;

 private:
  Status PrepareForLoadPsModel(const GeRootModelPtr &root_model, const ModelQueueParam &model_queue_param);
  Status ReplacePsIdConstValue(const GeRootModelPtr &root_model);
  NodePtr SelectNodeWithPsId(const GeRootModelPtr &root_model) const;

 protected:
  int32_t ps_id_;
  std::shared_ptr<PsModelBuilder> ps_model_builder_;
  std::vector<void *> prepare_input_mbufs_;        // mbuf addresses for prepare input
  std::vector<void *> prepare_output_mbufs_;       // mbuf addresses for prepare output
  EmbeddingGraphFlag embedding_graph_flag_;
};
}
#endif

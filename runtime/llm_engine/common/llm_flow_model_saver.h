/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_FLOW_MODEL_SAVER_H_
#define AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_FLOW_MODEL_SAVER_H_

#include "common/flow_graph_manager.h"

namespace llm {
class LlmFlowModelSaver {
 public:
  LlmFlowModelSaver(const DeployInfo &deploy_info, std::vector<std::string> om_paths);
  virtual ~LlmFlowModelSaver() = default;

  static ge::Status SaveFlowModelToOm(uint64_t cluster_id, size_t model_index,
                                      uint32_t idx, const std::string &om_name,
                                      const ge::FlowModelPtr &flow_model, bool need_hcom_info);

  ge::Status SaveToOm(uint64_t cluster_id, bool need_merge, std::vector<std::string> &flow_model_paths,
                      size_t model_index);

 protected:
  virtual ge::Status GetFlowModel(uint64_t cluster_id,
                                  size_t model_index,
                                  size_t device_index,
                                  ge::FlowModelPtr &flow_model,
                                  std::string &om_name) = 0;

  std::vector<std::string> om_paths_;
  std::string prefix_path_;
  const DeployInfo &deploy_info_;

 private:
  static ge::Status RenameFileConstant(const ge::FlowModelPtr &flow_model, size_t model_index, uint32_t suffix);
  ge::Status SaveFlowModelsToOm(uint64_t cluster_id,
                                size_t model_index,
                                const std::vector<ge::FlowModelPtr> &flow_models,
                                const std::string &prefix_path,
                                std::vector<std::string> &flow_model_paths);
  void SetHcomInfoToFlowModel(const size_t device_index,
                              const ge::FlowModelPtr &flow_model) const;

  std::mutex mu_;
};

class LlmFlowModelSaverFromOmList : public LlmFlowModelSaver {
 public:
  LlmFlowModelSaverFromOmList(const DeployInfo &deploy_info, const std::vector<std::string> &om_paths);

 protected:
  ge::Status GetFlowModel(uint64_t cluster_id,
                          size_t model_index,
                          size_t device_index,
                          ge::FlowModelPtr &flow_model,
                          std::string &om_name) override;
};

class LlmFlowModelSaverFromFlowModel : public LlmFlowModelSaver {
 public:
  LlmFlowModelSaverFromFlowModel(const DeployInfo &deploy_info, const std::string &om_path);
  ge::Status Prepare();

 protected:
  ge::Status GetFlowModel(uint64_t cluster_id,
                          size_t model_index,
                          size_t device_index,
                          ge::FlowModelPtr &flow_model,
                          std::string &om_name) override;

 private:
  static ge::Status ConstructSubFlowModel(const ge::FlowModelPtr &sub_flow_model, const ge::PneModelPtr &submodel);

  std::vector<ge::PneModelPtr> pne_models_;
};

class LlmFlowModelSaverFromModelBuffer : public LlmFlowModelSaver {
 public:
  LlmFlowModelSaverFromModelBuffer(const DeployInfo &deploy_info,
                                   const std::vector<ge::ModelBufferData> &model_buffer_datas,
                                   const std::vector<std::string> &om_paths);

 protected:
  ge::Status GetFlowModel(uint64_t cluster_id,
                          size_t model_index,
                          size_t device_index,
                          ge::FlowModelPtr &flow_model,
                          std::string &om_name) override;
 private:
  std::vector<ge::ModelBufferData> model_buffer_datas_;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_LLM_FLOW_MODEL_SAVER_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_FRAMEWORK_PNE_FLOW_MODEL_HELPER_H_
#define INC_FRAMEWORK_PNE_FLOW_MODEL_HELPER_H_
#include "dflow/inc/data_flow/model/flow_model.h"
#include "common/ge_common/ge_types.h"
#include "common/model/ge_root_model.h"

namespace ge {
class GE_FUNC_VISIBILITY FlowModelHelper {
 public:
  static Status LoadToFlowModel(const std::string &model_path, FlowModelPtr &flow_model,
                                const std::string &split_om_data_base_dir = "");
  static Status UpdateGeModelSessionId(const FlowModelPtr &flow_model, const uint64_t session_id);
  static Status UpdateSessionGraphId(const FlowModelPtr &flow_model,
                                     const std::string &session_graph_id,
                                     std::set<PneModelPtr> &refreshed_models);
  static Status UpdateSessionGraphId(const FlowModelPtr &flow_model, const std::string &session_graph_id);
  static Status SaveToOmModel(const FlowModelPtr &flow_model, const std::string &output_file);
  static Status LoadFlowModelFromBuffData(const ModelBufferData &model_buffer_data,
                                          ge::FlowModelPtr &flow_model);
  static Status LoadFlowModelFromOmFile(const char_t *const model_path, ge::FlowModelPtr &flow_model);
  static Status MergeFlowModels(const std::vector<ge::FlowModelPtr> &flow_models, ge::FlowModelPtr &root_flow_model);

  static PneModelPtr ToPneModel(const GeRootModelPtr &root_model, const std::string &model_type = "");
 private:
  static Status LoadGeRootModelToFlowModel(const ModelData &model, FlowModelPtr &flow_model);
  static Status UpdateSessionGraphId(const ComputeGraphPtr &graph,
                                     const std::string &session_graph_id,
                                     bool &refreshed);
  static Status TransModelDataToFlowModel(const ge::ModelData &model_data, ge::FlowModelPtr &flow_model);
};

}  // namespace ge

#endif  // INC_FRAMEWORK_PNE_FLOW_MODEL_HELPER_H_

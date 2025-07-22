/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef BASE_PNE_MODEL_FLOW_MODEL_OM_LOADER_H_
#define BASE_PNE_MODEL_FLOW_MODEL_OM_LOADER_H_

#include "dflow/inc/data_flow/model/flow_model.h"
#include "framework/common/types.h"
#include "framework/common/helper/om_file_helper.h"
#include "graph/manager/graph_var_manager.h"

namespace ge {
using NodeRefreshInfo = std::map<NodePtr, std::map<NodePtr, std::vector<std::pair<size_t, int64_t>>>>;

class FlowModelOmLoader {
 public:
  static Status LoadToFlowModel(const ge::ModelData &model_data, FlowModelPtr &flow_model,
                                const std::string &split_om_data_path = "");
  static Status LoadToFlowModelDesc(const ge::ModelData &model_data, const FlowModelPtr &flow_model);
  static Status AssignConstantVarMem(const FlowModelPtr &flow_model,
                                     const std::string &model_path,
                                     const uint64_t session_id,
                                     const uint32_t graph_id,
                                     const bool is_cache = false);
  static Status AssignConstantVarMem(const FlowModelPtr &flow_model,
                                     const std::string &model_path,
                                     const uint64_t session_id,
                                     const uint32_t graph_id,
                                     std::set<PneModelPtr> &refreshed_models,
                                     const bool is_cache = false);
  static bool CheckFilePathValid(const std::string &base_dir, const std::string &check_dir);
 private:
  static Status CheckModelPartitions(const std::vector<ModelPartition> &model_partitions);
  static ComputeGraphPtr LoadRootGraph(const ModelPartition &model_def_partition);
  static Status LoadFlowModelPartition(const ModelPartition &flow_model_partition, const FlowModelPtr &flow_model,
                                       std::vector<string> &submodel_names);
  static Status LoadFlowSubmodelPartition(const std::vector<ModelPartition> &model_partitions,
                                          const std::string &split_om_data_base_dir,
                                          std::map<std::string, PneModelPtr> &flow_submodels);
  static Status RecordOffsetsRefreshInfo(const ComputeGraphPtr &graph,
                                         const std::map<int64_t, NodePtr> &unrefreshed_offsets,
                                         NodeRefreshInfo &inputs_need_refresh, NodeRefreshInfo &outputs_need_refresh);
  static Status RefreshNodeOffset(const NodeRefreshInfo &inputs_need_refresh,
                                  const NodeRefreshInfo &outputs_need_refresh,
                                  std::map<int64_t, int64_t> &logical_addr_mapping);
  static Status RefreshAndGetAddrMapping(const ComputeGraphPtr &graph, const uint64_t session_id, const bool is_cache,
                                         std::map<int64_t, int64_t> &logical_addr_mapping,
                                         std::set<ComputeGraph *> &refreshed_graphs);
  static Status UpdateModelTaskAddr(const PneModelPtr &pne_model, const uint64_t session_id,
                                    const std::map<int64_t, int64_t> &logical_addr_mapping,
                                    std::set<ComputeGraph *> &refreshed_graphs);
};
}  // namespace ge
#endif  // BASE_PNE_MODEL_FLOW_MODEL_OM_LOADER_H_

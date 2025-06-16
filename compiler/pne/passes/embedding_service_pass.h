/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_COMPILER_PNE_PASSES_EMBEDDING_SERVICE_PASS_H_
#define GE_COMPILER_PNE_PASSES_EMBEDDING_SERVICE_PASS_H_

#include <unordered_map>
#include "inc/graph_pass.h"

namespace ge {
class EmbeddingServicePass : public GraphPass {
 public:
  Status Run(ComputeGraphPtr graph);

 private:
  Status ParseRankIdAndSize();

  Status SetMaxNumAndExecuteTimes(const ComputeGraphPtr &graph) const;

  Status GetLookupAttrsFromNode(const NodePtr &node, int32_t &max_num_limit, int32_t &embedding_dim_limit) const;

  // build lookup subgraph for Embedding Service
  Status BuildLookupSubgraph(const ComputeGraphPtr &graph, const NodePtr &lookup_node, const int32_t tag_id,
                             const int32_t lookup_index, int32_t &cur_lookup_tag_id);

  // build update subgraph for Embedding Service
  Status BuildUpdateSubgraph(const ComputeGraphPtr &graph, const NodePtr &update_node,
                             const int32_t tag_id, int32_t &cur_update_tag_id);

  Status ReplaceLookupNode(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                           NodePtr &new_remote_lookup_node, const int32_t tag_id);

  Status ReplaceRemoteLookupNodeForTrain(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                         NodePtr &new_remote_lookup_node, const int32_t tag_id);

  Status LinkRemoteLookupAndUpdateNode(int32_t &cur_lookup_tag_id, int32_t &cur_update_tag_id) const;

  Status GetIntListAttrFromNode(NodePtr &node);

  Status GetIntListAttrFromInferNode(NodePtr &node);

  Status GetStrListAttrFromNode(NodePtr &node);

  Status GetFloatListAttrFromNode(NodePtr &node);

  Status GetFloatListAttrFromInferNode(NodePtr &node);

  Status SetIntListAttrForNode(NodePtr &node);

  Status SetIntListAttrForInferNode(NodePtr &node);

  Status SetStrListAttrForNode(NodePtr &node);

  Status SetFloatListAttrForNode(NodePtr &node);

  Status SetFloatListAttrForInferNode(NodePtr &node);

  Status GetListAttrFromAdamNode(NodePtr &node);

  Status GetListAttrFromAdamWNode(NodePtr &node);

  Status SetListAttrForAdamNode(NodePtr &node);

  Status SetListAttrForAdamWNode(NodePtr &node);

  Status GetListAttrFromOptimizerNode(NodePtr &node);

  Status SetListAttrForOptimizerNode(NodePtr &node);

  Status SetListAttrForEsOp(const ComputeGraphPtr &graph);

  Status SetStreamAndParallelGroup(NodePtr &remote_lookup_node, NodePtr &remote_update_node) const;

  Status StorageMaxTagId(int32_t &cur_lookup_tag_id, int32_t &cur_update_tag_id,
                         const int32_t max_lookup_tag_id, const int32_t max_update_tag_id) const;

  Status CreateLookupNode(const ComputeGraphPtr &graph, const NodePtr &original_node,
                          const int32_t tag_id, NodePtr &node) const;

  Status SetAttrForPsLookupNode(NodePtr &new_lookup_node, int32_t cur_lookup_tag_id,
                                const int32_t tag_id, int32_t lookup_instance_index) const;

  Status AddLookupSubgraph(const ComputeGraphPtr &graph, const NodePtr &original_node,
                           NodePtr &lookup_node, const int32_t tag_id);

  Status MapTagIdForSameUpdate(int32_t table_id, string key_name, NodePtr &remote_update_node, OpDescPtr &op_desc);

  Status CreateAndLinkInputNodeForLookup(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                         const NodePtr &input_node, const int32_t tag_id,
                                         const int32_t input_index) const;

  Status CreateAndLinkNetOutputForLookup(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                         const int32_t tag_id) const;

  Status CopyConstOpDesc(const NodePtr &src_node, OpDescPtr &dst_op_desc) const;

  Status BuildInputNodesForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                  const NodePtr &remote_update_node, const int32_t tag_id);

  Status CreateConstNodeForLr(const ComputeGraphPtr &graph, const NodePtr &exponential_decay_lr_node,
                              const int32_t tag_id);

  Status ReplaceTableIdInputForUpdate(const ComputeGraphPtr &graph, const int32_t tag_id,
                                      NodePtr &new_table_id_node, NodePtr &new_input_resource_node) const;

  Status BuildTableIdNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                   const NodePtr &remote_update_node, const int32_t tag_id);

  Status UpdateGradIndexForUpdate(const NodePtr &update_node, int32_t &index) const;

  Status UpdateKeyIndexForUpdate(const NodePtr &update_node, int32_t &index) const;

  Status UpdateGlobalStepIndexForUpdate(const NodePtr &update_node, int32_t &index);

  Status UpdateGlobalStepInputForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                        const int32_t tag_id);

  Status BuildGradNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                       const NodePtr &remote_update_node, const int32_t tag_id);

  Status BuildKeysNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                       const NodePtr &remote_update_node, const int32_t tag_id);

  Status CreateConstNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &original_input_node,
                                  const int32_t tag_id, const int32_t input_index, NodePtr &new_input_node);

  Status BuildOutputNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                  const NodePtr &remote_update_node, const int32_t tag_id);

  Status CreateDataNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                 const int32_t tag_id, const int32_t input_index, NodePtr &data_node) const;

  Status CreateInputNodeForRemoteUpdate(const ComputeGraphPtr &graph, const NodePtr &original_input_node,
                                        const int32_t tag_id, NodePtr &new_input_node) const;

  Status CreateRemoteUpdateNode(const ComputeGraphPtr &graph, const NodePtr &old_node,
                                const int32_t tag_id, NodePtr &new_node, int32_t &cur_update_tag_id);

  Status CreateNetOutputForUpdate(const ComputeGraphPtr &graph, const int32_t tag_id, NodePtr &netoutput_node) const;

  Status PostProcessForUpdateNode(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                  NodePtr &remote_update_node, const int32_t table_id);

  Status RemovePsUpdateGraph(const ComputeGraphPtr &graph, const NodePtr &update_node) const;

  Status RemoveOuputNodeForUpdate(const ComputeGraphPtr &graph, NodePtr update_node);

  Status CreateConstNodeForSave(const ComputeGraphPtr &graph, const int32_t save_index, NodePtr &input_node) const;

  Status CreateNetOutputForSave(const ComputeGraphPtr &graph, const int32_t save_index, NodePtr &netoutput_node) const;

  Status CreateRemoteSaveNode(const ComputeGraphPtr &graph, const std::string &name_suffix,
                              const std::string &node_type, const std::string &group,
                              NodePtr &node) const;

  Status CreateAndReplaceRemoteLookupNode(const ComputeGraphPtr &graph, const NodePtr &old_node,
                                          NodePtr &new_node, const std::string &node_type, const int32_t tag_id);

  Status BuildGlobalStepNodeForUpdate(const ComputeGraphPtr &graph, const NodePtr &update_node,
                                      const NodePtr &remote_update_node) const;

  Status GetTableIdFromInput(const NodePtr &node, const int32_t input_index, int32_t &table_id) const;

  Status ReplaceRemoteLookupNodeForInfer(const ComputeGraphPtr &graph, const NodePtr &lookup_node,
                                         const int32_t tag_id);

  Status SetTagAndStreamForRemoteLookup(const NodePtr &new_remote_lookup_node, const int32_t tag_id,
                                        int32_t &cur_lookup_tag_id);

  Status SetAttrForRemoteLookup(NodePtr &new_node, const OpDescPtr &old_op_desc, const OpDescPtr &op_desc);

  Status SetEmbeddingAttr(const OpDescPtr &old_op_desc, const OpDescPtr &op_desc,
                          const int32_t tag_id, int32_t embedding_dim = -1) const;

  Status GetAndSetExtraAttr(const OpDescPtr &old_op_desc, const OpDescPtr &op_desc) const;

  Status SetRemoteLookupStreamLabel(const NodePtr &new_node, const int32_t tag_id) const;

  Status BuildSaveEvictSubgraph(const ComputeGraphPtr &graph, const NodePtr &save_or_evict_node);

  Status CreateNpuSubgraphForSave(const ComputeGraphPtr &graph, const NodePtr &new_node, 
                                  const int32_t index, const std::string &group, 
                                  const std::string &type);

  Status CreateNpuSubgraphForEvict(const ComputeGraphPtr &graph, const int32_t index, const std::string &group,
                                   const NodePtr &new_node, const std::string &type);

  Status CreateAndLinkInputNodeForSaveRestore(const ComputeGraphPtr &graph, const NodePtr &input_node,
                                              const int32_t index) const;

  Status CreateRemoteAllGatherNode(const ComputeGraphPtr &graph, const int32_t save_index, const std::string &node_type,
                                   NodePtr &node) const;

  Status CreateNpuGraphWithAllgather(const ComputeGraphPtr &graph, const int32_t index,
                                     const std::string &group, const NodePtr &new_node, const std::string &type);

  Status CreateAndLinkHcomNode(const ComputeGraphPtr &graph, const int32_t index, const std::string &group,
                               const NodePtr &const_node, const std::string &type);

  Status CreateAndLinkAllGatherNode(const ComputeGraphPtr &graph, const int32_t index, const NodePtr &new_node);

  Status SetStreamLabelForFM(const NodePtr &feature_mapping_node, int32_t node_id) const;

  Status ReplaceEdgeToDataNode(NodePtr &target_input_node, NodePtr &data_node) const;

  Status RefreshTagIdForUpdate(NodePtr &remote_lookup_node, NodePtr &remote_update_node, OpDescPtr &op_desc) const;

  Status ReplaceConstantInputNodeToData(const ComputeGraphPtr &graph, const int32_t node_index,
                                        const int32_t input_index, const NodePtr &es_node, bool update_flag);
 private:
  std::vector<std::tuple<int32_t, std::string, NodePtr>> remote_lookup_nodes_;
  std::vector<std::tuple<int32_t, std::string, NodePtr>> remote_update_nodes_;
  // attr list for aicpu op
  std::map<string, std::map<int32_t, int64_t>> lookup_attr_int_map_ = {{"embedding_dim", {}},
                                                                       {"value_total_len", {}},
                                                                       {"seed", {}},
                                                                       {"seed2", {}},
                                                                       {"filter_freq", {}},
                                                                       {"default_key_or_value", {}},
                                                                       {"default_key", {}},
                                                                       {"completion_key", {}},
                                                                       {"completion_key_mask", {}}};
  std::map<string, std::map<int32_t, float32_t>> lookup_attr_float_map_ = {{"constant_value", {}},
                                                                           {"min", {}},
                                                                           {"max", {}},
                                                                           {"mu", {}},
                                                                           {"sigma", {}},
                                                                           {"default_value", {}},
                                                                           {"optimizer_params", {}}};
  std::map<int32_t, std::vector<float32_t>> optimizer_params_attr_ = {};
  std::map<string, std::map<int32_t, int64_t>> infer_lookup_attr_int_map_ = {{"embedding_dim", {}}};
  std::map<string, std::map<int32_t, float32_t>> infer_lookup_attr_float_map_ = {{"default_value", {}}};
  std::map<string, std::map<int32_t, string>> lookup_attr_str_map_ = {{"initializer_mode", {}},
                                                                      {"filter_mode", {}},
                                                                      {"optimizer_mode", {}}};
  // for adam/adagrad/sgd/rmsprop/ftrl, bool attrs are the same
  std::map<string, std::map<int32_t, int64_t>> opt_attr_map_ = {{"embedding_dim", {}},
                                                                {"padding_key", {}},
                                                                {"completion_key", {}},
                                                                {"mask_zero", {}},
                                                                {"padding_key_mask", {}},
                                                                {"completion_key_mask", {}}};
  // for adamw, attrs are different
  std::map<string, std::map<int32_t, int64_t>> adamw_attr_map_ = {{"embedding_dim", {}},
                                                                  {"padding_key", {}},
                                                                  {"completion_key", {}},
                                                                  {"amsgrad", {}},
                                                                  {"maximize", {}},
                                                                  {"mask_zero", {}},
                                                                  {"padding_key_mask", {}},
                                                                  {"completion_key_mask", {}}};
  std::set<int32_t> update_tag_ids_;
  bool use_host_unique_ = false;
  int32_t rank_size_ = 1;
  int32_t rank_id_ = 0;
  // {worker, table} worker parallel, value:0, 1,
  // represent which ps model instance(0 serve half worker, 1 serve half worker)
  int32_t ps_lookup_node_index_ = 0;
  int32_t ps_lookup_tag_id_gap_ = -1;
};

class EmbeddingServicePassManager {
 public:
  static EmbeddingServicePassManager &GetInstance() {
    static EmbeddingServicePassManager instance;
    return instance;
  }

  int32_t GetMaxNumLimit() {return max_num_limit_;}
  int32_t GetExecuteTimes() {return execute_times_;}
  int32_t GetEmbeddingDimLimit() {return embedding_dim_limit_;}
  void SetMaxNumLimit(int32_t max_num_limit) {max_num_limit_ = max_num_limit;}
  void SetExecuteTimes(int32_t execute_times) { execute_times_ = execute_times;}
  void SetEmbeddingDimLimit(int32_t embedding_dim_limit) { embedding_dim_limit_ = embedding_dim_limit;}

 private:
  int32_t max_num_limit_;
  int32_t execute_times_;
  int32_t embedding_dim_limit_;
};
}  // namespace ge
#endif  // GE_COMPILER_PNE_PASSES_EMBEDDING_SERVICE_PASS_H_

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_DEPLOY_EXECUTOR_PS_MODEL_BUILDER_H_
#define AIR_RUNTIME_DEPLOY_EXECUTOR_PS_MODEL_BUILDER_H_

#include <string>
#include <vector>
#include "hccl/base.h"
#include "executor/cpu_sched_model_builder.h"
#include "common/model/ge_root_model.h"
#include "common/model/model_deploy_resource.h"

namespace ge {
// the same enum is also defined in ps_process_node_engine.cc, need modify synchronously
enum class EmbeddingGraphFlag {
  kLookupGraphFlag,      // lookup graph flag: only for reference
  kCollLookupGraphFlag,  // coll lookup graph flag: only for training
  kCollUpdateGraphFlag,  // coll update graph flag: only for training
  kExportGraphFlag,      // export graph flag
  kEvictGraphFlag,       // evict graph flag
  kImportGraphFlag,      // import graph flag
  kOtherFlag
};

class PsModelBuilder : public CpuSchedModelBuilder {
 public:
  explicit PsModelBuilder(CpuSchedModel &model, EmbeddingGraphFlag graph_flag, int32_t ps_id);
  ~PsModelBuilder() override;

  Status Build() override;
  void AddInput(uintptr_t mbuf_addr);
  void AddOutput(uintptr_t mbuf_addr);
  void AddPrepareInput(uintptr_t mbuf_addr);
  void AddPrepareOutput(uintptr_t mbuf_addr);
  Status GenModelCfg(const GeRootModelPtr &root_model);
  int32_t graph_input_nums_ = 0;

 protected:
  Status AddPrepareMem(uint32_t stream_id);
  Status AddGetRemoteReq(uint32_t stream_id);
  Status AddNotifyRecord(uint32_t notify_id, uint32_t stream_id);
  Status AddNotifyWait(uint32_t notify_id, uint32_t stream_id);
  Status AddStreamRepeat(uint32_t stream_id);
  Status AddSetRemoteResp(uint32_t stream_id);
  Status AddCpuZeroCpyForInput(uint32_t stream_id);
  Status AddCpuZeroCpyForOutput(uint32_t stream_id);
  Status AddCollRemoteCommTask(uint32_t stream_id, size_t index, uint32_t len);

 private:
  Status GetInt32ValueFromOption(const char *option_name, int32_t &value) const;
  Status GetUint64ValueFromOption(const char *option_name, uint64_t &value) const;
  Status CalculateBuffSize(::ModelCfgInfo &model_cfg, size_t max_num, size_t embedding_dim,
                           int32_t use_counter_filter);
  Status GenModelCfgForSaveOrEvictGraph(const GeRootModelPtr &root_model);
  Status GenModelCfgForLookupOrUpdateGraph(const GeRootModelPtr &root_model);
  Status CalculateInOutPoolSize(const ComputeGraphPtr &root_graph);
  Status CreateCommOpList(::ModelCfgInfo &model_cfg);
  Status CreateCommGroups(::ModelCfgInfo &model_cfg);
  Status SetRankTable(::ModelCfgInfo &model_cfg) const;
  Status BuildForSaveOrEvictGraph();
  Status BuildForLookupOrUpdateGraph();

 private:
  EmbeddingGraphFlag embedding_graph_flag_;
  int32_t embedding_dim_ = 0;
  int32_t ps_id_ = -1;
  // mbuf addrs for execute model
  std::vector<uintptr_t> input_infos_;
  std::vector<uintptr_t> output_infos_;
  // mbuf addr for prepare input and output
  std::vector<uintptr_t> prepare_input_infos_;
  std::vector<uintptr_t> prepare_output_infos_;
  // mbuf size for input and output
  std::vector<uint16_t> in_buf_pool_sizes_;
  std::vector<uint16_t> out_buf_pool_sizes_;
  std::vector<uint64_t> in_buf_sizes_;
  std::vector<uint64_t> out_buf_sizes_;
  // serving worker list
  std::vector<int32_t> serving_worker_list_;
  // comm groups
  std::vector<HcomCommGroup> hcom_comm_groups_;
  std::vector<::CommGroup> comm_groups_;
  ::CommGroups comm_groups_info_;
  // comm op desc
  std::string hcclCommName_;
  std::vector<::HcomOpDesc> hcom_op_descs_;
  ::ModelCommOpList comm_ops_info_;
  std::vector<uint64_t> save_graph_inputs_;
  std::vector<uint32_t> notify_ids_;
  std::vector<uint32_t> stream_ids_;
};
} // namespace ge

#endif // AIR_RUNTIME_DEPLOY_EXECUTOR_PS_MODEL_BUILDER_H_

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_CUSTOM_TASK_INFO_H_
#define GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_CUSTOM_TASK_INFO_H_

#include "graph/load/model_manager/task_info/args_io_addrs_updater.h"
#include "graph/args_format_desc.h"
#include "graph/op_desc.h"
#include "graph/def_types.h"
#include "graph/load/model_manager/task_info/task_info.h"
#include "graph/load/model_manager/task_info/args_format/args_format_utils.h"
#include "hybrid/node_executor/aicpu/aicpu_ext_info_handler.h"
#include "graph/ge_context.h"
#include "graph/utils/attr_utils.h"
#include "framework/omg/parser/parser_types.h"
#include "framework/common/types.h"
#include "register/op_tiling_registry.h"
#include "common/dump/kernel_tracing_utils.h"

namespace ge {
class CustomTaskInfo : public TaskInfo {
 public:
  CustomTaskInfo() : TaskInfo() {}

  ~CustomTaskInfo() override {
    davinci_model_ = nullptr;
    stub_func_ = nullptr;
    sm_desc_ = nullptr;
    args_ = nullptr;
  }

  Status ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                           TaskRunParam &task_run_param) override;

  Status RefreshAddrAfterDistribute(std::vector<TaskArgsRefreshInfo> &infos) override;

  Status Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
              const PisToArgs &args = {}, const PisToPersistentWorkspace &persistent_workspace = {},
              const IowAddrs &iow_addrs = {{}, {}, {}}) override;

  Status Distribute() override;

  Status Release() override;

  uint32_t GetTaskID() const override { return task_id_; }

  uint32_t GetStreamId() const override { return stream_id_; }

  std::map<uint64_t, uint64_t> GetCustToRelevantOffset() const override {
    return cust_to_relevant_offset_;
  }

  int64_t ParseOpIndex(const domi::TaskDef &task_def) const override;

  Status GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) override;

  void ResetArgsEx() {
    args_ex_ = rtArgsEx_t{};
  }

  bool CallSaveDumpInfo() const override  { return call_save_dump_; }
 private:

  void UpdateIoAndWorkspaceAddrs(const IowAddrs &iow_addrs);
  Status ConstructSinkableKernelContextInputs(const ge::OpDescPtr &op_desc,
                                              std::vector<std::unique_ptr<uint8_t[]>> &inputs);
  rtArgsEx_t args_ex_{};
  const void *stub_func_{nullptr};
  void *args_{nullptr};
  void *sm_desc_{nullptr};
  uint32_t block_dim_{0U};
  uint32_t args_size_{0U};
  uint32_t task_id_{0U};
  uint32_t stream_id_{0U};
  OpDescPtr op_desc_;   // Clear after distribute.
  std::vector<uint64_t> io_addrs_;
  std::vector<uint64_t> io_addr_mem_types_;
  DavinciModel *davinci_model_{nullptr};
  size_t io_addr_offset_{0U};
  rtTaskCfgInfo_t cfg_ = {};
  ModelTaskType task_type_ = ModelTaskType::MODEL_TASK_KERNEL;
  std::shared_ptr<Operator> operator_;
  ArgsIoAddrsUpdater args_io_addrs_updater_;
  ArgsPlacement args_placement_{ArgsPlacement::kArgsPlacementHbm};
  uint32_t local_memory_size_ = 0U;  // for simt op

  std::vector<uint64_t> input_data_addrs_;
  std::vector<uint64_t> output_data_addrs_;
  std::vector<uint64_t> workspace_addrs_;
  std::vector<uint64_t> input_mem_types_;
  std::vector<uint64_t> output_mem_types_;
  std::vector<uint64_t> workspace_mem_types_;

  gert::KernelContextHolder sinkable_context_holder_;
  PisToArgs args_total_;
  SinkableOpKernelArgs sinkable_kernel_args_;

  // dump相关
  //uint32_t dump_flag_{RT_KERNEL_DEFAULT};
  bool call_save_dump_ = false;
  std::map<uint64_t, uint64_t> cust_to_relevant_offset_;
  std::vector<uint64_t> l0_dump_list_;
};
}  // namespace ge
#endif  // GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_CUSTOM_TASK_INFO_H_

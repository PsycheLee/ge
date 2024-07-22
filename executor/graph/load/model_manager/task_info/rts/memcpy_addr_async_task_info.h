/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_MEMCPY_ADDR_ASYNC_TASK_INFO_H_
#define GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_MEMCPY_ADDR_ASYNC_TASK_INFO_H_

#include "graph/load/model_manager/task_info/args_io_addrs_updater.h"
#include "graph/load/model_manager/task_info/task_info.h"
#include "graph/op_desc.h"

namespace ge {
class MemcpyAddrAsyncTaskInfo : public TaskInfo {
 public:
  MemcpyAddrAsyncTaskInfo() = default;

  ~MemcpyAddrAsyncTaskInfo() override {
    src_ = nullptr;
    dst_ = nullptr;
  }

  Status Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
              const PisToArgs &args = {}, const PisToPersistentWorkspace &persistent_workspace = {},
              const IowAddrs &iow_addrs = {{}, {}, {}}) override;

  Status Distribute() override;

  Status ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                           TaskRunParam &task_run_param) override;

  Status UpdateHostArgs(const std::vector<uint64_t> &active_mem_base_addr,
                        void *const host_args, const size_t host_args_max_len) override;

  Status GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) override;

  int64_t ParseOpIndex(const domi::TaskDef &task_def) const override;
 private:
  Status SetIoAddrs(const IowAddrs &iow_addrs);
  Status SetQosCfg(const std::shared_ptr<OpDesc> &op_desc);
  Status SetArgsAlignProc(const PisToArgs &args, const std::shared_ptr<OpDesc> &op_desc);
  void *dst_{nullptr};
  uint64_t dst_max_{0U};
  void *src_{nullptr};
  void *args_{nullptr};
  void *device_args_align_{nullptr};
  void *host_args_align_{nullptr};
  uint64_t args_align_offset_{0};
  uint64_t args_io_align_offset_{0};
  uint64_t count_{0U};
  uint32_t kind_{0U};
  uint32_t op_index_{0U};
  DavinciModel *davinci_model_{nullptr};
  uint32_t qosCfg_{0U};
  std::vector<uint64_t> io_addrs_;
  std::vector<uint64_t> io_addr_mem_types_;
  uint32_t args_mem_type_{0U};
  ArgsIoAddrsUpdater args_io_addrs_updater_;
  ArgsPlacement pls_{ArgsPlacement::kArgsPlacementHbm};
};
}  // namespace ge
#endif  // GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_MEMCPY_ADDR_ASYNC_TASK_INFO_H_

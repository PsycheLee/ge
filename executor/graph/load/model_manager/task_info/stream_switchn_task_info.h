/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_STREAM_SWITCHN_TASK_INFO_H_
#define GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_STREAM_SWITCHN_TASK_INFO_H_

#include "graph/load/model_manager/task_info/task_info.h"
#include "graph/op_desc.h"

namespace ge {
class StreamSwitchNTaskInfo : public TaskInfo {
 public:
  StreamSwitchNTaskInfo() = default;

  ~StreamSwitchNTaskInfo() override = default;

  Status Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
              const PisToArgs &args = {}, const PisToPersistentWorkspace &persistent_workspace = {},
              const IowAddrs &iow_addrs = {{}, {}, {}}) override;

  Status Distribute() override;

  Status ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                           TaskRunParam &task_run_param) override;

  int64_t ParseOpIndex(const domi::TaskDef &task_def) const override;

 private:
  Status GetTrueStreamPtr(const OpDescPtr &op_desc, const DavinciModel *const davinci_model);
  Status InputPtrUpdate(const OpDescPtr &op_desc, const DavinciModel *const davinci_model, const IowAddrs &iow_addrs);

  void *input_ptr_{nullptr};
  uint32_t input_size_{0U};
  void *value_ptr_{nullptr};
  rtStream_t *true_stream_ptr_{nullptr};
  uint32_t element_size_{0U};
  rtSwitchDataType_t data_type_{RT_SWITCH_INT64};
  std::vector<rtStream_t> true_stream_list_;
  std::vector<int64_t> value_list_;
};
}
#endif  // GE_GRAPH_LOAD_NEW_MODEL_MANAGER_TASK_INFO_STREAM_SWITCHN_TASK_INFO_H_

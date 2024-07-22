/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_SUBSCRIBER_PROFILER_CANN_PROFILER_H_
#define AIR_CXX_RUNTIME_V2_SUBSCRIBER_PROFILER_CANN_PROFILER_H_
#include "base_executor_profiler.h"
#include "exe_graph/lowering/graph_frame.h"
#include "toolchain/prof_common.h"
#include "core/execution_data.h"
#include "graph/fast_graph/fast_node.h"

namespace gert {
struct MsprofGeProfTensorDataWrapper {
  MsprofGeProfTensorData tensor_info;
  std::vector<Chain *> shapes;
  void FillShapeInfo();
};
class CannProfiler : public BaseExecutorProfiler {
 public:
  static void OnExecuteEvent(int32_t sub_exe_graph_type, CannProfiler *profiler, ExecutorEvent event, const void *node,
                             KernelStatus result);

  explicit CannProfiler(const std::shared_ptr<const SubscriberExtendInfo> &extend_info);

  void InitForCannDevice();

  ge::Status DoDeviceProf(const Node *node, ExecutorEvent event);

  ge::Status DoHostProf(const Node *node, ExecutorEvent event);

  void RecordHostSchData(ExecutorEvent event, MsprofGeProfHostSchData &host_sch_data) const;

  void InitStreamAndDeviceId();

  static ge::Status ReportData(const int32_t device_id, void *const data, const size_t data_size,
                               const std::string &tag_name);

  ge::Status ReportStepInfo(uint32_t tag_id) const;

  Chain *InitOutputChainFromEquivalentDataEdges(
      const bg::ValueHolderPtr &out_shape, std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes);

  void InitForGraphInference();

  void InitForCannHost();

  void Init();

  void SaveDavinciModelId(ExecutorEvent event);
  void IncreaseIterationNum() {
    if (!is_single_op_) {
      ++iteration_num_;
    }
  }

  bool IsSingleOp() const {
    return is_single_op_;
  }

  uint64_t GetIterNum() const {
    return iteration_num_;
  }

  const std::shared_ptr<const SubscriberExtendInfo> &GetExtendInfo() const {
    return extend_info_;
  }

 private:
  ge::Status InitForCannDevice(const ExecutionData *execution_data);
  ge::Status RecordTaskAndTensorInfo(const Node *node);
  void InitTaskInfo(const ge::ComputeGraphPtr &compute_graph, const gert::ExtendedKernelContext *extend_context,
                    const ProfExtendInfo &prof_extend_info, MsprofGeProfTaskData &task_info) const;
  ge::Status InitHostSchData(const ExecutionData &execution_data);
  ge::Status RecordTaskInfo(const Node &node, const int64_t prof_time, const uint32_t task_id,
                            const uint32_t stream_id);
  ge::Status RecordTensorInfo(const Node &node, const int64_t prof_time, const uint32_t task_id,
                              const uint32_t stream_id);
  ge::Status InitTaskAndTensorInfo(const ExecutionData &execution_data, const ge::ComputeGraphPtr &compute_graph);
  ge::Status InitShapeInfo(const ge::ComputeGraphPtr &graph,
                           std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes);
  ge::Status InitOutputShapeInfo(ge::NodePtr &node, std::vector<Chain *> &output_shapes,
                                 std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes);
  ge::Status InitInputShapeInfo(const ge::NodePtr &node, std::vector<Chain *> &input_shapes,
                                std::unordered_map<std::string, ge::FastNode *> &kernel_names_2_exe_nodes);
  void UpdateModelId(const Node *node, ExecutorEvent event);
  void InitShapes();

 private:
  std::shared_ptr<const SubscriberExtendInfo> extend_info_{nullptr};
  bool is_device_prof_inited_{false};
  bool is_host_prof_inited_{false};
  rtStream_t stream_{nullptr};
  int32_t device_id_{0};
  uint32_t model_identity_{0U};
  uint64_t iteration_num_{1UL};
  bool is_single_op_{true};
  std::unordered_map<uint64_t, MsprofGeProfTaskData> name_hashes_to_task_infos_{};
  std::unordered_map<uint64_t, std::vector<MsprofGeProfTensorDataWrapper>> name_hashes_to_tensor_infos_{};
  std::vector<MsprofGeProfTaskData *> task_infos_{};
  std::vector<uint32_t> ai_core_node_flags_{};
  std::vector<MsprofGeProfHostSchData> host_sch_infos_{};
  std::vector<uint64_t> davinci_model_ids_{};
  std::unordered_map<uint64_t, std::vector<Chain *>> name_hashes_to_output_shapes_{};
  std::unordered_map<uint64_t, std::vector<Chain *>> name_hashes_to_input_shapes_{};
};
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_SUBSCRIBER_PROFILER_CANN_PROFILER_H_

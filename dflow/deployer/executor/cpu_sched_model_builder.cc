/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "executor/cpu_sched_model_builder.h"
#include "securec.h"
#include "framework/common/debug/log.h"
#include "runtime/stream.h"
#include "common/debug/ge_log.h"
#include "graph/def_types.h"
#include "graph/manager/util/hcom_ome_util.h"
#include "common/dump/dump_manager.h"
#include "common/checker.h"
#include "executor/cpu_sched_model.h"
#include "executor/cpu_id_resource_manager.h"
#include "exec_runtime/deploy/model_events_builder.h"
#include "executor/dynamic_model_executor.h"
#include "executor/sched_task_info.h"

namespace ge {
namespace {
constexpr const char_t *kCpuSdTaskModelEnqueue = "modelEnqueue";
constexpr const char_t *kCpuSdTaskModelEnqueueBuff = "modelEnqueueBuff";
constexpr const char_t *kCpuSdTaskWaitEndGraph = "modelWaitEndGraph";
constexpr const char_t *kCpuSdTaskModelDequeue = "modelDequeue";
constexpr const char_t *kCpuSdTaskModelBatchDequeue = "modelBatchDequeue";
constexpr const char_t *kCpuSdTaskModelBatchDequeueBuff = "modelBatchDequeueBuff";
constexpr const char_t *kCpuSdTaskMarkStep = "markStep";
constexpr const char_t *kCpuSdTaskModelRepeat = "modelRepeat";
constexpr const char_t *kCpuSdTaskActivateModel = "activeModel";
constexpr const char_t *kCpuSdBatchRecv = "batchRecv";
constexpr const char_t *kCpuSdBatchSend = "batchSend";
constexpr const char_t *kGatherDequeue = "gatherDequeue";

constexpr uint32_t kQueueFlagInput = 0U;
constexpr uint32_t kQueueFlagOutput = 1U;
constexpr uint32_t kClientQueueFlagInput = 2U;
constexpr uint32_t kClientQueueFlagOutput = 3U;
constexpr uint32_t kMaxDumpStepStrLen = 1024U;
constexpr uint32_t kMaxNotifyOrStreamId = 1024U;
constexpr uint32_t kReservedParamsNum = 30U;

struct BatchSendRecvTaskParam {
  uint32_t model_id{};
  uint32_t op_num{};
  int32_t flag{};
  uint64_t hcom_p2p_op_list{};
  uint8_t reserved[16]{};
};

struct QueueOpTaskParam {
  uint32_t queue_id;
  uint64_t mbuf_addr;
};

// for client queue mode
struct QueueOpBuffTaskParam {
  uint32_t queue_id;
  int32_t device_id;
  uint64_t mbuf_addr;
};

struct ModelBatchDequeueTaskParam {
  uint32_t num_inputs;
  uint32_t align_interval;
  uint64_t align_offsets_addr;
  uint64_t queue_ids_addr;
  uint64_t mbuf_addrs_addr;
};

// for client queue mode
struct ModelBatchDequeueBuffTaskParam {
  uint32_t num_inputs;
  uint32_t align_interval;
  uint64_t align_offsets_addr; // value equal to 0 when align is false
  uint64_t queue_ids_addr;
  uint64_t mbuf_addrs_addr;
  uint64_t device_ids_addr;
};

struct MarkStepTaskParam {
  uint32_t group_total_count{1U};
  uint32_t group_index{0U};
  uint32_t group_policy{0U};   // load balance policy
  uint64_t step_id_addr{0UL};  // current step id addr
  uint64_t rsv{0UL};           // for aicpu use
  uint8_t is_not_head{0};      // 非头节点为1
  uint64_t reserved[kReservedParamsNum]{0U};
  char_t dump_step[kMaxDumpStepStrLen]{'\0'};
};
}  // namespace

CpuSchedModelBuilder::CpuSchedModelBuilder(CpuSchedModel &model) : model_(model) {}

uint8_t *CpuSchedModelBuilder::NewTask(const char_t *kernel_name, size_t param_size, uint32_t stream_id) {
  model_.task_params_.emplace_back(std::vector<uint8_t>(param_size));
  auto &param_base = model_.task_params_.back();
  ::ModelTaskInfo task_info{};
  task_info.taskId = task_id_gen_++;
  task_info.kernelName = PtrToValue(kernel_name);
  task_info.paraBase = PtrToValue(param_base.data());
  model_.tasks_[stream_id].emplace_back(task_info);
  return param_base.data();
}

void CpuSchedModelBuilder::AddDequeueTasks(uint32_t stream_id) {
  for (const auto &input_queue_info : input_local_queue_infos_) {
    model_.queues_.emplace_back(::ModelQueueInfo{input_queue_info.first.queue_id, kQueueFlagInput});
    AddQueueOpTask(kCpuSdTaskModelDequeue, input_queue_info.first.queue_id, input_queue_info.second, stream_id);
  }
}

Status CpuSchedModelBuilder::AddMarkStepTask(uint32_t stream_id, bool is_head) {
  auto task_param =
      reinterpret_cast<MarkStepTaskParam *>(NewTask(kCpuSdTaskMarkStep, sizeof(MarkStepTaskParam), stream_id));
  task_param->group_total_count = model_queue_param_.group_total_count;
  task_param->group_index = model_queue_param_.group_index;
  task_param->group_policy = model_queue_param_.group_policy;
  const auto &dump_step = DumpManager::GetInstance().GetDumpProperties(kInferSessionId).GetDumpStep();
  const auto ret = strcpy_s(task_param->dump_step, sizeof(task_param->dump_step), dump_step.c_str());
  if (ret != EOK) {
    REPORT_INNER_ERROR("E19999", "Call strcpy failed, dump_step: %s is too long", dump_step.c_str());
    GELOGE(FAILED, "[Call][strcpy_s] strcpy failed, result: %d, dump_step: %s", ret, dump_step.c_str());
    return FAILED;
  }
  void * const global_step_addr = ValueToPtr(global_step_);
  if (global_step_addr != nullptr) {
    GE_CHK_RT_RET(rtMemset(global_step_addr, sizeof(uint64_t), 0U, sizeof(uint64_t)));
  }
  task_param->step_id_addr = global_step_;
  task_param->is_not_head = is_head ? 0 : 1;
  GELOGI("[Add][MarkStep] group_total_count[%u], group_index[%u], dump_step: %s, is_not_head: %d.",
         task_param->group_total_count, task_param->group_index, task_param->dump_step, task_param->is_not_head);
  return SUCCESS;
}

void CpuSchedModelBuilder::AddActivateTask(uint32_t stream_id) {
  auto task_param = NewTask(kCpuSdTaskActivateModel, sizeof(uint32_t), stream_id);
  *reinterpret_cast<uint32_t *>(task_param) = model_.model_info_.modelId;
}

void CpuSchedModelBuilder::AddWaitEndGraph(uint32_t stream_id) {
  auto task_param = NewTask(kCpuSdTaskWaitEndGraph, sizeof(uint32_t), stream_id);
  *reinterpret_cast<uint32_t *>(task_param) = model_.model_info_.modelId;
}

void CpuSchedModelBuilder::AddEnqueueTasks(uint32_t stream_id) {
  for (const auto &output_queue_info : output_local_queue_infos_) {
    model_.queues_.emplace_back(::ModelQueueInfo{output_queue_info.first.queue_id, kQueueFlagOutput});
    AddQueueOpTask(kCpuSdTaskModelEnqueue, output_queue_info.first.queue_id, output_queue_info.second, stream_id);
  }
  for (const auto &output_queue_info : output_client_queue_infos_) {
    model_.queues_.emplace_back(::ModelQueueInfo{output_queue_info.first.queue_id, kClientQueueFlagOutput});
    AddQueueBuffOpTask(kCpuSdTaskModelEnqueueBuff, output_queue_info.first, output_queue_info.second, stream_id);
  }
}

void CpuSchedModelBuilder::AddModelRepeat(uint32_t stream_id) {
  auto task_param = NewTask(kCpuSdTaskModelRepeat, sizeof(uint32_t), stream_id);
  *reinterpret_cast<uint32_t *>(task_param) = model_.model_info_.modelId;
}

void CpuSchedModelBuilder::AddQueueOpTask(const char_t *kernel_name, uint32_t queue_id,
                                          uintptr_t mbuf_addr, uint32_t stream_id) {
  auto task_param = reinterpret_cast<QueueOpTaskParam *>(
      NewTask(kernel_name, sizeof(uint32_t) + sizeof(uintptr_t), stream_id));
  task_param->queue_id = queue_id;
  task_param->mbuf_addr = mbuf_addr;
}

void CpuSchedModelBuilder::AddQueueBuffOpTask(const char_t *kernel_name, const QueueAttrs &queue_attrs,
                                              uintptr_t mbuf_addr, uint32_t stream_id) {
  auto task_param = reinterpret_cast<QueueOpBuffTaskParam *>(
      NewTask(kernel_name, sizeof(QueueAttrs), stream_id));
  task_param->queue_id = queue_attrs.queue_id;
  task_param->device_id = queue_attrs.device_id;
  task_param->mbuf_addr = mbuf_addr;
}


void CpuSchedModelBuilder::AddBatchDequeueOpTask(uint32_t stream_id) {
  const auto num_inputs = static_cast<uint32_t>(input_local_queue_infos_.size());
  // kernel_args|mbuf_addr_buffer|queue_ids_buffer|align_offsets_buffer
  auto arg_size = sizeof(ModelBatchDequeueTaskParam);
  const auto mbuf_addrs_offset = arg_size;
  const auto mbuf_addrs_size = sizeof(uint64_t) * num_inputs;
  arg_size += mbuf_addrs_size;
  const auto queue_ids_offset = arg_size;
  const auto queue_ids_size = sizeof(uint32_t) * num_inputs;
  arg_size += queue_ids_size;
  const auto align_offsets_offset = arg_size;
  const auto align_offsets_size = sizeof(uint32_t) * num_inputs;
  arg_size += sizeof(uint32_t) * align_offsets_size;

  auto kernel_args = reinterpret_cast<ModelBatchDequeueTaskParam *>(
      NewTask(kCpuSdTaskModelBatchDequeue, arg_size, stream_id));
  kernel_args->num_inputs = num_inputs;
  kernel_args->align_interval = align_interval_;
  kernel_args->align_offsets_addr = PtrToValue(kernel_args) + align_offsets_offset;
  kernel_args->queue_ids_addr = PtrToValue(kernel_args) + queue_ids_offset;
  kernel_args->mbuf_addrs_addr = PtrToValue(kernel_args) + mbuf_addrs_offset;
  for (size_t i = 0; i < input_local_queue_infos_.size(); ++i) {
    const auto &input_queue_info = input_local_queue_infos_[i];
    model_.queues_.emplace_back(::ModelQueueInfo{input_queue_info.first.queue_id, kQueueFlagInput});
    reinterpret_cast<uint32_t *>(kernel_args->align_offsets_addr)[i] = align_offsets_[i];  // checked by caller
    reinterpret_cast<uint32_t *>(kernel_args->queue_ids_addr)[i] = input_queue_info.first.queue_id;
    reinterpret_cast<uint64_t *>(kernel_args->mbuf_addrs_addr)[i] = input_queue_info.second;
  }
}

void CpuSchedModelBuilder::AddBatchDequeueBuffOpTask(uint32_t stream_id) {
  if (input_client_queue_infos_.empty()) {
    GELOGD("There is no client queue to send batch dequeue buff task.");
    return;
  }
  const auto num_inputs = static_cast<uint32_t>(input_client_queue_infos_.size());
  // kernel_args|mbuf_addr_buffer|queue_ids_buffer|align_offsets_buffer
  auto arg_size = sizeof(ModelBatchDequeueBuffTaskParam);

  size_t align_offsets_offset = 0UL;
  if (has_align_attr_) {
    align_offsets_offset = arg_size;
    const auto align_offsets_size = sizeof(uint32_t) * num_inputs;
    arg_size += align_offsets_size;
  }

  const auto queue_ids_offset = arg_size;
  const auto queue_ids_size = sizeof(uint32_t) * num_inputs;
  arg_size += queue_ids_size;

  const auto mbuf_addrs_offset = arg_size;
  const auto mbuf_addrs_size = sizeof(uint64_t) * num_inputs;
  arg_size += mbuf_addrs_size;

  const auto device_id_offset = arg_size;
  const auto device_id_size = sizeof(int32_t) * num_inputs;
  arg_size += device_id_size;

  auto kernel_args = reinterpret_cast<ModelBatchDequeueBuffTaskParam *>(
      NewTask(kCpuSdTaskModelBatchDequeueBuff, arg_size, stream_id));
  kernel_args->num_inputs = num_inputs;
  kernel_args->align_interval = align_interval_;
  kernel_args->align_offsets_addr = has_align_attr_ ? (PtrToValue(kernel_args) + align_offsets_offset) :
                                                      align_offsets_offset;
  kernel_args->queue_ids_addr = PtrToValue(kernel_args) + queue_ids_offset;
  kernel_args->mbuf_addrs_addr = PtrToValue(kernel_args) + mbuf_addrs_offset;
  kernel_args->device_ids_addr = PtrToValue(kernel_args) + device_id_offset;
  for (size_t i = 0; i < input_client_queue_infos_.size(); ++i) {
    const auto &input_queue_info = input_client_queue_infos_[i];
    model_.queues_.emplace_back(::ModelQueueInfo{input_queue_info.first.queue_id, kClientQueueFlagInput});
    if (has_align_attr_) {
      reinterpret_cast<uint32_t *>(kernel_args->align_offsets_addr)[i] = align_offsets_[i];
    }
    reinterpret_cast<uint32_t *>(kernel_args->queue_ids_addr)[i] = input_queue_info.first.queue_id;
    reinterpret_cast<uint64_t *>(kernel_args->mbuf_addrs_addr)[i] = input_queue_info.second;
    reinterpret_cast<int32_t *>(kernel_args->device_ids_addr)[i] = input_queue_info.first.device_id;
  }
}

void CpuSchedModelBuilder::AddInputQueue(QueueAttrs queue_attrs, uintptr_t mbuf_addr) {
  input_local_queue_infos_.emplace_back(std::move(queue_attrs), mbuf_addr);
}

void CpuSchedModelBuilder::AddOutputQueue(QueueAttrs queue_attrs, uintptr_t mbuf_addr) {
  output_local_queue_infos_.emplace_back(std::move(queue_attrs), mbuf_addr);
}

void CpuSchedModelBuilder::AddInputClientQueue(QueueAttrs queue_attrs, uintptr_t mbuf_addr) {
  input_client_queue_infos_.emplace_back(std::move(queue_attrs), mbuf_addr);
}

void CpuSchedModelBuilder::AddOutputClientQueue(QueueAttrs queue_attrs, uintptr_t mbuf_addr) {
  output_client_queue_infos_.emplace_back(std::move(queue_attrs), mbuf_addr);
}

void CpuSchedModelBuilder::AddGatherDequeueTask(uint32_t stream_id) {
  const auto num_inputs = static_cast<uint32_t>(input_client_queue_infos_.size() + input_local_queue_infos_.size());
  GELOGD("Prepare gather dequeue task for input queue num %zu and client queue num %zu",
         input_local_queue_infos_.size(), input_client_queue_infos_.size());
  // memory layout: kernel_args | mbuf_addrs_buffer | mbufs_buffer | queue_ids_buffer | align_offsets_buffer
  auto arg_size = sizeof(GatherDequeueParam);

  const auto queue_ids_offset = arg_size;
  const auto queue_ids_size = sizeof(uint32_t) * num_inputs;
  arg_size += queue_ids_size;

  const auto mbuf_addrs_offset = arg_size;
  const auto mbuf_addrs_size = sizeof(uint64_t) * num_inputs;
  arg_size += mbuf_addrs_size;

  const auto device_id_offset = arg_size;
  const auto device_id_size = sizeof(uint32_t) * num_inputs;
  arg_size += device_id_size;

  const auto device_type_offset = arg_size;
  const auto device_type_size = sizeof(uint32_t) * num_inputs;
  arg_size += device_type_size;

  auto kernel_args = reinterpret_cast<GatherDequeueParam *>(
      NewTask(kGatherDequeue, arg_size, stream_id));
  kernel_args->input_nums = num_inputs;
  kernel_args->inputs_align_max_cache_num = input_align_attrs_.align_max_cache_num;
  kernel_args->inputs_align_timeout = input_align_attrs_.align_timeout;
  kernel_args->inputs_align_drop_out = static_cast<uint32_t>(input_align_attrs_.drop_when_not_align);
  kernel_args->queue_ids_addr = PtrToValue(kernel_args) + queue_ids_offset;
  kernel_args->mbuf_addrs_addr = PtrToValue(kernel_args) + mbuf_addrs_offset;
  kernel_args->queue_device_ids_addr = PtrToValue(kernel_args) + device_id_offset;
  kernel_args->queue_device_type_addr = PtrToValue(kernel_args) + device_type_offset;
  for (size_t i = 0; i < input_client_queue_infos_.size(); ++i) {
    const auto &input_queue_info = input_client_queue_infos_[i];
    model_.queues_.emplace_back(::ModelQueueInfo{input_queue_info.first.queue_id, kClientQueueFlagInput});
    reinterpret_cast<uint32_t *>(kernel_args->queue_ids_addr)[i] = input_queue_info.first.queue_id;
    reinterpret_cast<uint64_t *>(kernel_args->mbuf_addrs_addr)[i] = input_queue_info.second;
    reinterpret_cast<uint32_t *>(kernel_args->queue_device_ids_addr)[i] = input_queue_info.first.device_id;
    reinterpret_cast<uint32_t *>(kernel_args->queue_device_type_addr)[i] = input_queue_info.first.device_type;
  }
  for (size_t i = 0; i < input_local_queue_infos_.size(); ++i) {
    const auto &input_queue_info = input_local_queue_infos_[i];
    model_.queues_.emplace_back(::ModelQueueInfo{input_queue_info.first.queue_id, kQueueFlagInput});
    const auto index = input_client_queue_infos_.size() + i;
    reinterpret_cast<uint32_t *>(kernel_args->queue_ids_addr)[index] = input_queue_info.first.queue_id;
    reinterpret_cast<uint64_t *>(kernel_args->mbuf_addrs_addr)[index] = input_queue_info.second;
    reinterpret_cast<uint32_t *>(kernel_args->queue_device_ids_addr)[index] = input_queue_info.first.device_id;
    reinterpret_cast<uint32_t *>(kernel_args->queue_device_type_addr)[index] = input_queue_info.first.device_type;
  }
  GELOGD("Finish to prepare gather dequeue task, queue num:%zu, max cache num:%u, timeout:%d, drop flag:%u",
         kernel_args->input_nums, kernel_args->inputs_align_max_cache_num, kernel_args->inputs_align_timeout,
         kernel_args->inputs_align_drop_out);
}

void CpuSchedModelBuilder::AddDequeueTasksByAttrs(uint32_t stream_id) {
    if ((input_align_attrs_.align_max_cache_num != 0U) &&
        (input_client_queue_infos_.size() + input_local_queue_infos_.size() > 1UL)) {
      AddGatherDequeueTask(stream_id);
    } else {
      if (has_align_attr_) {
        AddBatchDequeueOpTask(stream_id);
      } else {
        AddDequeueTasks(stream_id);
      }
      AddBatchDequeueBuffOpTask(stream_id);
    }
}

Status CpuSchedModelBuilder::Build() {
  GE_ASSERT_SUCCESS(InitCommOpDescs(), "Failed to init comm op descs");
  GE_ASSERT_SUCCESS(GenModelCfg(), "Failed to generate model config info.");
  GE_ASSERT_TRUE((model_queue_param_.input_events.size() + model_queue_param_.output_events.size() +
                  model_queue_param_.input_queues.size() + model_queue_param_.output_queues.size()) > 0);
  uint32_t stream_id = is_host_ ? GenerateStreamId() : static_cast<uint32_t>(aicpu_stream_id_);
  if (!model_queue_param_.input_events.empty()) {
    AddBatchRecv(stream_id);
  }
  if (!model_queue_param_.input_queues.empty()) {
    AddDequeueTasksByAttrs(stream_id);
  }
  GE_CHK_STATUS_RET(AddMarkStepTask(stream_id, model_queue_param_.is_head), "Add mark step task failed.");
  AddActivateTask(stream_id);
  AddWaitEndGraph(stream_id);
  if (!model_queue_param_.output_events.empty()) {
    AddBatchSend(stream_id);
  }
  if (!model_queue_param_.output_queues.empty()) {
    AddEnqueueTasks(stream_id);
  }
  AddModelRepeat(stream_id);
  auto &model_info = model_.model_info_;
  model_info.queueNum = model_.queues_.size();
  model_info.queues = model_.queues_.data();

  model_.streams_.resize(1);
  auto &stream_info = model_.streams_.back();
  stream_info.streamId = stream_id;
  stream_info.streamFlag = RT_STREAM_AICPU | RT_STREAM_HEAD;
  stream_info.taskNum = model_.tasks_[stream_id].size();
  stream_info.tasks = model_.tasks_[stream_id].data();

  model_info.aicpuStreamNum = model_.streams_.size();
  model_info.streams = model_.streams_.data();
  model_info.abnormalBreak = 0;
  model_info.abnormalEnqueue = 1;
  return SUCCESS;
}

void CpuSchedModelBuilder::SetModelId(uint32_t model_id) {
  model_.model_info_.modelId = model_id;
}

void CpuSchedModelBuilder::SetAicpuStreamId(int32_t stream_id) {
  aicpu_stream_id_ = stream_id;
}

void CpuSchedModelBuilder::SetAlignAttributes(uint32_t align_interval, const std::vector<uint32_t> &align_offsets) {
  align_interval_ = align_interval;
  align_offsets_ = align_offsets;
  has_align_attr_ = true;
}

void CpuSchedModelBuilder::SetModelQueueParam(const ModelQueueParam &model_queue_param) {
  model_queue_param_ = model_queue_param;
}

void CpuSchedModelBuilder::SetGlobalStep(uint64_t global_step) {
  global_step_ = global_step;
}

void CpuSchedModelBuilder::SetInputBufferAddrs(const std::vector<void *> &input_buf_addresses) {
  input_buf_addresses_ = input_buf_addresses;
}

void CpuSchedModelBuilder::SetOutputBufferAddrs(const std::vector<void *> &output_buf_addresses) {
  output_buf_addresses_ = output_buf_addresses;
}

void CpuSchedModelBuilder::SetInputTensor(const std::vector<GeTensorDesc> &input_tensor_descs) {
  input_tensor_descs_ = input_tensor_descs.data();
}

void CpuSchedModelBuilder::SetOutputTensor(const std::vector<GeTensorDesc> &output_tensor_descs) {
  output_tensor_descs_ = output_tensor_descs.data();
}

uint32_t CpuSchedModelBuilder::GenerateStreamId() const {
  static std::atomic<uint32_t> stream_id_gen{1};
  return stream_id_gen++;
}

void CpuSchedModelBuilder::AddBatchRecv(uint32_t stream_id) {
  auto task_param = PtrToPtr<uint8_t, BatchSendRecvTaskParam>(
      NewTask(kCpuSdBatchRecv, sizeof(BatchSendRecvTaskParam), stream_id));
  task_param->model_id = model_.model_info_.modelId;
  task_param->flag = 0UL;
  task_param->op_num = model_.inputs_events_.size();
  task_param->hcom_p2p_op_list = PtrToValue(static_cast<void *>(model_.inputs_events_.data()));
}

void CpuSchedModelBuilder::AddBatchSend(uint32_t stream_id) {
  auto task_param = PtrToPtr<uint8_t, BatchSendRecvTaskParam>(
      NewTask(kCpuSdBatchSend, sizeof(BatchSendRecvTaskParam), stream_id));
  task_param->model_id = model_.model_info_.modelId;
  task_param->flag = 0UL;
  task_param->op_num = model_.outputs_events_.size();
  task_param->hcom_p2p_op_list = PtrToValue(static_cast<void *>(model_.outputs_events_.data()));
}

Status CpuSchedModelBuilder::InitCommOpDesc(const GeTensorDesc &tensor_desc,
                                            const size_t event_index,
                                            const EventNode *event_node,
                                            HcomP2pOpInfo &op_info,
                                            HcomOpDesc &comm_op) const {
  comm_op.flag = 0UL;
  comm_op.schedType = HcomSchedType::HCOM_SCHED_TYPE_OS;
  HcclDataType hccl_data_type;
  GE_CHK_STATUS_RET(HcomOmeUtil::GetHcclDataType(tensor_desc.GetDataType(), hccl_data_type),
                    "[Get][HcclDataType] failed.");
  comm_op.info.p2p.dataType = hccl_data_type;
  int64_t count = 0;
  GE_ASSERT_SUCCESS(HcomOmeUtil::GetHcomP2pCount(tensor_desc, hccl_data_type, comm_op.opType, count),
                    "[Get][HcomP2pCount] failed, hccl_data_type = %d, event_name = %s, op type = %d", hccl_data_type,
                    event_node->event_name.c_str(), comm_op.opType);
  comm_op.info.p2p.count = count;
  comm_op.info.p2p.peerRank = event_node->logic_peer_rank;
  comm_op.info.p2p.tag = event_node->group_tag;
  GE_CHK_BOOL_RET_STATUS(strncpy_s(comm_op.info.p2p.group, HCOM_GROUP_NAME_MAX_LEN, event_node->group_name.c_str(),
                                   event_node->group_name.length()) == EOK,
                         FAILED, "Copy group name failed, src group name = %s.", event_node->group_name.c_str());
  // init p2p op of model info
  GE_CHK_BOOL_RET_STATUS(memcpy_s(static_cast<void *>(&op_info), sizeof(HcomP2pOpInfo),
                                  static_cast<void *>(&comm_op.info.p2p), sizeof(HcomP2pOpInfo)) == EOK,
                         FAILED, "[Copy][GroupName] failed, src group name = %s.", event_node->group_name.c_str());
  GELOGI(
      "Add event op, opType = %d, schedType = %d, addr = %p, hcclDataType = %d, count = %lu, peerRank = %u,"
      "tag = %u, index = %u.",
      comm_op.opType, comm_op.schedType, comm_op.info.p2p.addr, comm_op.info.p2p.dataType, comm_op.info.p2p.count,
      comm_op.info.p2p.peerRank, comm_op.info.p2p.tag, event_index);
  return SUCCESS;
}

Status CpuSchedModelBuilder::InitCommOpDescs() {
  const size_t event_num = model_queue_param_.input_events.size() + model_queue_param_.output_events.size();
  if (event_num == 0UL) {
    GELOGI("Event num is 0, do not need to init comm op descs.");
    return SUCCESS;
  }
  // init comm op param
  const auto input_events_num = model_queue_param_.input_events.size();
  const auto output_events_num = model_queue_param_.output_events.size();
  comm_op_desc_list_.resize(event_num);
  model_comm_op_list_.commOpDescsListAddr = PtrToValue(static_cast<void *>(comm_op_desc_list_.data()));
  model_comm_op_list_.opNum = event_num;
  model_.inputs_events_.resize(input_events_num);
  model_.outputs_events_.resize(output_events_num);
  size_t total_index = 0UL;
  const auto input_num = model_queue_param_.input_queues.size() + input_events_num;
  const size_t input_queue_num = model_queue_param_.input_queues.size();
  for (size_t i = input_queue_num; i < input_num; i++) {
    auto &comm_op = comm_op_desc_list_[total_index];
    comm_op.opType = HcomOperationType::HCOM_OP_TYPE_RECV;
    const auto &input_tensor_desc = input_tensor_descs_[i - input_queue_num];
    comm_op.info.p2p.addr = input_buf_addresses_[i - input_queue_num];
    const auto event_node = static_cast<const EventNode *>(ValueToPtr(model_queue_param_.input_events[total_index]));
    GE_CHECK_NOTNULL(event_node, "[Check][Param] failed");
    GE_ASSERT_SUCCESS(
        InitCommOpDesc(input_tensor_desc, total_index, event_node, model_.inputs_events_[total_index], comm_op),
        "[Init][CommOpDesc] failed, event_index = %d", total_index);
    total_index++;
  }
  size_t output_num = model_queue_param_.output_queues.size() + output_events_num;
  const size_t output_queue_num = model_queue_param_.output_queues.size();
  for (size_t i = output_queue_num; i < output_num; i++) {
    auto &comm_op = comm_op_desc_list_[total_index];
    comm_op.opType = HcomOperationType::HCOM_OP_TYPE_SEND;
    const auto &output_tensor_desc = output_tensor_descs_[i - output_queue_num];
    comm_op.info.p2p.addr = output_buf_addresses_[i - output_queue_num];
    GE_ASSERT_TRUE(total_index >= input_events_num, "total index = %zu can not be less than input_events_num = %zu",
                   total_index, input_events_num);
    const auto event_index = total_index - input_events_num;
    const auto event_node = static_cast<const EventNode *>(ValueToPtr(model_queue_param_.output_events[event_index]));
    GE_CHECK_NOTNULL(event_node, "[Check][Param] failed");
    GE_ASSERT_SUCCESS(
        InitCommOpDesc(output_tensor_desc, event_index, event_node, model_.outputs_events_[event_index], comm_op),
        "[Init][CommOpDesc] failed, event_index = %d", event_index);
    total_index++;
  }
  return SUCCESS;
}

Status CpuSchedModelBuilder::GenModelCfg() {
  if (model_queue_param_.input_events.empty() && model_queue_param_.output_events.empty()) {
    return SUCCESS;
  }
  GELOGD("Begin to generate model config, comm_op_desc_list input_size[%zu], output size[%zu]",
         model_queue_param_.input_events.size(), model_queue_param_.output_events.size());
  model_.model_info_.cfgInfoPtr = reinterpret_cast<uint64_t>(&model_.model_cfg_);
  auto &model_cfg = model_.model_cfg_;
  model_cfg.modelType = static_cast<uint32_t>(ModelType::kModelWithSyncEvent);
  // init rank id
  int32_t rank_id = -1;
  GE_ASSERT_SUCCESS(GetValueFromOption(OPTION_EXEC_RANK_ID, rank_id), "[Get][Val] attr[%s] failed",
                    OPTION_EXEC_RANK_ID);
  model_cfg.rankId = rank_id;
  // init hcom op list
  model_cfg.modelCommOpListAddr = PtrToValue(static_cast<const void *>(&model_comm_op_list_));
  // rank table
  uint64_t rank_table_len = 0UL;
  uint64_t rank_table_addr = 0UL;
  GE_CHK_STATUS_RET(GetValueFromOption(OPTION_EXEC_RANK_TABLE_LEN, rank_table_len));
  GE_CHK_STATUS_RET(GetValueFromOption(OPTION_EXEC_RANK_TABLE_ADDR, rank_table_addr));
  model_cfg.rankTableLen = rank_table_len;
  model_cfg.rankTableAddr = rank_table_addr;
  model_cfg.commGroupsAddr = 0UL;
  GELOGD("Success to generate model config, comm_op_desc_list input_size[%zu], output size[%zu]",
         model_queue_param_.input_events.size(), model_queue_param_.output_events.size());
  return SUCCESS;
}
} // namespace ge

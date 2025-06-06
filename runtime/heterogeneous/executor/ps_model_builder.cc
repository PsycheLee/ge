/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "executor/ps_model_builder.h"
#include "executor/cpu_id_resource_manager.h"
#include "nlohmann/json.hpp"
#include "framework/common/debug/log.h"
#include "runtime/stream.h"
#include "common/debug/ge_log.h"
#include "graph/def_types.h"
#include "graph/ge_context.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "framework/common/runtime_tensor_desc.h"

namespace ge {
namespace {
// inference: aicpu task for LoadModelWithEvent
constexpr const char_t *kCpuSdTaskPrepareMem = "prepareMem";
constexpr const char_t *kCpuSdTaskGetLookupReq = "getLookupReq";
constexpr const char_t *kCpuSdTaskSetLookupResp = "setLookupResp";
constexpr const char_t *kCpuSdTaskStreamRepeat = "streamRepeat";
constexpr const char_t *kCpuSdTaskZeroCpy = "cpuZeroCpy";
// training: aicpu task for loadModelWithEvent
constexpr const char_t *kCpuSdTaskCollGetLookupReq = "collRecvLookupReq";
constexpr const char_t *kCpuSdTaskCollSetLookupResp = "collSendLookupResp";
constexpr const char_t *kCpuSdTaskGetUpdateReq = "getUpdateReq";
constexpr const char_t *kCpuSdTaskSetUpdateResp = "setUpdateResp";
// aicpu task for notify
constexpr const char_t *kCpuSdTaskNotifyRecord = "recordNotify";
constexpr const char_t *kCpuSdTaskNotifyWait = "waitNotify";
// save: aicpu task
constexpr const char_t *kCpuSdTaskRemoteComm = "remoteComm";
// evict hcom group name
constexpr const char *kEvictGroupName = "_set_evict_group_0";
constexpr const char *kServingWorkerList = "_serving_worker_list";
// reserve param num
constexpr size_t kReservedParamsNum = 32UL;
// input buff pool size for lookup subgraph
constexpr uint16_t kLookupInBuffPoolSize = 4U;
// output buff pool size for lookup subgraph
constexpr uint16_t kLookupOutBuffPoolSize = 10U;
// input buff pool size for update subgraph
constexpr uint16_t kUpdateKeyInBuffPoolSize = 2U;
constexpr uint16_t kUpdateGradInBuffPoolSize = 2U;
constexpr uint16_t kUpdateTableIdInBuffPoolSize = 2U;
constexpr uint16_t kUpdateGlobalStepInBuffPoolSize = 2U;
// output buff pool size for update subgraph
constexpr uint16_t kUpdateOutBuffPoolSize = 0U;
constexpr uint64_t kUpdateOutBuffSize = 0U;
// input num for lookup subgraph
constexpr uint32_t kLookupInputNum = 2U;
// output num for lookup subgraph
constexpr uint32_t kLookupOutputNum = 1U;
// input num for update subgraph
constexpr int32_t kOtherOptUpdateInputNum = 3;
constexpr uint32_t kUpdateInputNum = 4U;
constexpr uint32_t kOtherUpdateInputNum = 3U;
// output num for update subgraph
constexpr uint32_t kUpdateOutputNum = 0U;
// input num for save and restore subgraph
constexpr uint32_t kSaveInputNum = 2U;
// input num for evict subgraph
constexpr uint32_t kEvictInputNum = 1U;
// output num for save subgraph
constexpr uint32_t kSaveOutputNum = 0U;
// comm op desc num for save subgraph
constexpr size_t kCommOpDescNumForSaveGraph = 2UL;
// padding input count
constexpr size_t kPaddingInputCount = 64UL;
// padding input for save subgraph
constexpr size_t kPaddingInput = 4096UL;
// default root rank
constexpr uint32_t kDefaultRootRank = 0U;
// input num for save and restore subgraph
constexpr uint32_t kSavePsIdInBuffPoolSize = 1U;
constexpr uint32_t kSaveStepInBuffPoolSize = 1U;
constexpr uint16_t kSaveOutBuffPoolSize = 0U;
// input num for evict subgraph
constexpr uint32_t kEvictInBuffPoolSize = 1U;
// lookup model inputBuffSize should multiply by 2 when use counter filter
constexpr int32_t kCounterFilterInputSize = 2;
constexpr int32_t kUseCounterFilter = 1;
constexpr uint32_t kMaxSaveBuffNum = 8U;

struct PrepareMemTaskParam {
  uint32_t model_id;       // model id
  uint64_t in_buff_size;   // input buffer size
  uint64_t out_buff_size;  // output buffer size
  uint32_t in_buff_num;    // in buff num
  uint32_t out_buff_num;   // out buff num
  uint64_t in_buff_ptr;    // input buffer(mbuf) secondary pointer
  uint64_t out_buff_ptr;   // output buffer(mbuf) secondary pointer
  uint64_t reserved[kReservedParamsNum];
};

struct GetRemoteReqTaskParam {
  uint32_t model_id;       // model id
  uint64_t in_buff_ptr;    // input buffer(mbuf) secondary pointer
  uint32_t in_buff_num;    // input buffer num
  bool sync_flag;          // sync flag (false: async, true: sync)
  uint64_t embedding_dim;  // embedding_dim
  uint64_t reserved[kReservedParamsNum - 1];
};

struct SetRemoteRespTaskParam {
  uint32_t model_id;        // model id
  uint64_t in_buff_ptr;     // input buffer(mbuf) secondary pointer
  uint32_t in_buff_num;     // input buffer num
  uint64_t out_buff_ptr;    // output buffer(mbuf) secondary pointer
  uint32_t out_buff_num;    // output buffer num
  bool sync_flag;           // sync flag (false: async, true: sync)
  uint64_t reserved[kReservedParamsNum];
};

struct StreamRepeatTaskParam {
  uint32_t model_id;   // model id
  uint32_t stream_id;  // stream id
};

struct AicpuNotifyParam {
  volatile uint32_t notify_id;  // notify id
  volatile uint16_t ret_code;   // ret code
};

struct CpuZeroCpyParam {
  uint32_t addr_num;
  uint64_t src_addr_list;
  uint64_t dst_addr_list;
};

struct RemoteCommParam {
  uint64_t hcom_op_desc_addr;
  uint64_t buff_addr[kMaxSaveBuffNum];
  uint32_t buff_len = 0U;
};
}  // namespace

static void from_json(const nlohmann::json &j, HcomCommGroup &comm_group) {
  j.at("group_name").get_to(comm_group.group_name);
  j.at("group_rank_list").get_to(comm_group.group_rank_list);
}

PsModelBuilder::PsModelBuilder(CpuSchedModel &model, EmbeddingGraphFlag graph_flag, int32_t ps_id) :
  CpuSchedModelBuilder(model),
  embedding_graph_flag_(graph_flag),
  ps_id_(ps_id) {
}

PsModelBuilder::~PsModelBuilder() {
  NotifyIdResourceManager::GetInstance().DeAllocate(notify_ids_);
  CpuIdResourceManager::GetInstance().FreeAicpuStreamId(stream_ids_);
}

void PsModelBuilder::AddInput(uintptr_t mbuf_addr) {
  input_infos_.emplace_back(mbuf_addr);
}

void PsModelBuilder::AddOutput(uintptr_t mbuf_addr) {
  output_infos_.emplace_back(mbuf_addr);
}

void PsModelBuilder::AddPrepareInput(uintptr_t mbuf_addr) {
  prepare_input_infos_.emplace_back(mbuf_addr);
}

void PsModelBuilder::AddPrepareOutput(uintptr_t mbuf_addr) {
  prepare_output_infos_.emplace_back(mbuf_addr);
}

Status PsModelBuilder::GenModelCfg(const GeRootModelPtr &root_model) {
  GE_CHECK_NOTNULL(root_model);
  const auto &root_graph = root_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  GELOGD("Begin to generate model config, root_graph name is %s, embedding_graph_flag_ = %d.",
         root_graph->GetName().c_str(), static_cast<int32_t>(embedding_graph_flag_));
  return ((embedding_graph_flag_ == EmbeddingGraphFlag::kExportGraphFlag) ||
          (embedding_graph_flag_ == EmbeddingGraphFlag::kEvictGraphFlag) ||
          (embedding_graph_flag_ == EmbeddingGraphFlag::kImportGraphFlag)) ?
          GenModelCfgForSaveOrEvictGraph(root_model) : GenModelCfgForLookupOrUpdateGraph(root_model);
}

Status PsModelBuilder::CalculateInOutPoolSize(const ComputeGraphPtr &root_graph) {
  auto &model_cfg = model_.model_cfg_;
  if (embedding_graph_flag_ == EmbeddingGraphFlag::kCollUpdateGraphFlag) {
    in_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kUpdateKeyInBuffPoolSize));
    in_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kUpdateGradInBuffPoolSize));
    in_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kUpdateTableIdInBuffPoolSize));
    if (graph_input_nums_ != kOtherOptUpdateInputNum) {
      in_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kUpdateGlobalStepInBuffPoolSize));
    }
    model_cfg.inputNum = (graph_input_nums_ == kOtherOptUpdateInputNum) ? kOtherUpdateInputNum : kUpdateInputNum;
    out_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kUpdateOutBuffPoolSize));
    model_cfg.outputNum = kUpdateOutputNum;
    model_cfg.memoryRegister = false;
  } else {
    in_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kLookupInBuffPoolSize));
    in_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kLookupInBuffPoolSize));
    out_buf_pool_sizes_.emplace_back(static_cast<uint16_t>(kLookupOutBuffPoolSize));
    model_cfg.inputNum = kLookupInputNum;
    model_cfg.outputNum = kLookupOutputNum;
    model_cfg.memoryRegister = true;
    std::vector<int32_t> serving_worker_list;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetListInt(root_graph, kServingWorkerList,
                                                 serving_worker_list), FAILED, "Failed to get attr:%s from graph %s.",
                           kServingWorkerList, root_graph->GetName().c_str());
    if (embedding_graph_flag_ == EmbeddingGraphFlag::kCollLookupGraphFlag){
      serving_worker_list_ = serving_worker_list;
      GE_CHECK_GE(serving_worker_list_.size(), 1);
    }
    size_t clientRankNum = serving_worker_list_.size();
    model_cfg.clientRankNum = clientRankNum;
    model_cfg.clientRankAddr = ge::PtrToValue(serving_worker_list_.data());
    GELOGI("Success to set lookup model client rank num is %d", clientRankNum);
  }
  model_cfg.inBuffPoolSizeAddr = ge::PtrToValue(in_buf_pool_sizes_.data());
  model_cfg.outBuffPoolSizeAddr = ge::PtrToValue(out_buf_pool_sizes_.data());
  return SUCCESS;
}

Status PsModelBuilder::CalculateBuffSize(::ModelCfgInfo &model_cfg, size_t max_num, size_t embedding_dim,
                                         int32_t use_counter_filter) {
  if (embedding_graph_flag_ != EmbeddingGraphFlag::kCollUpdateGraphFlag) {
    if (use_counter_filter == kUseCounterFilter) {
      in_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) + sizeof(int32_t)));
      in_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) +
                                                            kCounterFilterInputSize * max_num * sizeof(int64_t)));
      out_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) +
                                                             max_num * sizeof(float32_t) * embedding_dim));
      // inform cpusd whether to use counter filter
      model_cfg.supportCounterFilter = 1;
    } else {
      in_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) + sizeof(int32_t)));
      in_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) +
                                                            max_num * sizeof(int64_t)));
      out_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) +
                                                             max_num * sizeof(float32_t) * embedding_dim));
      model_cfg.supportCounterFilter = 0;
    }
    model_cfg.inBuffSizeAddr = ge::PtrToValue(in_buf_sizes_.data());
    model_cfg.outBuffSizeAddr = ge::PtrToValue(out_buf_sizes_.data());
    return SUCCESS;
  }
  // get worker num
  int32_t worker_num = 1;
  GE_CHK_STATUS_RET(GetInt32ValueFromOption(OPTION_EXEC_WORKER_NUM, worker_num),
                    "Failed to get worker num from option.");
  GELOGI("option:%s value is %d.", OPTION_EXEC_WORKER_NUM, worker_num);

  size_t keys_size = sizeof(RuntimeTensorDesc) + max_num * sizeof(int64_t) * static_cast<size_t>(worker_num);
  size_t gradients_size = sizeof(RuntimeTensorDesc) +
                          max_num * sizeof(float32_t) * embedding_dim * static_cast<size_t>(worker_num);
  in_buf_sizes_.emplace_back(static_cast<uint64_t>(gradients_size));
  in_buf_sizes_.emplace_back(static_cast<uint64_t>(keys_size));
  in_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) + sizeof(int32_t)));
  if (graph_input_nums_ != kOtherOptUpdateInputNum) {
    in_buf_sizes_.emplace_back(static_cast<uint64_t>(sizeof(RuntimeTensorDesc) + sizeof(int32_t)));
  }
  out_buf_sizes_.emplace_back(static_cast<uint64_t>(0UL));
  model_cfg.inBuffSizeAddr = ge::PtrToValue(in_buf_sizes_.data());
  model_cfg.outBuffSizeAddr = ge::PtrToValue(out_buf_sizes_.data());
  GELOGI("Optimize graph, grad inBuffSize = %lu, key inBuffSize = %lu",
         static_cast<uint64_t>(gradients_size), static_cast<uint64_t>(keys_size));
  return SUCCESS;
}

Status PsModelBuilder::Build() {
  return ((embedding_graph_flag_ == EmbeddingGraphFlag::kExportGraphFlag) ||
          (embedding_graph_flag_ == EmbeddingGraphFlag::kEvictGraphFlag) ||
          (embedding_graph_flag_ == EmbeddingGraphFlag::kImportGraphFlag)) ?
          BuildForSaveOrEvictGraph() : BuildForLookupOrUpdateGraph();
}

Status PsModelBuilder::AddPrepareMem(uint32_t stream_id) {
  auto task_param = reinterpret_cast<PrepareMemTaskParam *>(
      NewTask(kCpuSdTaskPrepareMem, sizeof(PrepareMemTaskParam), stream_id));
  task_param->model_id = model_.model_info_.modelId;
  task_param->in_buff_size = model_.model_cfg_.inBuffSizeAddr;
  task_param->out_buff_size = model_.model_cfg_.outBuffSizeAddr;
  task_param->in_buff_num = prepare_input_infos_.size();
  task_param->out_buff_num = prepare_output_infos_.size();
  task_param->in_buff_ptr = PtrToValue(prepare_input_infos_.data());
  task_param->out_buff_ptr = PtrToValue(prepare_output_infos_.data());
  return SUCCESS;
}

Status PsModelBuilder::AddGetRemoteReq(uint32_t stream_id) {
  const char_t *kernel_name = kCpuSdTaskGetUpdateReq;
  if (embedding_graph_flag_ == EmbeddingGraphFlag::kLookupGraphFlag) {
    kernel_name = kCpuSdTaskGetLookupReq;
  } else if (embedding_graph_flag_ == EmbeddingGraphFlag::kCollLookupGraphFlag) {
    kernel_name = kCpuSdTaskCollGetLookupReq;
  }
  auto task_param = reinterpret_cast<GetRemoteReqTaskParam *>(
      NewTask(kernel_name, sizeof(GetRemoteReqTaskParam), stream_id));
  task_param->model_id = model_.model_info_.modelId;
  task_param->in_buff_ptr = PtrToValue(prepare_input_infos_.data());
  task_param->in_buff_num = (embedding_graph_flag_ == EmbeddingGraphFlag::kCollUpdateGraphFlag)
                                ? ((graph_input_nums_ == kOtherOptUpdateInputNum)
                                       ? kOtherUpdateInputNum : kUpdateInputNum) : kLookupInputNum;
  task_param->sync_flag = true;     // true: sync; false: async
  task_param->embedding_dim = static_cast<uint64_t>(embedding_dim_);
  return SUCCESS;
}

Status PsModelBuilder::AddCpuZeroCpyForInput(uint32_t stream_id) {
  if (prepare_input_infos_.empty()) {
    GELOGI("Input num is 0, no need add zero cpy for input, stream_id = %u.", stream_id);
    return SUCCESS;
  }
  auto task_param = reinterpret_cast<CpuZeroCpyParam *>(
      NewTask(kCpuSdTaskZeroCpy, sizeof(CpuZeroCpyParam), stream_id));
  task_param->addr_num = static_cast<uint32_t>(prepare_input_infos_.size());
  task_param->src_addr_list = PtrToValue(prepare_input_infos_.data());
  task_param->dst_addr_list = PtrToValue(input_infos_.data());
  return SUCCESS;
}

Status PsModelBuilder::AddCpuZeroCpyForOutput(uint32_t stream_id) {
  if (prepare_output_infos_.empty()) {
    GELOGI("Output num is 0, no need add zero cpy for output, stream_id = %u.", stream_id);
    return SUCCESS;
  }
  auto task_param = reinterpret_cast<CpuZeroCpyParam *>(
      NewTask(kCpuSdTaskZeroCpy, sizeof(CpuZeroCpyParam), stream_id));
  task_param->addr_num = static_cast<uint32_t>(prepare_output_infos_.size());
  task_param->src_addr_list = PtrToValue(prepare_output_infos_.data());
  task_param->dst_addr_list = PtrToValue(output_infos_.data());
  return SUCCESS;
}

Status PsModelBuilder::AddNotifyRecord(uint32_t notify_id, uint32_t stream_id) {
  auto task_param = reinterpret_cast<AicpuNotifyParam *>(
      NewTask(kCpuSdTaskNotifyRecord, sizeof(AicpuNotifyParam), stream_id));
  task_param->notify_id = notify_id;
  return SUCCESS;
}

Status PsModelBuilder::AddNotifyWait(uint32_t notify_id, uint32_t stream_id) {
  auto task_param = reinterpret_cast<AicpuNotifyParam *>(
      NewTask(kCpuSdTaskNotifyWait, sizeof(AicpuNotifyParam), stream_id));
  task_param->notify_id = notify_id;
  return SUCCESS;
}

Status PsModelBuilder::AddStreamRepeat(uint32_t stream_id) {
  auto task_param = reinterpret_cast<StreamRepeatTaskParam *>(
      NewTask(kCpuSdTaskStreamRepeat, sizeof(StreamRepeatTaskParam), stream_id));
  task_param->model_id = model_.model_info_.modelId;
  task_param->stream_id = stream_id;
  return SUCCESS;
}

Status PsModelBuilder::AddSetRemoteResp(uint32_t stream_id) {
  const char_t *kernel_name = kCpuSdTaskSetUpdateResp;
  if (embedding_graph_flag_ == EmbeddingGraphFlag::kLookupGraphFlag) {
    kernel_name = kCpuSdTaskSetLookupResp;
  } else if (embedding_graph_flag_ == EmbeddingGraphFlag::kCollLookupGraphFlag) {
    kernel_name = kCpuSdTaskCollSetLookupResp;
  }
  auto task_param = reinterpret_cast<SetRemoteRespTaskParam *>(
      NewTask(kernel_name, sizeof(SetRemoteRespTaskParam), stream_id));
  task_param->model_id = model_.model_info_.modelId;
  task_param->in_buff_ptr = PtrToValue(input_infos_.data());
  task_param->in_buff_num = (embedding_graph_flag_ == EmbeddingGraphFlag::kCollUpdateGraphFlag)
                            ? ((graph_input_nums_ == kOtherOptUpdateInputNum)
                               ? kOtherUpdateInputNum : kUpdateInputNum) : kLookupInputNum;
  task_param->out_buff_ptr = PtrToValue(output_infos_.data());
  task_param->out_buff_num =
      (embedding_graph_flag_ == EmbeddingGraphFlag::kCollUpdateGraphFlag) ? kUpdateOutputNum : kLookupOutputNum;
  task_param->sync_flag = true;     // true: sync; false: async
  return SUCCESS;
}

Status PsModelBuilder::AddCollRemoteCommTask(uint32_t stream_id, size_t index, uint32_t len) {
  const char_t *kernel_name = kCpuSdTaskRemoteComm;
  auto task_param = reinterpret_cast<RemoteCommParam *>(NewTask(kernel_name, sizeof(RemoteCommParam), stream_id));
  task_param->hcom_op_desc_addr = PtrToValue(static_cast<void *>(hcom_op_descs_.data() + index));
  task_param->buff_len = len;
  for (uint32_t i = 0U; i < len; i++) {
    task_param->buff_addr[i] = input_infos_.empty() ? 0UL : input_infos_[i];
  }
  return SUCCESS;
}

Status PsModelBuilder::GetInt32ValueFromOption(const char *option_name, int32_t &value) const {
  std::string option_value;
  if ((GetContext().GetOption(option_name, option_value) != GRAPH_SUCCESS) || option_value.empty()) {
    GELOGE(FAILED, "Get option: %s failed.", option_name);
    return FAILED;
  }
  return ConvertToInt32(option_value, value);
}

Status PsModelBuilder::GetUint64ValueFromOption(const char *option_name, uint64_t &value) const {
  std::string option_value;
  if ((GetContext().GetOption(option_name, option_value) != GRAPH_SUCCESS) || option_value.empty()) {
    GELOGE(FAILED, "Get option: %s failed.", option_name);
    return FAILED;
  }
  try {
    value = std::stoull(option_value);
  } catch (std::out_of_range &) {
    GELOGE(FAILED, "Option: %s value:%s is out of range.", option_name, option_value.c_str());
    return FAILED;
  } catch (std::invalid_argument &) {
    GELOGE(FAILED, "Option: %s value:%s is invalid.", option_name, option_value.c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status PsModelBuilder::GenModelCfgForSaveOrEvictGraph(const GeRootModelPtr &root_model) {
  // no need to check root_model and root_graph nullptr
  const auto root_graph = root_model->GetRootGraph();
  auto &model_cfg = model_.model_cfg_;
  model_cfg.modelType = static_cast<uint32_t>(ModelType::kModelWithSyncEvent);
  if (embedding_graph_flag_ == EmbeddingGraphFlag::kEvictGraphFlag) {
    in_buf_pool_sizes_.emplace_back(kEvictInBuffPoolSize);
    in_buf_sizes_.emplace_back(sizeof(RuntimeTensorDesc) + sizeof(int32_t));
    model_cfg.inputNum = kEvictInputNum;
  } else {
    in_buf_pool_sizes_.emplace_back(kSavePsIdInBuffPoolSize);
    in_buf_pool_sizes_.emplace_back(kSaveStepInBuffPoolSize);
    in_buf_sizes_.emplace_back(sizeof(RuntimeTensorDesc) + sizeof(int32_t));
    in_buf_sizes_.emplace_back(sizeof(RuntimeTensorDesc) + sizeof(int64_t));
    model_cfg.inputNum = kSaveInputNum;
  }
  out_buf_pool_sizes_.emplace_back(kSaveOutBuffPoolSize);
  out_buf_sizes_.emplace_back(0UL);
  model_cfg.inBuffSizeAddr = ge::PtrToValue(in_buf_sizes_.data());
  model_cfg.outBuffSizeAddr = ge::PtrToValue(out_buf_sizes_.data());
  model_cfg.inBuffPoolSizeAddr = ge::PtrToValue(in_buf_pool_sizes_.data());
  model_cfg.outBuffPoolSizeAddr = ge::PtrToValue(out_buf_pool_sizes_.data());
  model_cfg.outputNum = kSaveOutputNum;
  model_cfg.memoryRegister = true;
  model_cfg.tagId = -1;
  model_cfg.psId = ps_id_;
  hcclCommName_ = "hccl-worldgroup";
  model_cfg.hcclTimeOut = -1;
  model_cfg.hcclCommNameAddr = ge::PtrToValue(hcclCommName_.data());;
  // set rank id and rank table
  GE_CHK_STATUS_RET(SetRankTable(model_cfg), "Failed to set rank table for model_cfg.");
  // create commGroups
  GE_CHK_STATUS_RET(CreateCommGroups(model_cfg), "Failed to create comm group for model_cfg.");
  // create commOpLists
  GE_CHK_STATUS_RET(CreateCommOpList(model_cfg), "Failed to create comm op list for model_cfg.");
  return SUCCESS;
}

Status PsModelBuilder::GenModelCfgForLookupOrUpdateGraph(const GeRootModelPtr &root_model) {
  // no need to check root_model and root_graph nullptr
  const auto root_graph = root_model->GetRootGraph();
  // calculate inout buf pool size, include input/output num
  GE_CHK_STATUS_RET(CalculateInOutPoolSize(root_graph),
                    "Failed to calculate inout buf pool size for lookup/update model.");
  auto &model_cfg = model_.model_cfg_;
  // get max num
  int32_t max_num = 0;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(root_graph, ATTR_NAME_MAX_KEY_NUM, max_num),
                         FAILED, "Failed to get attr:%s.", ATTR_NAME_MAX_KEY_NUM.c_str());
  GELOGD("Embedding attr:%s value is %d, root graph name = %s.",
         ATTR_NAME_MAX_KEY_NUM.c_str(), max_num, root_graph->GetName().c_str());
  // get embedding dim
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(root_graph, ATTR_NAME_EMBEDDING_DIM, embedding_dim_),
                         FAILED, "Failed to get attr:%s.", ATTR_NAME_MAX_KEY_NUM.c_str());
  GELOGD("Embedding attr:%s value is %d, root graph name = %s.",
         ATTR_NAME_EMBEDDING_DIM.c_str(), embedding_dim_, root_graph->GetName().c_str());
  int32_t use_counter_filter = -1;
  if (embedding_graph_flag_ == EmbeddingGraphFlag::kCollLookupGraphFlag) {
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(root_graph, "_use_counter_filter", use_counter_filter),
                           FAILED, "Failed to get attr:%s.", ATTR_NAME_USE_COUNTER_FILTER.c_str());
  }
  // calculate inBuffSize and outBuffSize
  GE_CHK_STATUS_RET_NOLOG(CalculateBuffSize(model_cfg, static_cast<size_t>(max_num),
                                            static_cast<size_t>(embedding_dim_), use_counter_filter));
  // get and set tag id
  int32_t tag_id = 0;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(root_graph, ATTR_NAME_TAG_ID, tag_id), FAILED,
                         "Failed to get attr:%s.", ATTR_NAME_TAG_ID.c_str());
  GELOGD("Embedding attr:%s value is %d, root graph name = %s.",
         ATTR_NAME_TAG_ID.c_str(), tag_id, root_graph->GetName().c_str());
  model_cfg.tagId = tag_id;
  // get and set rank table
  GE_CHK_STATUS_RET(SetRankTable(model_cfg), "Failed to set rank table and role table for modelCfg.");
  model_cfg.commGroupsAddr = 0UL;
  // set ps id
  model_cfg.psId = ps_id_;
  GELOGD("Succeed to generate model config, root graph name = %s.", root_graph->GetName().c_str());
  return SUCCESS;
}

Status PsModelBuilder::CreateCommOpList(::ModelCfgInfo &model_cfg) {
  hcom_op_descs_.resize(kCommOpDescNumForSaveGraph);
  save_graph_inputs_.resize((kCommOpDescNumForSaveGraph + 1) * kPaddingInput);
  // create broadcast op desc
  ::HcomOpDesc &broadcast_op_desc = hcom_op_descs_[0UL];
  broadcast_op_desc.opType = HcomOperationType::HCOM_OP_TYPE_BROADCAST;
  broadcast_op_desc.schedType = HcomSchedType::HCOM_SCHED_TYPE_OS;
  broadcast_op_desc.flag |= 0x1;
  std::string group_name = hcom_comm_groups_[0UL].group_name; // only one group
  GE_CHECK_LE(group_name.length() + 1UL, HCOM_GROUP_NAME_MAX_LEN);
  GE_CHK_BOOL_RET_STATUS(memcpy_s(broadcast_op_desc.info.coll.group, HCOM_GROUP_NAME_MAX_LEN,
                                  group_name.c_str(), group_name.length() + 1UL) == EOK,
                         FAILED, "Copy broadcast group name:%s failed.", group_name.c_str());
  uint64_t data_addr = PtrToValue(save_graph_inputs_.data());
  uint64_t offset_addr = (data_addr / kPaddingInput + 1) * kPaddingInput;
  broadcast_op_desc.info.coll.inputAddr = PtrToPtr<void, uint64_t>(ValueToPtr(offset_addr));
  broadcast_op_desc.info.coll.outputAddr = nullptr;
  broadcast_op_desc.info.coll.count = kPaddingInputCount; // padding to 64
  broadcast_op_desc.info.coll.dataType = (embedding_graph_flag_ == EmbeddingGraphFlag::kEvictGraphFlag) ?
                                         HcclDataType::HCCL_DATA_TYPE_UINT64 : HcclDataType::HCCL_DATA_TYPE_INT64;
  broadcast_op_desc.info.coll.root = kDefaultRootRank;
  // create gather op desc
  ::HcomOpDesc &gather_op_desc = hcom_op_descs_[1UL];
  gather_op_desc.opType = HcomOperationType::HCOM_OP_TYPE_GATHER;
  gather_op_desc.schedType = HcomSchedType::HCOM_SCHED_TYPE_OS;
  gather_op_desc.flag |= 0x1;
  GE_CHK_BOOL_RET_STATUS(memcpy_s(gather_op_desc.info.coll.group, HCOM_GROUP_NAME_MAX_LEN,
                                  group_name.c_str(), group_name.length() + 1UL) == EOK,
                         FAILED, "Copy gather group name:%s failed.", group_name.c_str());
  gather_op_desc.info.coll.inputAddr = PtrToPtr<void, uint64_t>(ValueToPtr(offset_addr + kPaddingInput));
  gather_op_desc.info.coll.outputAddr = nullptr;
  gather_op_desc.info.coll.count = kPaddingInputCount;
  gather_op_desc.info.coll.dataType = (embedding_graph_flag_ == EmbeddingGraphFlag::kEvictGraphFlag) ?
                                      HcclDataType::HCCL_DATA_TYPE_UINT64 : HcclDataType::HCCL_DATA_TYPE_INT64;
  gather_op_desc.info.coll.root = kDefaultRootRank;

  comm_ops_info_.commOpDescsListAddr = reinterpret_cast<uint64_t>(hcom_op_descs_.data());
  comm_ops_info_.opNum = static_cast<uint32_t>(hcom_op_descs_.size());
  model_cfg.modelCommOpListAddr = reinterpret_cast<uint64_t>(&comm_ops_info_);
  return SUCCESS;
}

Status PsModelBuilder::CreateCommGroups(::ModelCfgInfo &model_cfg) {
  std::string comm_groups_str;
  if ((GetContext().GetOption(OPTION_EXEC_HCOM_GROUPLIST, comm_groups_str) != GRAPH_SUCCESS) ||
      comm_groups_str.empty()) {
    GELOGE(FAILED, "Get option:%s failed.", OPTION_EXEC_HCOM_GROUPLIST);
    return FAILED;
  }
  GELOGD("Succeed to get option:%s, value:%s.", OPTION_EXEC_HCOM_GROUPLIST, comm_groups_str.c_str());
  try {
    nlohmann::json js = nlohmann::json::parse(comm_groups_str);
    hcom_comm_groups_ = js.get<std::vector<HcomCommGroup>>();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Parse comm groups failed, comm_groups_str = %s, exception = %s.",
           comm_groups_str.c_str(), e.what());
    return FAILED;
  }
  // trans to aicpu comm groups
  for (auto &group : hcom_comm_groups_) {
    if (group.group_name == kEvictGroupName) {
      break;
    }
    ::CommGroup comm_group = {
      .groupName = group.group_name.c_str(),
      .rankNum = static_cast<uint32_t>(group.group_rank_list.size()),
      .rankIds = group.group_rank_list.data(),
    };
    comm_groups_.emplace_back(comm_group);
    GELOGD("Comm group name is %s, rank num is %u.", comm_group.groupName, comm_group.rankNum);
  }
  GE_CHK_BOOL_RET_STATUS(!comm_groups_.empty(), FAILED, "Comm group does not exist. Please check.");
  comm_groups_info_.groupNum = static_cast<uint32_t>(comm_groups_.size());
  comm_groups_info_.groups = comm_groups_.data();
  model_cfg.commGroupsAddr = reinterpret_cast<uint64_t>(&comm_groups_info_);
  return SUCCESS;
}

Status PsModelBuilder::SetRankTable(::ModelCfgInfo &model_cfg) const {
  // rank id
  int32_t rank_id = -1;
  GE_CHK_STATUS_RET(GetInt32ValueFromOption(OPTION_EXEC_RANK_ID, rank_id),
                    "Failed to get rank_id from option");
  model_cfg.rankId = rank_id;
  // rank table
  uint64_t rank_table_len = 0UL;
  uint64_t rank_table_addr = 0UL;
  GE_CHK_STATUS_RET(GetUint64ValueFromOption(OPTION_EXEC_RANK_TABLE_LEN, rank_table_len),
                    "Failed to get rank_table_len from option");
  GE_CHK_STATUS_RET(GetUint64ValueFromOption(OPTION_EXEC_RANK_TABLE_ADDR, rank_table_addr),
                    "Failed to get rank_table_addr from option");
  model_cfg.rankTableLen = rank_table_len;
  model_cfg.rankTableAddr = rank_table_addr;
  // role table
  uint64_t role_table_len = 0UL;
  uint64_t role_table_addr = 0UL;
  GE_CHK_STATUS_RET(GetUint64ValueFromOption(OPTION_EXEC_ROLE_TABLE_LEN, role_table_len),
                    "Failed to get role_table_len from option");
  GE_CHK_STATUS_RET(GetUint64ValueFromOption(OPTION_EXEC_ROLE_TABLE_ADDR, role_table_addr),
                    "Failed to get role_table_addr from option");
  model_cfg.roleTableLen = role_table_len;
  model_cfg.roleTableAddr = role_table_addr;
  return SUCCESS;
}

Status PsModelBuilder::BuildForLookupOrUpdateGraph() {
  auto &model_info = model_.model_info_;
  model_info.cfgInfoPtr = reinterpret_cast<uint64_t>(&model_.model_cfg_);
  model_info.queueNum = 0U;
  model_info.queues = model_.queues_.data();

  uint32_t head_stream_id = 0;
  uint32_t next_stream_id = 0;
  GE_CHK_STATUS_RET(CpuIdResourceManager::GetInstance().GenerateAicpuStreamId(head_stream_id),
                    "Failed to Generate stream id");
  stream_ids_.emplace_back(head_stream_id);
  GE_CHK_STATUS_RET(CpuIdResourceManager::GetInstance().GenerateAicpuStreamId(next_stream_id),
                    "Failed to Generate stream id");
  stream_ids_.emplace_back(next_stream_id);
  uint32_t first_notify_id = 0;
  uint32_t next_notify_id = 0;
  GE_CHK_STATUS_RET(NotifyIdResourceManager::GetInstance().GenerateNotifyId(first_notify_id),
                    "Failed to Generate notify id");
  notify_ids_.emplace_back(first_notify_id);
  GE_CHK_STATUS_RET(NotifyIdResourceManager::GetInstance().GenerateNotifyId(next_notify_id),
                    "Failed to Generate notify id");
  notify_ids_.emplace_back(next_notify_id);
  GELOGD("Success to Generate notify id, head_notify_id is [%d], next_notify_id is [%d]", first_notify_id, next_notify_id);
  GE_CHK_STATUS_RET(AddPrepareMem(head_stream_id), "Failed to add prepare memory task.");
  GE_CHK_STATUS_RET(AddMarkStepTask(head_stream_id, true), "Failed to add mark step task.");
  GE_CHK_STATUS_RET(AddGetRemoteReq(head_stream_id), "Failed to add get remote request task.");
  GE_CHK_STATUS_RET(AddNotifyRecord(first_notify_id, head_stream_id), "Failed to add notify record task.");
  GE_CHK_STATUS_RET(AddNotifyWait(next_notify_id, head_stream_id), "Failed to add notify wait task.");
  GE_CHK_STATUS_RET(AddStreamRepeat(head_stream_id), "Failed to add head stream repeat task.");

  model_.streams_.resize(2UL);
  auto &first_stream_info = model_.streams_.front();
  first_stream_info.streamId = head_stream_id;
  first_stream_info.streamFlag = RT_STREAM_AICPU | RT_STREAM_HEAD;
  first_stream_info.taskNum = model_.tasks_[head_stream_id].size();
  first_stream_info.tasks = model_.tasks_[head_stream_id].data();

  GE_CHK_STATUS_RET(AddNotifyWait(first_notify_id, next_stream_id), "Failed to add notify wait task.");
  GE_CHK_STATUS_RET(AddCpuZeroCpyForInput(next_stream_id), "Failed to add zero copy task for input.");
  GE_CHK_STATUS_RET(AddCpuZeroCpyForOutput(next_stream_id), "Failed to add zero copy task for output.");
  AddActivateTask(next_stream_id);
  GE_CHK_STATUS_RET(AddNotifyRecord(next_notify_id, next_stream_id), "Failed to add notify record task.");
  AddWaitEndGraph(next_stream_id);
  GE_CHK_STATUS_RET(AddSetRemoteResp(next_stream_id), "Failed to add set remote response task.");
  GE_CHK_STATUS_RET(AddStreamRepeat(next_stream_id), "Failed to add next stream repeat task.");

  auto &next_stream_info = model_.streams_.back();
  next_stream_info.streamId = next_stream_id;
  next_stream_info.streamFlag = RT_STREAM_AICPU;
  next_stream_info.taskNum = model_.tasks_[next_stream_id].size();
  next_stream_info.tasks = model_.tasks_[next_stream_id].data();

  model_info.aicpuStreamNum = model_.streams_.size();
  model_info.streams = model_.streams_.data();
  model_info.abnormalBreak = 1;
  model_info.abnormalEnqueue = 1;
  model_info.abnormalEnable = 1;
  return SUCCESS;
}

Status PsModelBuilder::BuildForSaveOrEvictGraph() {
  auto &model_info = model_.model_info_;
  model_info.cfgInfoPtr = reinterpret_cast<uint64_t>(&model_.model_cfg_);
  model_info.queueNum = 0U;
  model_info.queues = model_.queues_.data();

  uint32_t stream_id = 0;
  GE_CHK_STATUS_RET(CpuIdResourceManager::GetInstance().GenerateAicpuStreamId(stream_id),
                    "Failed to Generate stream id");
  stream_ids_.emplace_back(stream_id);
  uint32_t len = (embedding_graph_flag_ == EmbeddingGraphFlag::kEvictGraphFlag) ? 1 : 2;
  GE_CHK_STATUS_RET(AddCollRemoteCommTask(stream_id, 0, len), "Failed to add hcom broadcast task.");
  AddActivateTask(stream_id);
  AddWaitEndGraph(stream_id);
  GE_CHK_STATUS_RET(AddCollRemoteCommTask(stream_id, 1, len), "Failed to add hcom gather task.");
  GE_CHK_STATUS_RET(AddStreamRepeat(stream_id), "Failed to add stream repeat task.");

  model_.streams_.resize(1UL);
  auto &stream_info = model_.streams_.front();
  stream_info.streamId = stream_id;
  stream_info.streamFlag = RT_STREAM_AICPU | RT_STREAM_HEAD;
  stream_info.taskNum = model_.tasks_[stream_id].size();
  stream_info.tasks = model_.tasks_[stream_id].data();

  model_info.aicpuStreamNum = model_.streams_.size();
  model_info.streams = model_.streams_.data();
  model_info.abnormalBreak = 1;
  model_info.abnormalEnqueue = 1;
  model_info.abnormalEnable = 1;
  return SUCCESS;
}
}  // namespace ge

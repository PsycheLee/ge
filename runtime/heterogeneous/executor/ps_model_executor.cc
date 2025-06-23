/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "executor/ps_model_executor.h"
#include "aicpu/aicpu_schedule/aicpusd_interface.h"
#include "common/debug/ge_log.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "common/utils/rts_api_utils.h"
#include "common/profiling/profiling_manager.h"
#include "executor/cpu_sched_event_dispatcher.h"
#include "mmpa/mmpa_api.h"
#include "graph/utils/op_type_utils.h"
#include "common/compile_profiling/ge_call_wrapper.h"

#ifdef ONLY_COMPILE_OPEN_SRC
int32_t AicpuLoadModel(void *ptr) {
  (void) ptr;
  return 0;
}
#endif

namespace ge {
constexpr const char* kLoadFunc = "AicpuLoadModel";
PsModelExecutor::PsModelExecutor(int32_t ps_id) :
    DynamicModelExecutor(true),
    ps_id_(ps_id),
    ps_model_builder_(nullptr),
    embedding_graph_flag_(EmbeddingGraphFlag::kOtherFlag) {
}

Status PsModelExecutor::LoadModel(const GeRootModelPtr &root_model,
                                  const ModelQueueParam &model_queue_param) {
  GELOGD("Begin to load model.");
  GE_CHK_STATUS_RET(PrepareForLoadPsModel(root_model, model_queue_param), "Failed to prepare for loading ps model.");

  // get embedding graph flag
  auto root_graph = root_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  int32_t embedding_graph_flag = static_cast<int32_t>(EmbeddingGraphFlag::kOtherFlag);
  GE_CHK_BOOL_EXEC(AttrUtils::GetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, embedding_graph_flag), return FAILED,
                   "Get attr:%s failed, root graph name = %s.",
                   ATTR_NAME_EMBEDDING_GRAPH_FLAG.c_str(), root_graph->GetName().c_str());
  embedding_graph_flag_ = static_cast<EmbeddingGraphFlag>(embedding_graph_flag);
  GELOGI("Embedding_graph_flag_ is %d, root_model name is %s.", embedding_graph_flag, root_graph->GetName().c_str());

  if (embedding_graph_flag_ == EmbeddingGraphFlag::kOtherFlag) {
    GELOGD("Begin to execute model directly, root_model_name = %s.", root_graph->GetName().c_str());
    GE_CHK_STATUS_RET(ExecuteDirectly(root_model), "Failed to execute model directly, model_name is %s",
                      root_graph->GetName().c_str());
    return SUCCESS;
  }
  GE_CHK_STATUS_RET_NOLOG(GetGlobalStepAddr(model_id_));
  CpuSchedEventDispatcher::GetInstance().Register(aicpu_model_id_, this);
  GE_CHK_STATUS_RET(LoadWithAicpuSd(root_model, model_queue_param), "Failed to load with aicpusd.");
  run_thread_ = std::thread([this]() {
    const auto load_func = reinterpret_cast<int32_t (*)(void *)>(mmDlsym(aicpu_handle_, kLoadFunc));
    int32_t ret = load_func(&model_.model_info_);
    if (ret != 0) {
      GELOGE(FAILED, "Failed to invoke AicpuLoadModel, ret = %d", ret);
      PublishErrorOutput(ret);
    }
    GEEVENT("[LoadWithAicpuSd] success, model_id = %u, device_id = %d, aicpu model_id = %u", model_id_,
            device_id_, aicpu_model_id_);
    Run();
  });
  return SUCCESS;
}

Status PsModelExecutor::PrepareForLoadPsModel(const GeRootModelPtr &root_model,
                                              const ModelQueueParam &model_queue_param) {
  CANN_PROFILING_MODEL_API_START(PsModelLoad);
  is_need_alloc_output_mbuf_ = false;
  GE_CHK_RT_RET(rtGetDevice(&device_id_));
  GE_CHK_RT_RET(rtCtxGetCurrent(&rt_context_));
  GE_CHK_STATUS_RET_NOLOG(GetInputAndOutputNum(root_model, model_queue_param));
  input_queue_attrs_ = model_queue_param.input_queues_attrs;
  output_queue_attrs_ = model_queue_param.output_queues_attrs;
  input_fusion_offsets_ = model_queue_param.input_fusion_offsets;
  if (input_fusion_offsets_.empty()) {
    input_fusion_offsets_.resize(num_inputs_);
  }
  input_mbuf_addresses_.resize(num_inputs_);
  output_mbuf_addresses_.resize(num_outputs_);
  output_runtime_tensor_descs_.resize(num_outputs_);

  GE_CHK_STATUS_RET_NOLOG(ReplacePsIdConstValue(root_model));
  GE_CHK_STATUS_RET_NOLOG(ParseModelDesc(root_model));
  GE_CHK_STATUS_RET(CreateFakeAicpuModelAndStream(), "Failed to create aicpu model and stream");
  GE_CHK_STATUS_RET_NOLOG(DoLoadModel(root_model));
  const auto end_time = MsprofSysCycleTime();
  const uint32_t info_type = static_cast<uint32_t>(gert::GeProfInfoType::kModelLoad);
  CANN_PROFILING_MODEL_API_END(model_id_, info_type, end_time, PsModelLoad);

  auto root_graph = root_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  const std::string model_name = root_graph->GetName();
  const size_t model_name_hash = MsprofGetHashId(model_name.c_str(), model_name.length());
  CANN_PROFILING_GRAPH_ID(end_time, static_cast<uint32_t>(mmGetTid()),
                          root_graph->GetGraphID(), model_id_, false, model_name_hash);
  return SUCCESS;
}

Status PsModelExecutor::LoadWithAicpuSd(const GeRootModelPtr &root_model, const ModelQueueParam &model_queue_param) {
  (void)model_queue_param;
  ps_model_builder_ = MakeShared<PsModelBuilder>(model_, embedding_graph_flag_, ps_id_);
  GE_CHECK_NOTNULL(ps_model_builder_);
  ps_model_builder_->graph_input_nums_ = num_inputs_;
  ps_model_builder_->SetModelId(aicpu_model_id_);
  // prepare inputs
  prepare_input_mbufs_.resize(num_inputs_);
  for (size_t i = 0; i < num_inputs_; ++i) {
    auto mbuf_addr = reinterpret_cast<uintptr_t>(&input_mbuf_addresses_[i]);
    ps_model_builder_->AddInput(mbuf_addr);
    auto prepare_mbuf_addr = reinterpret_cast<uintptr_t>(&prepare_input_mbufs_[i]);
    ps_model_builder_->AddPrepareInput(prepare_mbuf_addr);
  }
  // prepare outputs
  prepare_output_mbufs_.resize(num_outputs_);
  for (size_t i = 0; i < num_outputs_; ++i) {
    auto mbuf_addr = reinterpret_cast<uintptr_t>(&output_mbuf_addresses_[i]);
    ps_model_builder_->AddOutput(mbuf_addr);
    auto prepare_mbuf_addr = reinterpret_cast<uintptr_t>(&prepare_output_mbufs_[i]);
    ps_model_builder_->AddPrepareOutput(prepare_mbuf_addr);
  }
  ps_model_builder_->SetGlobalStep(global_step_);

  // generate model config
  GE_CHK_STATUS_RET(ps_model_builder_->GenModelCfg(root_model), "Failed to generate model config info.");
  // build model
  GE_CHK_STATUS_RET(ps_model_builder_->Build(), "Failed to build ps CpuSchedModel");
  model_.LogModelDesc();
  return SUCCESS;
}

Status PsModelExecutor::PrepareOutputs(RunModelData &model_outputs) {
  int64_t max_out_size =
      static_cast<int64_t>(PtrToPtr<void, uint64_t>(ValueToPtr(model_.model_cfg_.outBuffSizeAddr))[0] -
          sizeof(RuntimeTensorDesc));
  for (size_t i = 0; i < num_outputs_; ++i) {
    auto tensor_size = output_tensor_sizes_[i];
    if (tensor_size < 0L) {      // no valid range
      GELOGD("Output[%zu] is dynamic and cannot get a valid size by range", i);
      tensor_size = max_out_size;
    } else if (tensor_size > max_out_size) {
      GELOGE(UNSUPPORTED, "tensor size out of range, tensor_size = %ld, max = %ld", tensor_size, max_out_size);
      return UNSUPPORTED;
    } else {
      // valid tensor size
    }

    DataBuffer data_buffer;
    data_buffer.length = tensor_size;
    uint64_t buffer_size = tensor_size +sizeof(RuntimeTensorDesc);

    GE_CHK_RT_RET(rtMbufSetDataLen(output_mbuf_addresses_[i], buffer_size));
    GE_CHK_RT_RET(CopyMbufHead(input_mbuf_addresses_[i], output_mbuf_addresses_[i]));
    GE_CHK_STATUS_RET(RtsApiUtils::MbufGetBufferAddr(output_mbuf_addresses_[i], &data_buffer.data));
    data_buffer.data = static_cast<uint8_t *>(data_buffer.data) + sizeof(RuntimeTensorDesc);
    GELOGD("Output[%zu] is dynamic = %d, data buffer size = %zu",
           i,
           static_cast<int32_t>(is_output_dynamic_[i]),
           data_buffer.length);
    model_outputs.blobs.emplace_back(data_buffer);
  }
  return SUCCESS;
}

Status PsModelExecutor::GetInputAndOutputNum(const GeRootModelPtr &root_model,
                                             const ModelQueueParam &model_queue_param) {
  (void)model_queue_param;
  GE_CHECK_NOTNULL(root_model);
  const auto &root_graph = root_model->GetRootGraph();
  for (const auto &node : root_graph->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      num_inputs_++;
    } else if (node->GetType() == NETOUTPUT) {
      for (const InDataAnchorPtr &in_data_anchor : node->GetAllInDataAnchors()) {
        OutDataAnchorPtr peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
        GE_IF_BOOL_EXEC(peer_out_anchor == nullptr, continue);
        num_outputs_++;
      }
    } else {
      // skip other nodes
    }
  }
  GELOGD("Embedding load model[%u], input num = [%zu], output num = [%zu].", model_id_, num_inputs_, num_outputs_);
  return SUCCESS;
}

NodePtr PsModelExecutor::SelectNodeWithPsId(const GeRootModelPtr &root_model) const {
  // no need to check root_graph not nullptr
  const auto &root_graph = root_model->GetRootGraph();
  static std::vector<std::string> nodes = {EMBEDDING_TABLE_IMPORT};
  for (const auto &node : root_graph->GetAllNodes()) {
    if (std::find(nodes.begin(), nodes.end(), node->GetType()) != nodes.end()) {
      GELOGD("Node:%s(%s) needs refresh ps_id, root_graph name = %s.",
             node->GetName().c_str(), node->GetType().c_str(), root_graph->GetName().c_str());
      return node;
    }
  }
  GELOGD("No node needs refresh ps_id, root_graph name = %s.", root_graph->GetName().c_str());
  return nullptr;
}

Status PsModelExecutor::ReplacePsIdConstValue(const GeRootModelPtr &root_model) {
  // replace constant value with psId
  NodePtr node = SelectNodeWithPsId(root_model);
  if (node == nullptr) {
    return SUCCESS;
  }
  const auto &root_graph = root_model->GetRootGraph();
  auto in_anchor = node->GetInDataAnchor(1);
  GE_CHECK_NOTNULL(in_anchor);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(peer_out_anchor);
  auto ps_id_node = peer_out_anchor->GetOwnerNode();
  GE_CHECK_NOTNULL(ps_id_node);
  if (ps_id_node->GetType() == DATA) {
    return SUCCESS;
  }
  auto ps_id_op_desc = ps_id_node->GetOpDesc();
  GE_CHECK_NOTNULL(ps_id_op_desc);
  GE_CHK_BOOL_RET_STATUS(NodeUtils::IsConst(*ps_id_node),
                         UNSUPPORTED,
                         "Op:%s is not constant op.", ps_id_op_desc->GetName().c_str());
  ConstGeTensorPtr const_tensor = nullptr;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetTensor(ps_id_op_desc, ATTR_NAME_WEIGHTS, const_tensor),
                         FAILED,
                         "Get attr %s from op:%s(%s) failed.", ATTR_NAME_WEIGHTS.c_str(),
                         ps_id_op_desc->GetName().c_str(), ps_id_op_desc->GetType().c_str());
  GeTensor tensor = const_tensor->Clone();
  GE_CHK_GRAPH_STATUS_RET(tensor.SetData(PtrToPtr<int32_t, const uint8_t>(&ps_id_), sizeof(int32_t)),
                          "Set ps_id:%d to op:%s failed.", ps_id_, ps_id_op_desc->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetTensor(ps_id_op_desc, ATTR_NAME_WEIGHTS, tensor),
                         FAILED,
                         "Set attr %s to op:%s(%s) failed.", ATTR_NAME_WEIGHTS.c_str(),
                         ps_id_op_desc->GetName().c_str(), ps_id_op_desc->GetName().c_str());
  if (ps_id_node->GetType() == CONSTANT) {
    int64_t data_offset = 0;
    const GeTensorDesc &tensor_desc = const_tensor->GetTensorDesc();
    GE_CHK_GRAPH_STATUS_RET(TensorUtils::GetDataOffset(tensor_desc, data_offset),
                            "[Invoke][GetDataOffset][%s(%s)] Failed to get data offset",
                            ps_id_node->GetName().c_str(), ps_id_node->GetType().c_str());
    GE_CHECK_GE(data_offset, 0);
    const auto &name_to_ge_model = root_model->GetSubgraphInstanceNameToModel();
    if (!name_to_ge_model.empty()) {
      const auto &subgraph_model = name_to_ge_model.begin()->second;
      GE_CHECK_NOTNULL(subgraph_model);
      const auto weight_data = subgraph_model->GetWeightData();
      GE_CHECK_NOTNULL(weight_data);
      const size_t weight_size = subgraph_model->GetWeightSize();
      GE_CHECK_LE(static_cast<size_t>(data_offset), weight_size - sizeof(int32_t));
      GE_CHK_BOOL_RET_STATUS(memcpy_s(ValueToPtr(PtrToValue(weight_data) + static_cast<size_t>(data_offset)),
          sizeof(int32_t), tensor.GetData().data(), sizeof(int32_t)) == EOK, FAILED, "Copy weight data failed.");
      GELOGD("Update constant value for ps_id[%d] success.", ps_id_);
    }
  }
  GELOGD("Replace ps_id for import/export subgraph, ps_id = %d, root_graph name = %s.",
         ps_id_, root_graph->GetName().c_str());
  return SUCCESS;
}

Status PsModelExecutor::ExecuteDirectly(const GeRootModelPtr &root_model) {
  (void) root_model;
  GE_CHK_BOOL_RET_STATUS(num_inputs_ == 0UL,
                         UNSUPPORTED,
                         "input num is invalid, num_inputs_ = %zu.", num_inputs_);

  RunModelData model_inputs;
  RunModelData model_outputs;
  GE_CHK_STATUS_RET(DoExecuteModel(model_inputs, model_outputs), "Failed to execute model");
  return SUCCESS;
}

void PsModelExecutor::ClearOutputs() {
  // ps no need clear outputs
}

void PsModelExecutor::UnloadModel() {
  Stop();
  if (embedding_graph_flag_ != EmbeddingGraphFlag::kOtherFlag) {
    GELOGD("Begin to unload embedding model:%u.", model_id_);
    const std::string kDestroyFunc = "AICPUModelDestroy";
    const auto destroy_func =
      reinterpret_cast<int32_t (*)(uint32_t)>(mmDlsym(aicpu_handle_, kDestroyFunc.c_str()));
    if (destroy_func != nullptr) {
      (void) destroy_func(aicpu_model_id_);
    }
    GELOGD("Success to unload model:%u.", model_id_);
  }
  (void) ge_executor_.UnloadModel(model_id_);
  (void) AicpuModelIdResourceManager::GetInstance().DeAllocate(aicpu_model_ids_);
}
}

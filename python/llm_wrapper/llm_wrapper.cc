/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "Python.h"
#ifdef ASCEND_CI_LIMITED_PY37
#undef PyCFunction_NewEx
#endif

#include <map>
#include <string>
#include <vector>
#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "runtime/rt_error_codes.h"
#include "runtime/rt.h"
#include "ge/ge_api.h"
#include "llm_datadist/llm_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "llm_engine_wrapper.h"
#include "llm_datadist_wrapper.h"
#include "llm_datadist_v2_wrapper.h"
#include "llm_tensor.h"
#include "common/plugin/ge_util.h"

#undef PYBIND11_CHECK_PYTHON_VERSION
#define PYBIND11_CHECK_PYTHON_VERSION

namespace llm {
namespace {
namespace py = pybind11;
std::unique_ptr<LLMEngineWrapper> llm_engine;
std::map<uint64_t, std::shared_ptr<LLMModelWrapper>> llm_models;
std::mutex llm_engine_mu;

LLMReqWrapper UnpackLLMReq(const LLMReqTuple &llm_req_tuple) {
  constexpr size_t kIndexReqId = 0;
  constexpr size_t kIndexPromptLength = 1;
  constexpr size_t kIndexClusterId = 2;
  constexpr size_t kIndexDecoderClusterId = 3;
  constexpr size_t kIndexPrefixId = 4;
  constexpr size_t kIndexSeqLen = 5;

  LLMReqWrapper llm_req;
  llm_req.req_id = std::get<kIndexReqId>(llm_req_tuple);
  llm_req.prompt_length = std::get<kIndexPromptLength>(llm_req_tuple);
  llm_req.prompt_cluster_id = std::get<kIndexClusterId>(llm_req_tuple);
  llm_req.decoder_cluster_id = std::get<kIndexDecoderClusterId>(llm_req_tuple);
  llm_req.prefix_id = std::get<kIndexPrefixId>(llm_req_tuple);
  llm_req.sequence_length = std::get<kIndexSeqLen>(llm_req_tuple);
  return llm_req;
}

ge::Status PyCreateLlmEngine(uint64_t cluster_id) {
  GE_CHK_BOOL_RET_STATUS(llm_engine == nullptr, ge::FAILED, "Repeat Init");
  llm_engine = ge::MakeUnique<LLMEngineWrapper>(cluster_id);
  GE_CHECK_NOTNULL(llm_engine);
  return ge::SUCCESS;
}

void PyDestroyLlmEngine() {
  llm_engine.reset();
}

ge::Status PyInitLlmEngine(const std::map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL(llm_engine);
  std::map<ge::AscendString, ge::AscendString> engine_options;
  for (const auto &option : options) {
    (void) engine_options.emplace(option.first.c_str(), option.second.c_str());
  }
  GE_CHK_STATUS_RET(llm_engine->Init(options));
  return ge::SUCCESS;
}

void PyFinalizeLlmEngine() {
  if (llm_engine != nullptr) {
    llm_engine->Finalize();
  }
}

std::tuple<uint64_t, int32_t> PyEngineFetchStatus() {
  std::tuple<uint64_t, int32_t> ret;
  if (llm_engine != nullptr) {
    const auto status = llm_engine->FetchStatus();
    ret = std::make_tuple(status.empty_max_prompt_kv, status.num_free_blocks);
  }
  return ret;
}

std::pair<ge::Status, std::vector<ge::Status>> PyLLMEngineLinkClusters(const std::vector<ClusterInfoTuple> &clusters,
                                                                       int32_t timeout) {
  GE_CHECK_NOTNULL_EXEC(llm_engine, return std::make_pair(ge::FAILED, std::vector<ge::Status>()));
  std::vector<ge::Status> rets;
  auto ret = llm_engine->LinkClusters(LLMDataDistWrapper::UnpackClusterInfos(clusters), rets, timeout);
  return {ret, rets};
}

std::pair<ge::Status, std::vector<ge::Status>> PyLLMEngineUnlinkClusters(const std::vector<ClusterInfoTuple> &clusters,
                                                                         int32_t timeout) {
  GE_CHECK_NOTNULL_EXEC(llm_engine, return std::make_pair(ge::FAILED, std::vector<ge::Status>()));
  std::vector<ge::Status> rets;
  auto ret = llm_engine->UnLinkClusters(LLMDataDistWrapper::UnpackClusterInfos(clusters), rets, timeout);
  return {ret, rets};
}

std::pair<ge::Status, uint64_t> PyLLMEngineAddModel(
    const std::map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL_EXEC(llm_engine, return std::make_pair(ge::FAILED, UINT64_MAX));
  uint64_t model_id = 0UL;
  auto status = llm_engine->AddModel(options, model_id);
  GE_CHK_BOOL_EXEC(status == ge::SUCCESS, return std::make_pair(ge::FAILED, UINT64_MAX), "Add model failed.");
  auto llm_model = std::make_shared<LLMModelWrapper>();
  GE_CHECK_NOTNULL_EXEC(llm_model, return std::make_pair(ge::FAILED, UINT64_MAX));
  llm_model->SetModelId(model_id);
  llm_model->SetLLMEngine(llm_engine->GetLLMEngine());
  std::lock_guard<std::mutex> lk(llm_engine_mu);
  llm_models[model_id] = llm_model;
  return {status, model_id};
}

ge::Status PyCompleteRequest(const LLMReqTuple &req) {
  GE_CHECK_NOTNULL(llm_engine);
  return llm_engine->CompleteRequest(UnpackLLMReq(req));
}

std::pair<ge::Status, std::vector<TensorIdAndDesc>> PyRunModel(
    uint64_t model_id,
    const std::vector<LLMReqTuple> &llm_req_tuples,
    const std::vector<uintptr_t> &inputs,
    const std::function<ge::Status(LLMModelWrapper *,
                                   const std::vector<LLMReqWrapper>,
                                   const std::vector<ge::Tensor>,
                                   std::vector<ge::Tensor> &)> &func) {
  std::shared_ptr<LLMModelWrapper> llm_model;
  {
    std::lock_guard<std::mutex> lk(llm_engine_mu);
    llm_model = llm_models[model_id];
  }
  std::pair<ge::Status, std::vector<TensorIdAndDesc>> ret{ge::FAILED, {}};
  GE_LOGE_IF(llm_model == nullptr, "Failed to get model by model_id = %lu", model_id);
  if (llm_model != nullptr) {
    std::vector<LLMReqWrapper> llm_reqs;
    llm_reqs.reserve(llm_req_tuples.size());
    for (const auto req_tuple : llm_req_tuples) {
      llm_reqs.emplace_back(UnpackLLMReq(req_tuple));
    }
    std::vector<ge::Tensor> input_tensors;
    if (LLMTensor::TensorIdsToTensors(inputs, input_tensors) == ge::SUCCESS) {
      std::vector<ge::Tensor> outputs_tensors;
      ret.first = func(llm_model.get(), llm_reqs, input_tensors, outputs_tensors);
      ret.second = LLMTensor::TensorsToTensorIdAndDescs(outputs_tensors);
    }
  }
  return ret;
}

ge::Status PyDoWitchModel(
    uint64_t model_id,
    const std::function<ge::Status(LLMModelWrapper *)> &func) {
  std::shared_ptr<LLMModelWrapper> llm_model;
  {
    std::lock_guard<std::mutex> lk(llm_engine_mu);
    llm_model = llm_models[model_id];
  }
  ge::Status ret = ge::FAILED;
  GE_LOGE_IF(llm_model == nullptr, "Failed to get model by model_id = %lu", model_id);
  if (llm_model != nullptr) {
    ret = func(llm_model.get());
  }
  return ret;
}

std::pair<ge::Status, std::vector<TensorIdAndDesc>> PyRunPrompt(uint64_t model_id,
                                                                const LLMReqTuple &llm_req_tuple,
                                                                const std::vector<uintptr_t> &inputs) {
  return PyRunModel(model_id, {llm_req_tuple}, inputs, [](LLMModelWrapper *llm_model,
                                                          const std::vector<LLMReqWrapper> &llm_reqs,
                                                          const std::vector<ge::Tensor> &inputs_tensor,
                                                          std::vector<ge::Tensor> &outputs) -> ge::Status {
    return llm_model->RunPrompt(llm_reqs.front(), inputs_tensor, outputs);
  });
}

std::pair<ge::Status, std::vector<TensorIdAndDesc>> PyRunPromptBatch(uint64_t model_id,
                                                                     const std::vector<LLMReqTuple> &reqs,
                                                                     const std::vector<uintptr_t> &inputs) {
  return PyRunModel(model_id, reqs, inputs, [](LLMModelWrapper *llm_model,
                                               const std::vector<LLMReqWrapper> &llm_reqs,
                                               const std::vector<ge::Tensor> &inputs_tensor,
                                               std::vector<ge::Tensor> &outputs) -> ge::Status {
    return llm_model->RunPromptBatch(llm_reqs, inputs_tensor, outputs);
  });
}

std::pair<ge::Status, std::vector<TensorIdAndDesc>> PyRunDecoderAutoBatch(uint64_t model_id,
                                                                          const LLMReqTuple &req,
                                                                          const std::vector<uintptr_t> &inputs) {
  return PyRunModel(model_id, {req}, inputs, [](LLMModelWrapper *llm_model,
                                                const std::vector<LLMReqWrapper> &llm_reqs,
                                                const std::vector<ge::Tensor> &inputs_tensor,
                                                std::vector<ge::Tensor> &outputs) -> ge::Status {
    return llm_model->RunDecoderAutoBatch(llm_reqs.front(), inputs_tensor, outputs);
  });
}

std::pair<ge::Status, std::vector<TensorIdAndDesc>> PyRunDecoderBatch(uint64_t model_id,
                                                                      const std::vector<LLMReqTuple> &reqs,
                                                                      const std::vector<uintptr_t> &inputs) {
  return PyRunModel(model_id, reqs, inputs, [](LLMModelWrapper *llm_model,
                                               const std::vector<LLMReqWrapper> &llm_reqs,
                                               const std::vector<ge::Tensor> &inputs_tensor,
                                               std::vector<ge::Tensor> &outputs) -> ge::Status {
    return llm_model->RunDecoderBatch(llm_reqs, inputs_tensor, outputs);
  });
}

ge::Status PyPreloadPromptPrefix(uint64_t model_id, const LLMReqTuple &req, const std::vector<uintptr_t> &inputs) {
  return PyDoWitchModel(model_id, [&req, &inputs](LLMModelWrapper *llm_model) -> ge::Status {
    std::vector<ge::Tensor> input_tensors;
    GE_CHK_STATUS_RET(LLMTensor::TensorIdsToTensors(inputs, input_tensors));
    return llm_model->PreloadPromptPrefix(UnpackLLMReq(req), input_tensors);
  });
}

ge::Status PyReleasePromptPrefix(uint64_t model_id, const LLMReqTuple &req) {
  return PyDoWitchModel(model_id, [&req](LLMModelWrapper *llm_model) -> ge::Status {
    return llm_model->ReleasePromptPrefix(UnpackLLMReq(req));
  });
}

ge::Status PyPullKv(uint64_t model_id, const LLMReqTuple &req) {
  return PyDoWitchModel(model_id, [&req](LLMModelWrapper *llm_model) -> ge::Status {
    return llm_model->PullKv(UnpackLLMReq(req));
  });
}

ge::Status PyMergeKv(uint64_t model_id, const LLMReqTuple &req, int32_t batch_index, int32_t batch_id) {
  return PyDoWitchModel(model_id, [&req, batch_index, batch_id](LLMModelWrapper *llm_model) -> ge::Status {
    return llm_model->MergeKv(UnpackLLMReq(req), batch_index, batch_id);
  });
}

int32_t PyModelFetchStatus(uint64_t model_id) {
  int32_t num_free_blocks = 0;
  if (llm_engine != nullptr) {
    num_free_blocks = llm_engine->FetchStatus(model_id).num_free_blocks;
  }
  return num_free_blocks;
}

std::vector<std::pair<int64_t, int64_t>> PyDictToVector(const py::dict &py_dict) {
  std::vector<std::pair<int64_t, int64_t>> result;

  for (const auto &item : py_dict) {
    int64_t key = item.first.cast<int64_t>();
    int64_t value = item.second.cast<int64_t>();
    result.emplace_back(key, value);
  }
  return result;
}

void BindLlmEngine(py::module &m) {
  (void) m.def("add_model_v1", &PyLLMEngineAddModel, py::call_guard<py::gil_scoped_release>());
  (void) m.def("create_llm_engine", &PyCreateLlmEngine, py::call_guard<py::gil_scoped_release>());
  (void) m.def("destroy_llm_engine", &PyDestroyLlmEngine, py::call_guard<py::gil_scoped_release>());
  (void) m.def("init_v1", &PyInitLlmEngine, py::call_guard<py::gil_scoped_release>());
  (void) m.def("finalize_v1", &PyFinalizeLlmEngine, py::call_guard<py::gil_scoped_release>());
  (void) m.def("engine_fetch_status", &PyEngineFetchStatus, py::call_guard<py::gil_scoped_release>());
  (void) m.def("link_clusters_v1", &PyLLMEngineLinkClusters, py::call_guard<py::gil_scoped_release>());
  (void) m.def("unlink_clusters_v1", &PyLLMEngineUnlinkClusters, py::call_guard<py::gil_scoped_release>());
  (void) m.def("complete_request_v1", &PyCompleteRequest, py::call_guard<py::gil_scoped_release>());

  (void) m.def("run_prompt", &PyRunPrompt, py::call_guard<py::gil_scoped_release>());
  (void) m.def("run_prompt_batch", &PyRunPromptBatch, py::call_guard<py::gil_scoped_release>());
  (void) m.def("run_decoder", &PyRunDecoderAutoBatch, py::call_guard<py::gil_scoped_release>());
  (void) m.def("run_decoder_batch", &PyRunDecoderBatch, py::call_guard<py::gil_scoped_release>());
  (void) m.def("preload_prompt_prefix", &PyPreloadPromptPrefix, py::call_guard<py::gil_scoped_release>());
  (void) m.def("release_prompt_prefix", &PyReleasePromptPrefix, py::call_guard<py::gil_scoped_release>());
  (void) m.def("pull_kv", &PyPullKv, py::call_guard<py::gil_scoped_release>());
  (void) m.def("merge_kv", &PyMergeKv, py::call_guard<py::gil_scoped_release>());
  (void) m.def("model_fetch_status", &PyModelFetchStatus, py::call_guard<py::gil_scoped_release>());
}

void BindStatusCodes(py::module &m) {
  m.attr("kSuccess") = py::int_(ge::SUCCESS);
  m.attr("kFailed") = py::int_(ge::FAILED);
  m.attr("kParamInvalid") = py::int_(ge::LLM_PARAM_INVALID);
  m.attr("kLLMWaitProcessTimeOut") = py::int_(ge::LLM_WAIT_PROC_TIMEOUT);
  m.attr("kLLMKVCacheNotExist") = py::int_(ge::LLM_KV_CACHE_NOT_EXIST);
  m.attr("kLLMRepeatRequest") = py::int_(ge::LLM_REPEAT_REQUEST);
  m.attr("kLLMRequestAlreadyCompleted") = py::int_(ge::LLM_REQUEST_ALREADY_COMPLETED);
  m.attr("kLLMEngineFinalized") = py::int_(ge::LLM_ENGINE_FINALIZED);
  m.attr("kLLMNotYetLink") = py::int_(ge::LLM_NOT_YET_LINK);
  m.attr("kAlreadyLink") = py::int_(ge::LLM_ALREADY_LINK);
  m.attr("kLinKFailed") = py::int_(ge::LLM_LINK_FAILED);
  m.attr("kUnlinkFailed") = py::int_(ge::LLM_UNLINK_FAILED);
  m.attr("kNotifyPromptUnlinkFailed") = py::int_(ge::LLM_NOTIFY_PROMPT_UNLINK_FAILED);
  m.attr("kLLMClusterNumExceedLimit") = py::int_(ge::LLM_CLUSTER_NUM_EXCEED_LIMIT);
  m.attr("kProcessingLink") = py::int_(ge::LLM_PROCESSING_LINK);
  m.attr("kDeviceOutOfMemory") = py::int_(ge::LLM_DEVICE_OUT_OF_MEMORY);
  m.attr("kPrefixAlreadyExist") = py::int_(ge::LLM_PREFIX_ALREADY_EXIST);
  m.attr("kPrefixNotExist") = py::int_(ge::LLM_PREFIX_NOT_EXIST);
  m.attr("kLLMSeqLenOverLimit") = py::int_(ge::LLM_SEQ_LEN_OVER_LIMIT);
  m.attr("kLLMNoFreeBlock") = py::int_(ge::LLM_NO_FREE_BLOCK);
  m.attr("kLLMBlocksOutOfMemory") = py::int_(ge::LLM_BLOCKS_OUT_OF_MEMORY);
  m.attr("kLLMExistLink") = py::int_(ge::LLM_EXIST_LINK);
  m.attr("kLLMFeatureNotEnabled") = py::int_(ge::LLM_FEATURE_NOT_ENABLED);
  m.attr("kLLMTimeout") = py::int_(ge::LLM_TIMEOUT);
  m.attr("kLLMLinkBusy") = py::int_(ge::LLM_LINK_BUSY);
  m.attr("kLLMOutOfMemory") = py::int_(ge::LLM_OUT_OF_MEMORY);
  m.attr("kLLMDeviceMemError") = py::int_(ACL_ERROR_RT_DEVICE_MEM_ERROR);
  m.attr("kLLMSuspectRemoteError") = py::int_(ACL_ERROR_RT_SUSPECT_REMOTE_ERROR);
}

void BindTensorFuncs(py::module &m) {
  (void)m.def("init_datatype_manager", [](const std::map<int32_t, py::array> &type_map) {
    DFlowDataTypeManager::GetInstance().Init(type_map);
  });
  (void)m.def("calc_tensor_size", &LLMTensor::CalcTensorSize);
  (void)m.def("build_npu_tensors", &LLMTensor::BuildNpuTensors);
  (void)m.def("build_tensor", &LLMTensor::BuildTensor);
  (void)m.def("clone_tensor", &LLMTensor::CloneTensor);
  (void)m.def("destroy_tensor", &LLMTensor::DestroyTensor);
  (void)m.def("tensor_get_buffer", &LLMTensor::GetBuffer);
  (void)m.def("get_string_tensor", &LLMTensor::GetStringTensor);
}

void BuildDataDistFuncs(py::module &m) {
  (void) m.def("initialize", &LLMDataDistWrapper::Init, py::call_guard<py::gil_scoped_release>());
  (void) m.def("finalize", &LLMDataDistWrapper::Finalize, py::call_guard<py::gil_scoped_release>());
  (void) m.def("check_link_status", &LLMDataDistWrapper::CheckLinkStatus, py::call_guard<py::gil_scoped_release>());
  (void) m.def("link_clusters", &LLMDataDistWrapper::LinkClusters, py::call_guard<py::gil_scoped_release>());
  (void) m.def("unlink_clusters", &LLMDataDistWrapper::UnlinkClusters, py::call_guard<py::gil_scoped_release>());
  (void) m.def("allocate_cache", &LLMDataDistWrapper::AllocateCache, py::call_guard<py::gil_scoped_release>());
  (void) m.def("deallocate_cache", &LLMDataDistWrapper::DeallocateCache, py::call_guard<py::gil_scoped_release>());
  (void) m.def("remove_cache_key", &LLMDataDistWrapper::RemoveCacheKey, py::call_guard<py::gil_scoped_release>());
  (void) m.def("pull_cache", &LLMDataDistWrapper::PullCache, py::call_guard<py::gil_scoped_release>());
  (void) m.def("copy_cache", &LLMDataDistWrapper::CopyCache, py::call_guard<py::gil_scoped_release>());
  (void) m.def("get_tensor", &LLMDataDistWrapper::GetCachedTensor, py::call_guard<py::gil_scoped_release>());
  (void) m.def("switch_role", &LLMDataDistWrapper::SwitchRole, py::call_guard<py::gil_scoped_release>());
  (void) m.def("add_model", &LLMDataDistWrapper::AddModel, py::call_guard<py::gil_scoped_release>());
  (void) m.def("run_model", &LLMDataDistWrapper::RunModel, py::call_guard<py::gil_scoped_release>());
  (void) m.def("swap_blocks", &LLMDataDistWrapper::SwapBlocks, py::call_guard<py::gil_scoped_release>());
  (void) m.def("dict_to_vector", &PyDictToVector, py::call_guard<py::gil_scoped_release>());
  (void) m.def("transfer_cache", &LLMDataDistWrapper::TransferCache, py::call_guard<py::gil_scoped_release>());
}
}  // namespace

void BuildDataDistV2Funcs(py::module &m) {
  (void)m.def("initialize_v2", &LLMDataDistV2Wrapper::Init, py::call_guard<py::gil_scoped_release>());
  (void)m.def("finalize_v2", &LLMDataDistV2Wrapper::Finalize, py::call_guard<py::gil_scoped_release>());
  (void)m.def("link", &LLMDataDistV2Wrapper::Link, py::call_guard<py::gil_scoped_release>());
  (void)m.def("unlink", &LLMDataDistV2Wrapper::Unlink, py::call_guard<py::gil_scoped_release>());
  (void)m.def("query_register_mem_status", &LLMDataDistV2Wrapper::QueryRegisterMemStatus,
              py::call_guard<py::gil_scoped_release>());
  (void)m.def("register_cache", &LLMDataDistV2Wrapper::RegisterCache, py::call_guard<py::gil_scoped_release>());
  (void)m.def("unregister_cache", &LLMDataDistV2Wrapper::UnregisterCache, py::call_guard<py::gil_scoped_release>());
  (void)m.def("allocate_cache_v2", &LLMDataDistV2Wrapper::AllocateCache, py::call_guard<py::gil_scoped_release>());
  (void)m.def("deallocate_cache_v2", &LLMDataDistV2Wrapper::DeallocateCache, py::call_guard<py::gil_scoped_release>());
  (void)m.def("remove_cache_key_v2", &LLMDataDistV2Wrapper::RemoveCacheKey, py::call_guard<py::gil_scoped_release>());
  (void)m.def("remap_registered_memory", &LLMDataDistV2Wrapper::RemapRegisteredMemory,
              py::call_guard<py::gil_scoped_release>());
  (void)m.def("pull_cache_v2", &LLMDataDistV2Wrapper::PullCache, py::call_guard<py::gil_scoped_release>());
  (void)m.def("copy_cache_v2", &LLMDataDistV2Wrapper::CopyCache, py::call_guard<py::gil_scoped_release>());
  (void)m.def("swap_blocks_v2", &LLMDataDistV2Wrapper::SwapBlocks, py::call_guard<py::gil_scoped_release>());
  (void)m.def("check_capacity_v2", &LLMDataDistV2Wrapper::CheckCapacity, py::call_guard<py::gil_scoped_release>());
  (void) m.def("transfer_cache_v2", &LLMDataDistV2Wrapper::TransferCache, py::call_guard<py::gil_scoped_release>());
  (void) m.def("link_clusters_v2", &LLMDataDistV2Wrapper::LinkClusters, py::call_guard<py::gil_scoped_release>());
  (void) m.def("unlink_clusters_v2", &LLMDataDistV2Wrapper::UnlinkClusters, py::call_guard<py::gil_scoped_release>());
  (void) m.def("switch_role_v2", &LLMDataDistV2Wrapper::SwitchRole, py::call_guard<py::gil_scoped_release>());
}

PYBIND11_MODULE(llm_wrapper, m) {
  BindLlmEngine(m);
  BindStatusCodes(m);
  BuildDataDistFuncs(m);
  BuildDataDistV2Funcs(m);
  BindTensorFuncs(m);
}
}  // namespace llm

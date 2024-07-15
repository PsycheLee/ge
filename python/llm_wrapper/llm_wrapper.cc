/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "map"
#include "string"
#include "vector"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "ge/ge_api.h"
#include "llm_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "llm_engine_wrapper.h"
#include "llm_datadist_wrapper.h"

namespace llm {
namespace {
namespace py = pybind11;
}  // namespace
enum class StatusCode : uint32_t {
  SUCCESS = ge::SUCCESS,
  FAILED = ge::FAILED,
  LLM_PARAM_INVALID = ge::LLM_PARAM_INVALID,
  LLM_WAIT_PROC_TIMEOUT = ge::LLM_WAIT_PROC_TIMEOUT,
  LLM_KV_CACHE_NOT_EXIST = ge::LLM_KV_CACHE_NOT_EXIST,
  LLM_REPEAT_REQUEST = ge::LLM_REPEAT_REQUEST,
  LLM_REQUEST_ALREADY_COMPLETED = ge::LLM_REQUEST_ALREADY_COMPLETED,
  LLM_ENGINE_FINALIZED = ge::LLM_ENGINE_FINALIZED,
  LLM_NOT_YET_LINK = ge::LLM_NOT_YET_LINK,
  LLM_ALREADY_LINK = ge::LLM_ALREADY_LINK,
  LLM_LINK_FAILED = ge::LLM_LINK_FAILED,
  LLM_UNLINK_FAILED = ge::LLM_UNLINK_FAILED,
  LLM_NOTIFY_PROMPT_UNLINK_FAILED = ge::LLM_NOTIFY_PROMPT_UNLINK_FAILED,
  LLM_CLUSTER_NUM_EXCEED_LIMIT = ge::LLM_CLUSTER_NUM_EXCEED_LIMIT,
  LLM_PROCESSING_LINK = ge::LLM_PROCESSING_LINK,
  LLM_DEVICE_OUT_OF_MEMORY = ge::LLM_DEVICE_OUT_OF_MEMORY,
  LLM_PREFIX_ALREADY_EXIST = ge::LLM_PREFIX_ALREADY_EXIST,
  LLM_PREFIX_NOT_EXIST = ge::LLM_PREFIX_NOT_EXIST,
  LLM_SEQ_LEN_OVER_LIMIT = ge::LLM_SEQ_LEN_OVER_LIMIT,
  LLM_NO_FREE_BLOCK = ge::LLM_NO_FREE_BLOCK,
  LLM_BLOCKS_OUT_OF_MEMORY = ge::LLM_BLOCKS_OUT_OF_MEMORY,
  LLM_EXIST_LINK = ge::LLM_EXIST_LINK,
  LLM_FEATURE_NOT_ENABLED = ge::LLM_FEATURE_NOT_ENABLED,
};

ge::Status PyLLMClusterAppendLocalIpInfo(llm::ClusterInfo *cluster_info, uint32_t ip, uint16_t port) {
  GE_CHECK_NOTNULL(cluster_info);
  llm::IpInfo ip_info;
  ip_info.ip = ip;
  ip_info.port = port;
  (void)cluster_info->local_ip_infos.emplace_back(ip_info);
  return ge::SUCCESS;
}

ge::Status PyLLMClusterAppendRemoteIpInfo(llm::ClusterInfo *cluster_info, uint32_t ip, uint16_t port) {
  GE_CHECK_NOTNULL(cluster_info);
  llm::IpInfo ip_info;
  ip_info.ip = ip;
  ip_info.port = port;
  (void)cluster_info->remote_ip_infos.emplace_back(ip_info);
  return ge::SUCCESS;
}

std::pair<ge::Status, std::vector<ge::Status>> PyLLMEngineLinkClusters(LLMEngineWrapper *llm_engine,
                                                                       const std::vector<llm::ClusterInfo> &clusters,
                                                                       int32_t timeout) {
  GE_CHECK_NOTNULL_EXEC(llm_engine, return std::make_pair(ge::FAILED, std::vector<ge::Status>()));
  std::vector<ge::Status> rets;
  auto ret = llm_engine->LinkClusters(clusters, rets, timeout);
  return {ret, rets};
}

std::pair<ge::Status, std::vector<ge::Status>> PyLLMEngineUnlinkClusters(LLMEngineWrapper *llm_engine,
                                                                         const std::vector<llm::ClusterInfo> &clusters,
                                                                         int32_t timeout) {
  GE_CHECK_NOTNULL_EXEC(llm_engine, return std::make_pair(ge::FAILED, std::vector<ge::Status>()));
  std::vector<ge::Status> rets;
  auto ret = llm_engine->UnLinkClusters(clusters, rets, timeout);
  return {ret, rets};
}

std::pair<ge::Status, std::shared_ptr<LLMModelWrapper>> PyLLMEngineAddModel(
    LLMEngineWrapper *llm_engine, const std::map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL_EXEC(llm_engine, return std::make_pair(ge::FAILED, nullptr));
  uint64_t model_id = 0UL;
  auto status = llm_engine->AddModel(options, model_id);
  GE_CHK_BOOL_EXEC(status == ge::SUCCESS, return std::make_pair(ge::FAILED, nullptr), "Add model failed.");
  auto llm_model = std::make_shared<LLMModelWrapper>();
  GE_CHECK_NOTNULL_EXEC(llm_model, return std::make_pair(ge::FAILED, nullptr));
  llm_model->SetModelId(model_id);
  llm_model->SetLLMEngine(llm_engine->GetLLMEngine());
  return {status, llm_model};
}

std::pair<ge::Status, std::vector<ge::Tensor>> PyRunPrompt(LLMModelWrapper *llm_model,
                                                           const LLMReqWrapper &req,
                                                           const std::vector<ge::Tensor> &inputs) {
  GE_CHECK_NOTNULL_EXEC(llm_model, return std::make_pair(ge::FAILED, std::vector<ge::Tensor>()));
  std::vector<ge::Tensor> outputs;
  auto status = llm_model->RunPrompt(req, inputs, outputs);
  return {status, outputs};
}

std::pair<ge::Status, std::vector<ge::Tensor>> PyRunPromptBatch(LLMModelWrapper *llm_model,
                                                                const std::vector<LLMReqWrapper> &reqs,
                                                                const std::vector<ge::Tensor> &inputs) {
  GE_CHECK_NOTNULL_EXEC(llm_model, return std::make_pair(ge::FAILED, std::vector<ge::Tensor>()));
  std::vector<ge::Tensor> outputs;
  auto status = llm_model->RunPromptBatch(reqs, inputs, outputs);
  return {status, outputs};
}

std::pair<ge::Status, std::vector<ge::Tensor>> PyRunDecoderAutoBatch(LLMModelWrapper *llm_model,
                                                                     const LLMReqWrapper &req,
                                                                     const std::vector<ge::Tensor> &inputs) {
  GE_CHECK_NOTNULL_EXEC(llm_model, return std::make_pair(ge::FAILED, std::vector<ge::Tensor>()));
  std::vector<ge::Tensor> outputs;
  auto status = llm_model->RunDecoderAutoBatch(req, inputs, outputs);
  return {status, outputs};
}

std::pair<ge::Status, std::vector<ge::Tensor>> PyRunDecoderBatch(LLMModelWrapper *llm_model,
                                                                 const std::vector<LLMReqWrapper> &reqs,
                                                                 const std::vector<ge::Tensor> &inputs) {
  GE_CHECK_NOTNULL_EXEC(llm_model, return std::make_pair(ge::FAILED, std::vector<ge::Tensor>()));
  std::vector<ge::Tensor> outputs;
  auto status = llm_model->RunDecoderBatch(reqs, inputs, outputs);
  return {status, outputs};
}

void BindStatusCode(py::module &m) {
  (void)py::enum_<StatusCode>(m, "StatusCode")
      .value("kSuccess", StatusCode::SUCCESS)
      .value("kFailed", StatusCode::FAILED)
      .value("kParamInvalid", StatusCode::LLM_PARAM_INVALID)
      .value("kLLMWaitProcessTimeOut", StatusCode::LLM_WAIT_PROC_TIMEOUT)
      .value("kLLMKVCacheNotExist", StatusCode::LLM_KV_CACHE_NOT_EXIST)
      .value("kLLMRepeatRequest", StatusCode::LLM_REPEAT_REQUEST)
      .value("kLLMRequestAlreadyCompleted", StatusCode::LLM_REQUEST_ALREADY_COMPLETED)
      .value("kLLMEngineFinalized", StatusCode::LLM_ENGINE_FINALIZED)
      .value("kLLMNotYetLink", StatusCode::LLM_NOT_YET_LINK)
      .value("kAlreadyLink", StatusCode::LLM_ALREADY_LINK)
      .value("kLinKFailed", StatusCode::LLM_LINK_FAILED)
      .value("kUnlinkFailed", StatusCode::LLM_UNLINK_FAILED)
      .value("kNotifyPromptUnlinkFailed", StatusCode::LLM_NOTIFY_PROMPT_UNLINK_FAILED)
      .value("kLLMClusterNumExceedLimit", StatusCode::LLM_CLUSTER_NUM_EXCEED_LIMIT)
      .value("kProcessingLink", StatusCode::LLM_PROCESSING_LINK)
      .value("kDeviceOutOfMemory", StatusCode::LLM_DEVICE_OUT_OF_MEMORY)
      .value("kPrefixAlreadyExist", StatusCode::LLM_PREFIX_ALREADY_EXIST)
      .value("kPrefixNotExist", StatusCode::LLM_PREFIX_NOT_EXIST)
      .value("kLLMSeqLenOverLimit", StatusCode::LLM_SEQ_LEN_OVER_LIMIT)
      .value("kLLMNoFreeBlock", StatusCode::LLM_NO_FREE_BLOCK)
      .value("kLLMBlocksOutOfMemory", StatusCode::LLM_BLOCKS_OUT_OF_MEMORY)
      .value("kLLMExistLink", StatusCode::LLM_EXIST_LINK)
      .value("kLLMFeatureNotEnabled", StatusCode::LLM_FEATURE_NOT_ENABLED);
}

void BindLLM(py::module &m) {
  (void)py::class_<LLMEngineStatus>(m, "LLMEngineStatus")
      .def(py::init<>())
      .def_readwrite("empty_max_prompt_kv", &LLMEngineStatus::empty_max_prompt_kv)
      .def_readwrite("num_free_blocks", &LLMEngineStatus::num_free_blocks);
  (void)py::class_<LLMModelStatus>(m, "LLMModelStatus")
      .def(py::init<>())
      .def_readwrite("num_free_blocks", &LLMModelStatus::num_free_blocks);
  (void)py::class_<LLMReqWrapper>(m, "LLMReqWrapper")
      .def(py::init<>())
      .def_readwrite("req_id", &LLMReqWrapper::req_id)
      .def_readwrite("prompt_length", &LLMReqWrapper::prompt_length)
      .def_readwrite("prompt_cluster_id", &LLMReqWrapper::prompt_cluster_id)
      .def_readwrite("decoder_cluster_id", &LLMReqWrapper::decoder_cluster_id)
      .def_readwrite("prefix_id", &LLMReqWrapper::prefix_id)
      .def_readwrite("sequence_length", &LLMReqWrapper::sequence_length);
  (void)py::class_<llm::ClusterInfo>(m, "LLMClusterInfoWrapper")
      .def(py::init<>())
      .def_readwrite("remote_cluster_id", &llm::ClusterInfo::remote_cluster_id)
      .def_readwrite("remote_role_type", &llm::ClusterInfo::remote_role_type)
      .def("append_local_ip_info", &PyLLMClusterAppendLocalIpInfo)
      .def("append_remote_ip_info", &PyLLMClusterAppendRemoteIpInfo);
  (void)py::class_<LLMModelWrapper, std::shared_ptr<LLMModelWrapper>>(m, "LLMModelWrapper")
      .def(py::init<>())
      .def("run_prompt", &PyRunPrompt, py::call_guard<py::gil_scoped_release>())
      .def("run_prompt_batch", &PyRunPromptBatch, py::call_guard<py::gil_scoped_release>())
      .def("run_decoder", &PyRunDecoderAutoBatch, py::call_guard<py::gil_scoped_release>())
      .def("run_decoder_batch", &PyRunDecoderBatch, py::call_guard<py::gil_scoped_release>())
      .def("preload_prompt_prefix", &LLMModelWrapper::PreloadPromptPrefix,
           py::call_guard<py::gil_scoped_release>())
      .def("release_prompt_prefix", &LLMModelWrapper::ReleasePromptPrefix,
           py::call_guard<py::gil_scoped_release>())
      .def("pull_kv", &LLMModelWrapper::PullKv, py::call_guard<py::gil_scoped_release>())
      .def("merge_kv", &LLMModelWrapper::MergeKv, py::call_guard<py::gil_scoped_release>())
      .def("fetch_status", &LLMModelWrapper::FetchStatus, py::call_guard<py::gil_scoped_release>())
      .def("model_id", &LLMModelWrapper::GetModelId, py::call_guard<py::gil_scoped_release>());
  (void)py::class_<LLMEngineWrapper, std::shared_ptr<LLMEngineWrapper>>(m, "LLMEngineWrapper")
      .def(py::init<uint64_t>())
      .def("add_model", &PyLLMEngineAddModel, py::call_guard<py::gil_scoped_release>())
      .def("init", &LLMEngineWrapper::Init, py::call_guard<py::gil_scoped_release>())
      .def("finalize", &LLMEngineWrapper::Finalize, py::call_guard<py::gil_scoped_release>())
      .def("fetch_status", &LLMEngineWrapper::FetchStatus, py::call_guard<py::gil_scoped_release>())
      .def("link_clusters", &PyLLMEngineLinkClusters, py::call_guard<py::gil_scoped_release>())
      .def("unlink_clusters", &PyLLMEngineUnlinkClusters, py::call_guard<py::gil_scoped_release>())
      .def("complete_request", &LLMEngineWrapper::CompleteRequest, py::call_guard<py::gil_scoped_release>());
}

void BindDataDistStructs(py::module &m) {
  (void) py::class_<CacheDesc>(m, "CacheDesc")
      .def(py::init<>())
      .def_readwrite("num_tensors", &CacheDesc::num_tensors)
      .def_readwrite("seq_len_dim_index", &CacheDesc::seq_len_dim_index)
      .def_readwrite("data_type", &CacheDesc::data_type)
      .def_readwrite("shape", &CacheDesc::shape);
  (void) py::class_<CacheKey>(m, "CacheKey")
      .def(py::init<>())
      .def_readwrite("prompt_cluster_id", &CacheKey::prompt_cluster_id)
      .def_readwrite("prompt_cache_id", &CacheKey::prompt_cache_id)
      .def_readwrite("prompt_batch_index", &CacheKey::prompt_batch_index)
      .def_readwrite("req_id", &CacheKey::req_id)
      .def_readwrite("prefix_id", &CacheKey::prefix_id)
      .def_readwrite("model_id", &CacheKey::model_id)
      .def_readwrite("is_allocate_blocks", &CacheKey::is_allocate_blocks);
  (void) py::class_<Cache>(m, "Cache")
      .def(py::init<>())
      .def_readwrite("cache_id", &Cache::cache_id)
      .def_readwrite("per_device_tensor_addrs", &Cache::per_device_tensor_addrs);
  (void) py::class_<CopyCacheParam>(m, "CopyCacheParam")
      .def(py::init<>())
      .def_readwrite("src_cache_id", &CopyCacheParam::src_cache_id)
      .def_readwrite("dst_cache_id", &CopyCacheParam::dst_cache_id)
      .def_readwrite("src_batch_index", &CopyCacheParam::src_batch_index)
      .def_readwrite("dst_batch_index", &CopyCacheParam::dst_batch_index)
      .def_readwrite("offset", &CopyCacheParam::offset)
      .def_readwrite("size", &CopyCacheParam::size)
      .def_readwrite("req_id", &CopyCacheParam::req_id)
      .def_readwrite("copy_block_infos", &CopyCacheParam::copy_block_infos);
  (void) py::class_<PullCacheParam>(m, "PullCacheParam")
      .def(py::init<>())
      .def_readwrite("batch_index", &PullCacheParam::batch_index)
      .def_readwrite("size", &PullCacheParam::size)
      .def_readwrite("prompt_blocks", &PullCacheParam::prompt_blocks)
      .def_readwrite("decoder_blocks", &PullCacheParam::decoder_blocks);
}

void BindDataDist(py::module &m) {
  BindDataDistStructs(m);
  // how to define list block index.
  (void) py::class_<LLMDataDistWrapper, std::shared_ptr<LLMDataDistWrapper>>(m, "LLMDataDistWrapper")
      .def(py::init<uint64_t>())
      .def("init", &LLMDataDistWrapper::Init, py::call_guard<py::gil_scoped_release>())
      .def("finalize", &LLMDataDistWrapper::Finalize, py::call_guard<py::gil_scoped_release>())
      .def("link_clusters", &LLMDataDistWrapper::LinkClusters, py::call_guard<py::gil_scoped_release>())
      .def("unlink_clusters", &LLMDataDistWrapper::UnLinkClusters, py::call_guard<py::gil_scoped_release>())
      .def("add_model", &LLMDataDistWrapper::AddModel, py::call_guard<py::gil_scoped_release>())
      .def("run_model", &LLMDataDistWrapper::RunModel, py::call_guard<py::gil_scoped_release>())
      .def("allocate_cache", &LLMDataDistWrapper::AllocateCache, py::call_guard<py::gil_scoped_release>())
      .def("deallocate_cache", &LLMDataDistWrapper::DeallocateCache, py::call_guard<py::gil_scoped_release>())
      .def("remove_cache_key", &LLMDataDistWrapper::RemoveCacheKey, py::call_guard<py::gil_scoped_release>())
      .def("pull_cache", &LLMDataDistWrapper::PullCache, py::call_guard<py::gil_scoped_release>())
      .def("copy_cache", &LLMDataDistWrapper::CopyCache, py::call_guard<py::gil_scoped_release>())
      .def("switch_role", &LLMDataDistWrapper::SwitchRole, py::call_guard<py::gil_scoped_release>())
      .def("get_cache_tensors", &LLMDataDistWrapper::GetCacheTensors, py::call_guard<py::gil_scoped_release>());
}

PYBIND11_MODULE(llm_wrapper, m) {
  BindLLM(m);
  BindDataDist(m);
  BindStatusCode(m);
}
}  // namespace llm

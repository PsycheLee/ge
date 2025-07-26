/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist_v3.h"
#include "common/llm_utils.h"
#include "llm_datadist_timer.h"
#include "statistic_manager.h"
#include "common/plugin/ge_util.h"

namespace llm {
ge::Status LLMDataDistV3::DoInitialize(const std::map<ge::AscendString, ge::AscendString> &options) {
  auto iter = options.find(LLM_OPTION_ROLE);
  GE_ASSERT_TRUE(iter != options.end(), "[LLMDataDist] option:%s not found.", LLM_OPTION_ROLE);
  role_ = iter->second.GetString();
  GELOGI("LLMDataDist role:%s.", role_.c_str());
  GE_CHK_STATUS_RET(HcclAdapter::GetInstance().Initialize(), "HcclSoManager initialize failed.");
  int32_t device_id = 0;
  GE_CHK_STATUS_RET(LLMUtils::ParserDeviceId(options, device_id), "Failed to get device id");
  cache_manager_ = ge::MakeUnique<CacheManager>();
  GE_CHECK_NOTNULL(cache_manager_);
  reg_mem_manager_ = ge::MakeUnique<RegMemManager>();
  GE_CHECK_NOTNULL(reg_mem_manager_);
  link_entity_manager_ = ge::MakeUnique<LinkEntityManager>();
  GE_CHECK_NOTNULL(link_entity_manager_);
  llm_link_mgr_ = ge::MakeUnique<LLMLinkManager>(cluster_id_, device_id, link_entity_manager_.get(),
                                                 reg_mem_manager_.get(), cache_manager_.get());
  GE_CHECK_NOTNULL(llm_link_mgr_);
  data_cache_engine_ = ge::MakeUnique<DataCacheEngine>();
  GE_CHECK_NOTNULL(data_cache_engine_);
  data_cache_engine_->SetCommEntityManager(link_entity_manager_.get());
  data_cache_engine_->SetCommMemManager(reg_mem_manager_.get());
  data_cache_engine_->SetCacheManager(cache_manager_.get());

  GE_DISMISSABLE_GUARD(fail_guard, ([this]() {
    llm_link_mgr_->Finalize();
    link_entity_manager_->Finalize();
    reg_mem_manager_->Finalize();
    data_cache_engine_->Finalize();
  }));
  GE_CHK_STATUS_RET(link_entity_manager_->Initialize(),
                    "CommEntityManager initialize failed.");
  GE_CHK_STATUS_RET(data_cache_engine_->Initialize(options), "DataCacheEngine initialize failed.");
  GE_CHK_STATUS_RET(llm_link_mgr_->Initialize(options), "CommLinkManager initialize failed.");

  LlmDatadistTimer::Instance().Init();
  statistic_timer_handle_ = LlmDatadistTimer::Instance().CreateTimer([this]() {
    StatisticManager::GetInstance().Dump();
    link_entity_manager_->Dump();
  });
  constexpr uint32_t kStatisticTimerPeriod = 80U * 1000U;
  (void)LlmDatadistTimer::Instance().StartTimer(statistic_timer_handle_, kStatisticTimerPeriod, false);

  GELOGI("[LLMDataDist] cluster:[%lu] init success", cluster_id_);
  inner_initialized_ = true;
  GE_DISMISS_GUARD(fail_guard);
  return ge::SUCCESS;
}

void LLMDataDistV3::DoInnerFinalize() {
  llm_link_mgr_->Finalize();
  link_entity_manager_->Dump();
  link_entity_manager_->Finalize();
  reg_mem_manager_->Finalize();
  data_cache_engine_->Finalize();
  StatisticManager::GetInstance().Dump();
  StatisticManager::GetInstance().Reset();
  if (statistic_timer_handle_ != nullptr) {
    (void)LlmDatadistTimer::Instance().StopTimer(statistic_timer_handle_);
    (void)LlmDatadistTimer::Instance().DeleteTimer(statistic_timer_handle_);
    statistic_timer_handle_ = nullptr;
  }
  LlmDatadistTimer::Instance().Finalize();
  inner_initialized_.store(false);
}

void LLMDataDistV3::DoFinalize() {
  DoInnerFinalize();
}

LLMDataDistV3::~LLMDataDistV3() {
  if (inner_initialized_.load()) {
    DoInnerFinalize();
  }
}

ge::Status LLMDataDistV3::UnregisterCache(int64_t cache_id) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(std::memory_order::memory_order_relaxed), ge::FAILED,
                         "Llm datadist of cluster:%lu is not initialized.", cluster_id_);
  auto &func_statistic_info = StatisticManager::GetInstance().GetFuncStatisticInfo();
  func_statistic_info.deregister_func_times++;
  return data_cache_engine_->Unregister(cache_id);
}

ge::Status LLMDataDistV3::RemapRegisteredMemory(const std::vector<LLMMemInfo> &mem_infos) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(std::memory_order::memory_order_relaxed), ge::FAILED,
                         "Llm datadist of cluster:%lu is not initialized.", cluster_id_);
  GE_CHK_STATUS_RET(link_entity_manager_->RemapRegisteredMemory(mem_infos), "RemapRegisteredMemory failed.");
  return ge::SUCCESS;
}

ge::Status LLMDataDistV3::LinkClusters(const std::vector<ClusterInfo> &clusters,
                                       std::vector<ge::Status> &rets,
                                       const int32_t timeout) {
  const auto start = std::chrono::steady_clock::now();
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm datadist of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_STATUS_RET(llm_link_mgr_->LinkClusters(clusters, rets, timeout), "Failed to link clusters.");
  const auto end = std::chrono::steady_clock::now();
  auto &func_statistic_info = StatisticManager::GetInstance().GetFuncStatisticInfo();
  const uint64_t cost = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  StatisticManager::UpdateCost(cost, func_statistic_info.link_func_times, func_statistic_info.link_func_min_cost,
                               func_statistic_info.link_func_max_cost, func_statistic_info.link_func_total_cost);
  return ge::SUCCESS;
}

ge::Status LLMDataDistV3::UnlinkClusters(const std::vector<ClusterInfo> &clusters,
                                         std::vector<ge::Status> &rets,
                                         const int32_t timeout,
                                         bool force_flag) {
  const auto start = std::chrono::steady_clock::now();
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(std::memory_order::memory_order_relaxed), ge::FAILED,
                         "Llm datadist of cluster:%lu is not initialized.", cluster_id_);
  GE_CHK_STATUS_RET(llm_link_mgr_->UnlinkClusters(clusters, rets, timeout, force_flag), "Failed to unlink clusters.");
  const auto end = std::chrono::steady_clock::now();
  auto &func_statistic_info = StatisticManager::GetInstance().GetFuncStatisticInfo();
  const uint64_t cost = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  StatisticManager::UpdateCost(cost, func_statistic_info.unlink_func_times, func_statistic_info.unlink_func_min_cost,
                               func_statistic_info.unlink_func_max_cost, func_statistic_info.unlink_func_total_cost);
  return ge::SUCCESS;
}

ge::Status LLMDataDistV3::SwitchRole(const string &role, const std::map<std::string, std::string> &options) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(std::memory_order::memory_order_relaxed), ge::FAILED,
                         "Llm datadist of cluster:%lu is not initialized.", cluster_id_);
  GE_CHK_STATUS_RET(llm_link_mgr_->SwitchRole(role, options), "Failed to switch role.");
  return ge::SUCCESS;
}
}  // namespace llm

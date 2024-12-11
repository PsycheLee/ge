/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "v2/comm_link_manager.h"
#include "v2/comm_entity_manager.h"
#include "common/llm_ge_api.h"
#include "graph/def_types.h"
#include "common/checker.h"
#include "common/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr int32_t kWaitNewRequestTimeoutInMs = 5000;
constexpr uint64_t kDefaultMetaMemSize = 2U * 1024U * 1024U;
constexpr uint64_t kSendBufferSize = 2U * 1024U * 1024U;
constexpr uint32_t kMaxExchangeDescSize = 16U;
constexpr int32_t kLinkTimeout = 3000;
constexpr size_t kMinRemoteMemSize = 2U;
constexpr int64_t kDefaultSleepTime = 1;
constexpr uint32_t kMaxLinkNum = 256;
}  // namespace

ge::Status CommLinkManager::ExchangeMem(const EntityPtr &entity, PrepareMemArg &req, uint32_t remote_rank,
                                        uint64_t total_mem_num) {
  auto &mem_desc_vec = entity->GetMemDescs();
  uint32_t suc_exchange_num = 0U;
  auto &remote_mems = entity->GetRemoteMems();
  auto &enabled_access_mem_descs = entity->GetEnabledAccessMemDescs();
  uint32_t remote_mem_num = 0U;
  std::vector<HcclMemDesc> tmp_remote_descs(kMaxExchangeDescSize);
  bool send_complete = false;
  while (!send_complete || (remote_mem_num > 0U)) {
    HcclMemDescs local_descs{nullptr, 0U};
    uint32_t exchange_num = 0U;
    if (suc_exchange_num < total_mem_num) {
      local_descs.array = (mem_desc_vec.data() + suc_exchange_num);
      auto un_exchange_num = static_cast<uint32_t>(total_mem_num - suc_exchange_num);
      exchange_num = (un_exchange_num > kMaxExchangeDescSize) ? kMaxExchangeDescSize : un_exchange_num;
      local_descs.arrayLength = static_cast<uint32_t>(exchange_num);
    } else {
      send_complete = true;
    }
    HcclMemDescs remote_descs{tmp_remote_descs.data(), 0U};
    GELOGI("start call HcclExchangeMemDesc, remote_rank:%u", remote_rank);
    HcclResult ret = HcclAdapter::GetInstance().HcclExchangeMemDesc(req.comm, remote_rank, &local_descs,
                                                                    kLinkTimeout, &remote_descs, &remote_mem_num);
    GE_CHK_BOOL_RET_STATUS(ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED,
                           "Call HcclExchangeMemDesc failed, ret:%d", ret);
    GELOGI("HcclExchangeMemDesc suc, local num:%u, remote num:%u", exchange_num, remote_mem_num);
    // enable access
    for (uint32_t i = 0U; i < remote_mem_num; ++i) {
      HcclMemDesc *remote_desc = remote_descs.array + i;
      HcclMem remote_mem{};
      ret = HcclAdapter::GetInstance().HcclEnableMemAccess(req.comm, remote_desc, &remote_mem);
      GE_CHK_BOOL_RET_STATUS(ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED,
                             "Call HcclEnableMemAccess failed, ret:%d", ret);
      (void)remote_mems.emplace_back(remote_mem);
      (void)enabled_access_mem_descs.emplace_back(*remote_desc);
      GELOGI("HcclEnableMemAccess suc, index:%u", i);
    }
    suc_exchange_num += exchange_num;
  }
  GE_CHK_BOOL_RET_STATUS(remote_mems.size() >= kMinRemoteMemSize, ge::LLM_LINK_FAILED,
                         "remote mem num:%zu, expected min:%zu.", remote_mems.size(), kMinRemoteMemSize);
  GE_CHK_BOOL_RET_STATUS(
      (remote_mems[0U].type == HcclMemType::HCCL_MEM_TYPE_HOST) && (remote_mems[0U].size == kDefaultMetaMemSize),
      ge::LLM_LINK_FAILED, "Remote mem type:%d, size:%llu is not valid.", remote_mems[0U].type, remote_mems[0U].size);
  GE_CHK_BOOL_RET_STATUS(
      (remote_mems[1U].type == HcclMemType::HCCL_MEM_TYPE_HOST) && (remote_mems[1U].size == kDefaultMetaMemSize),
      ge::LLM_LINK_FAILED, "Remote mem type:%d, size:%llu is not valid.", remote_mems[0U].type, remote_mems[0U].size);
  return ge::SUCCESS;
}

bool CommLinkManager::CheckUnlink(PrepareMemArg &req) {
  if (comm_to_status_[req.comm_id].unlink_flag.load()) {
    comm_to_status_[req.comm_id].prepare_mem_flag.store(false);
    return true;
  }
  return false;
}

ge::Status CommLinkManager::PrepareMemForRank(const EntityPtr &entity, PrepareMemArg &req, uint32_t remote_rank) {
  // register mem for all addrs
  auto mem_addrs = comm_entity_manager_->GetCommMemAddrs();
  // register mem for sending req/resp
  mem_addrs.emplace_back(CommAddr{entity->GetTransferBuffer(), kSendBufferSize, HcclMemType::HCCL_MEM_TYPE_DEVICE});
  // register mem for receiving req/resp
  (void)mem_addrs.insert(mem_addrs.begin(),
                         CommAddr{entity->GetResp(), kDefaultMetaMemSize, HcclMemType::HCCL_MEM_TYPE_HOST});
  (void)mem_addrs.insert(mem_addrs.begin(),
                         CommAddr{entity->GetReq(), kDefaultMetaMemSize, HcclMemType::HCCL_MEM_TYPE_HOST});
  auto &mem_desc_vec = entity->GetMemDescs();
  uint64_t total_mem_num = mem_addrs.size();
  GELOGI("PrepareMemForRank remote_rank:%u, total mem size:%zu", remote_rank, total_mem_num);
  for (const auto &addr : mem_addrs) {
    GE_CHK_BOOL_RET_STATUS(!CheckUnlink(req), ge::FAILED, "Check exist unlink flag, abort preparing memory.");
    HcclMemDesc mem_desc{};
    GELOGI("HcclRegisterMem start, size:%lu, type:%d.", addr.size, static_cast<int32_t>(addr.type));
    HcclResult ret = HcclAdapter::GetInstance().HcclRegisterMem(req.comm, remote_rank, static_cast<int>(addr.type),
                                                                addr.addr, addr.size, &mem_desc);
    GE_CHK_BOOL_RET_STATUS(ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED, "Call HcclRegisterMem failed, ret:%d",
                           ret);
    mem_desc_vec.emplace_back(mem_desc);
    GELOGI("HcclRegisterMem suc");
  }
  GE_CHK_STATUS_RET(ExchangeMem(entity, req, remote_rank, total_mem_num));
  GELOGI("PrepareMemForRank suc");
  return ge::SUCCESS;
}

ge::Status CommLinkManager::DestroyRes(HcclComm comm, std::vector<EntityPtr> &comm_entities) const {
  GELOGI("Start call DestroyRes");
  ge::Status unlink_ret = ge::SUCCESS;
  GE_CHK_BOOL_EXEC(rtCtxSetCurrent(rt_context_) == RT_ERROR_NONE, unlink_ret = ge::LLM_UNLINK_FAILED);
  for (const auto &entity : comm_entities) {
    std::lock_guard<std::mutex> pull_lock(entity->GetPullMutex());
    std::lock_guard<std::mutex> process_lock(entity->GetProcessMutex());
    auto &enabled_access_mem_descs = entity->GetEnabledAccessMemDescs();
    auto &mem_descs = entity->GetMemDescs();
    for (auto &mem_desc : mem_descs) {
      HcclResult ret = HcclAdapter::GetInstance().HcclDeregisterMem(comm, &mem_desc);
      GELOGI("Call HcclDeregisterMem ret:%d", ret);
      GE_CHK_BOOL_EXEC(ret == HcclResult::HCCL_SUCCESS, unlink_ret = ge::LLM_UNLINK_FAILED);
    }
    for (auto &mem_desc : enabled_access_mem_descs) {
      HcclResult ret = HcclAdapter::GetInstance().HcclDisableMemAccess(comm, &mem_desc);
      GELOGI("Call HcclDisableMemAccess ret:%d", ret);
      GE_CHK_BOOL_EXEC(ret == HcclResult::HCCL_SUCCESS, unlink_ret = ge::LLM_UNLINK_FAILED);
    }
    if (entity->GetStream() != nullptr) {
      rtError_t ret = rtStreamDestroy(entity->GetStream());
      GELOGI("Call rtStreamDestroy ret:%d", ret);
      GE_CHK_BOOL_EXEC(ret == RT_ERROR_NONE, unlink_ret = ge::LLM_UNLINK_FAILED);
    }
    entity->MarkEntityDestroyed();
  }
  HcclResult ret = HcclAdapter::GetInstance().HcclCommDestroy(comm);
  GELOGI("Call HcclCommDestroy ret:%d", ret);
  GE_CHK_BOOL_EXEC(ret == HcclResult::HCCL_SUCCESS, unlink_ret = ge::LLM_UNLINK_FAILED);
  return unlink_ret;
}

ge::Status CommLinkManager::PrepareMem(PrepareMemArg &req) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    GE_CHK_BOOL_RET_STATUS(comm_to_status_.find(req.comm_id) != comm_to_status_.end(), ge::FAILED,
                           "Already unlink, abort preparing memory.");
    comm_to_status_[req.comm_id].prepare_mem_flag.store(true);
    GE_CHK_BOOL_RET_STATUS(!CheckUnlink(req), ge::FAILED, "Check exist unlink flag, abort preparing memory.");
  }
  GE_MAKE_GUARD(free_flag, ([this, &req]() { comm_to_status_[req.comm_id].prepare_mem_flag.store(false); }));
  std::vector<EntityPtr> new_entities;
  std::vector<uint64_t> cluster_ids;
  std::vector<uint32_t> rank_ids;
  for (auto &iter : req.cluster2rank) {
    (void)cluster_ids.emplace_back(iter.first);
    (void)rank_ids.emplace_back(iter.second);
  }
  GEEVENT("Begin to prepare memory for clusters[%s], ranks[%s].", ge::ToString(cluster_ids).c_str(),
          ge::ToString(rank_ids).c_str());
  GE_ASSERT_RT_OK(rtCtxSetCurrent(rt_context_));
  auto local_rank_id = req.cluster2rank[cluster_id_];
  for (auto &iter : req.cluster2rank) {
    if (iter.first != cluster_id_) {
      // create comm entity
      EntityPtr entity = nullptr;
      GE_CHK_STATUS_RET(comm_entity_manager_->CreateEntity(req.comm_id, iter.first, iter.second, cluster_id_,
                                                           local_rank_id, req.comm, entity));
      GE_CHK_BOOL_RET_STATUS(entity != nullptr, ge::FAILED, "CreateEntity failed.");
      GELOGI("Success to create comm entity:%s", entity->GetDesc().c_str());
      entity->SetCacheManager(cache_manager_);
      GE_CHK_STATUS_RET(entity->Initialize());

      // create stream
      rtStream_t stream = nullptr;
      GE_ASSERT_RT_OK(
          rtStreamCreateWithFlags(&stream, RT_STREAM_PRIORITY_DEFAULT, RT_STREAM_FAST_LAUNCH | RT_STREAM_FAST_SYNC));
      entity->SetStream(stream);
      entity->SetContext(rt_context_);

      // prepare mem
      uint32_t remote_rank = iter.second;
      GE_CHK_STATUS_RET(PrepareMemForRank(entity, req, remote_rank));
      entity->SetInfo();
      (void)new_entities.emplace_back(entity);
    }
  }
  for (auto &entity : new_entities) {
    std::lock_guard<std::mutex> process_lock(entity->GetProcessMutex());
    entity->MarkEntityIdle();
  }
  return ge::SUCCESS;
}

void CommLinkManager::PrepareMemThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_prepm");
  GEEVENT("PrepareMemThread started");
  while (running_) {
    PrepareMemArg request{};
    if (!prepare_mem_queue_.Pop(request, kWaitNewRequestTimeoutInMs)) {
      continue;
    }
    GEEVENT("New prepare mem request arrived.");
    const auto start = std::chrono::steady_clock::now();
    auto ret = PrepareMem(request);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (comm_to_status_.find(request.comm_id) != comm_to_status_.end()) {
        if (ret == ge::SUCCESS) {
          comm_to_status_[request.comm_id].status = RegisterMemoryStatus::OK;
        } else {
          comm_to_status_[request.comm_id].status = RegisterMemoryStatus::FAILED;
        }
      }
    }
    const auto end = std::chrono::steady_clock::now();
    auto count = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    GEEVENT("Prepare mem time cost:%d us", count);
  }
  GEEVENT("PrepareMemThread ended");
}

void CommLinkManager::Finalize() {
  GEEVENT("CommLinkManager finalize start, start stop thread.");
  running_ = false;
  prepare_mem_queue_.Stop();
  if (prepare_mem_thread_.joinable()) {
    prepare_mem_thread_.join();
  }
  for (auto &comm_to_status : comm_to_status_) {
    std::vector<EntityPtr> entities = comm_entity_manager_->QueryEntityByCommId(comm_to_status.first);
    (void)DestroyRes(comm_to_status.second.comm, entities);
  }
  if (device_id_ != -1) {
    (void)rtDeviceReset(device_id_);
  }
  comm_to_status_.clear();
}

ge::Status CommLinkManager::Initialize(const int32_t device_id) {
  GE_ASSERT_RT_OK(rtSetDevice(device_id));
  device_id_ = device_id;
  GE_ASSERT_RT_OK(rtCtxGetCurrent(&rt_context_));
  prepare_mem_thread_ = std::thread(&CommLinkManager::PrepareMemThread, this);
  return ge::SUCCESS;
}

ge::Status CommLinkManager::Link(std::string &cluster_name, const std::map<uint64_t, uint32_t> &cluster2rank,
                                 std::string &rank_table, uint64_t &comm_id) {
  GE_CHK_BOOL_RET_STATUS(!cluster_name.empty(), ge::LLM_PARAM_INVALID,
                         "param cluster_name can not be empty.");
  GE_CHK_BOOL_RET_STATUS(cluster_name.size() < COMM_NAME_MAX_LENGTH, ge::LLM_PARAM_INVALID,
                         "param cluster_name size should be smaller than:%u", COMM_NAME_MAX_LENGTH);
  GE_CHK_BOOL_RET_STATUS(cluster2rank.find(cluster_id_) != cluster2rank.end(), ge::LLM_PARAM_INVALID,
                         "local cluster id is not exist in cluster2rank");
  std::lock_guard<std::mutex> lock(mutex_);
  GE_CHK_BOOL_RET_STATUS(comm_to_status_.size() < kMaxLinkNum, ge::LLM_PARAM_INVALID,
                         "Link num is over limit:%u.", kMaxLinkNum);
  auto local_rank = cluster2rank.at(cluster_id_);
  GE_CHK_BOOL_RET_STATUS(rtCtxSetCurrent(rt_context_) == RT_ERROR_NONE, ge::LLM_UNLINK_FAILED,
                         "Set runtime context failed.");
  HcclComm comm;
  HcclCommConfig config{};
  HcclAdapter::GetInstance().HcclCommConfigInit(&config);
  GE_ASSERT_EOK(strcpy_s(config.hcclCommName, COMM_NAME_MAX_LENGTH, cluster_name.data()));
  // 1. call InitComm, sync interface
  HcclResult ret =
      HcclAdapter::GetInstance().HcclCommInitClusterInfoMemConfig(rank_table.c_str(), local_rank, &config, &comm);
  GE_CHK_BOOL_RET_STATUS(ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED,
                         "Call HcclCommInitClusterInfoMem failed, ret:%d", ret);
  // 2. push PrepareMemArg
  comm_id = comm_id_gen_.fetch_add(1UL, std::memory_order::memory_order_relaxed);
  comm_to_status_[comm_id].comm = comm;
  comm_to_status_[comm_id].unlink_flag.store(false);
  comm_to_status_[comm_id].prepare_mem_flag.store(false);
  comm_to_status_[comm_id].status = RegisterMemoryStatus::PREPARING;
  PrepareMemArg prepare_mem_arg{comm_id, comm, cluster2rank};
  (void)prepare_mem_queue_.Push(prepare_mem_arg, true);
  GELOGI("Init comm success, comm id:%lu.", comm_id);
  return ge::SUCCESS;
}

ge::Status CommLinkManager::Unlink(uint64_t comm_id) {
  ge::Status ret;
  std::lock_guard<std::mutex> lock(mutex_);
  auto iter = comm_to_status_.find(comm_id);
  GE_CHK_BOOL_RET_STATUS(iter != comm_to_status_.end(), ge::LLM_NOT_YET_LINK, "Not yet link.");
  GELOGI("Start unlink");
  iter->second.unlink_flag.store(true);
  while (true) {
    if (!iter->second.prepare_mem_flag.load()) {
      GELOGI("Can unlink now.");
      std::vector<EntityPtr> entities = comm_entity_manager_->QueryEntityByCommId(comm_id);
      ret = DestroyRes(iter->second.comm, entities);
      break;
    } else {
      GELOGD("Wait prepare mem end.");
      // prepare mem thread running
      std::this_thread::sleep_for(std::chrono::milliseconds(kDefaultSleepTime));
    }
  }
  (void)comm_to_status_.erase(iter);
  return ret;
}

ge::Status CommLinkManager::QueryRegisterMemStatus(uint64_t comm_id, RegisterMemoryStatus &status) {
  auto ret = ge::LLM_NOT_YET_LINK;
  std::lock_guard<std::mutex> lock(mutex_);
  auto iter = comm_to_status_.find(comm_id);
  if (iter != comm_to_status_.end()) {
    status = iter->second.status;
    ret = ge::SUCCESS;
  }
  return ret;
}

void CommLinkManager::SetCommEntityManager(CommEntityManager *comm_entity_manager) {
  comm_entity_manager_ = comm_entity_manager;
}

void CommLinkManager::SetCacheManager(CacheManager *cache_manager) {
  cache_manager_ = cache_manager;
}

}  // namespace llm

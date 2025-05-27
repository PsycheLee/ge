/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "data_cache_engine_test_helper.h"

namespace llm {
HcclMem hccl_mems[16];
int cnt = 0;

std::unique_ptr<HcclApiStub> HcclApiStub::instance_;
void DataCacheEngineTestContext::Finalize() {
  cache_engine_.Finalize();
  comm_entity_manager_.Finalize();
}

void DataCacheEngineTestContext::Initialize(size_t pool_size, bool use_host_pool, bool use_batch_get) {
  if (comm_entity_ == nullptr) {
    comm_entity_manager_.Initialize(!use_batch_get);
    EXPECT_EQ(comm_entity_manager_.CreateEntity(0, 0, 0, 0, 0, nullptr, comm_entity_), ge::SUCCESS);
    comm_entity_->SetCacheManager(&cache_manager_);
    cache_engine_.SetCommEntityManager(&comm_entity_manager_);
    cache_engine_.SetCacheManager(&cache_manager_);
    std::map<ge::AscendString, ge::AscendString> options;
    std::string config_value = "{\"memory_size\": " + std::to_string(pool_size) + ", \"page_shift\": 16}";
    options[llm::LLM_OPTION_MEM_POOL_CONFIG] = config_value.c_str();
    options[llm::LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME] = "2000";
    if (use_host_pool) {
      options[llm::LLM_OPTION_HOST_MEM_POOL_CONFIG] = "{\"memory_size\": 102428800}";
    }
    if (use_batch_get) {
      options[llm::kLlmOptionEnableRemoteCacheAccessible] = "1";
    }
    cache_engine_.Initialize(options);
  }
}

llm::CommEntity &DataCacheEngineTestContext::GetCommEntry() {
  if (comm_entity_ == nullptr) {
    Initialize(false);
  }
  return *comm_entity_;
}

llm::DataCacheEngine &DataCacheEngineTestContext::CacheEngine() {
  return cache_engine_;
}

void DataCacheEngineTestContext::LinkEntities(CommEntity &src_comm_entity,
                                              CommEntity &dst_comm_entity,
                                              bool remote_cache_accessible) {
  src_comm_entity.Initialize(remote_cache_accessible);
  dst_comm_entity.Initialize(remote_cache_accessible);
  std::vector<HcclMem> src_remote_mems(3);
  src_remote_mems[0].addr = dst_comm_entity.GetCacheManager()->GetCacheTableBufferAndSize().first;
  src_remote_mems[0].size = dst_comm_entity.GetCacheManager()->GetCacheTableBufferAndSize().second;
  std::vector<HcclMem> dst_remote_mems(3);
  dst_remote_mems[0].addr = src_comm_entity.GetCacheManager()->GetCacheTableBufferAndSize().first;
  dst_remote_mems[0].size = src_comm_entity.GetCacheManager()->GetCacheTableBufferAndSize().second;
  if (!remote_cache_accessible) {
    src_remote_mems[1].addr = dst_comm_entity.GetReq();
    src_remote_mems[1].size = 2 * 1024U * 1024U;
    src_remote_mems[1].type = HCCL_MEM_TYPE_HOST;
    src_remote_mems[2].addr = dst_comm_entity.GetResp();
    src_remote_mems[2].size = 2 * 1024U * 1024U;
    src_remote_mems[2].type = HCCL_MEM_TYPE_HOST;
    dst_remote_mems[1].addr = src_comm_entity.GetReq();
    dst_remote_mems[1].size = 2 * 1024U * 1024U;
    dst_remote_mems[1].type = HCCL_MEM_TYPE_HOST;
    dst_remote_mems[2].addr = src_comm_entity.GetResp();
    dst_remote_mems[2].size = 2 * 1024U * 1024U;
    dst_remote_mems[2].type = HCCL_MEM_TYPE_HOST;
  }
  src_comm_entity.GetRemoteMems() = src_remote_mems;
  dst_comm_entity.GetRemoteMems() = dst_remote_mems;
  src_comm_entity.SetInfo();
  dst_comm_entity.SetInfo();
  src_comm_entity.MarkEntityIdle();
  dst_comm_entity.MarkEntityIdle();
}

HcclResult HcclApiStub::HcclRegisterMem(HcclComm comm,
                                        uint32_t remoteRank,
                                        int type,
                                        void *addr,
                                        uint64_t size,
                                        HcclMemDesc *desc) {
  if (cnt >= 16) {
    return HCCL_E_INTERNAL;
  }
  hccl_mems[cnt++] = {static_cast<HcclMemType>(type), addr, size};
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclDeregisterMem(HcclComm comm, HcclMemDesc *desc) {
  cnt--;
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclExchangeMemDesc(HcclComm comm,
                                            uint32_t remoteRank,
                                            HcclMemDescs *local,
                                            int timeout,
                                            HcclMemDescs *remote,
                                            uint32_t *actualNum) {
  *actualNum = local->arrayLength;
  remote->arrayLength = local->arrayLength;
  remote->array = local->array;
  return HCCL_SUCCESS;
}
int access_cnt = 0;
HcclResult HcclApiStub::HcclEnableMemAccess(HcclComm comm, HcclMemDesc *remoteDesc, HcclMem *remoteMem) {
  if (access_cnt >= 16) {
    return HCCL_E_INTERNAL;
  }
  *remoteMem = hccl_mems[access_cnt++];
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclDisableMemAccess(HcclComm comm, HcclMemDesc *remoteDesc) {
  access_cnt--;
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclCommInitClusterInfoMem(const char *cluster, uint32_t rank, HcclCommConfig *config,
                                                   HcclComm *comm) {
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclCommDestroy(HcclComm comm) {
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclBatchPut(HcclComm comm,
                                     uint32_t remoteRank,
                                     HcclOneSideOpDesc *desc,
                                     uint32_t descNum,
                                     rtStream_t stream) {
  GELOGI("remote_rank = %u, num_tasks = %u", remoteRank, descNum);
  for (uint32_t i = 0; i < descNum; ++i) {
    auto src = desc[i].localAddr;
    auto dst = desc[i].remoteAddr;
    auto size = desc[i].count;
    GELOGI("src:%p, dst:%p, size:%zu", src, dst, size);
    (void) memcpy(dst, src, size);
  }
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclBatchGet(HcclComm comm,
                                     uint32_t remoteRank,
                                     HcclOneSideOpDesc *desc,
                                     uint32_t descNum,
                                     rtStream_t stream) {
  GELOGI("remote_rank = %u, num_tasks = %u", remoteRank, descNum);
  for (uint32_t i = 0; i < descNum; ++i) {
    auto dst = desc[i].localAddr;
    auto src = desc[i].remoteAddr;
    auto size = desc[i].count;
    GELOGI("memcpy: dst = %p, src = %p, size = %zu", dst, src, size);
    (void) memcpy(dst, src, size);
  }
  return HCCL_SUCCESS;
}

HcclResult HcclApiStub::HcclRemapRegistedMemory(HcclComm *comm,
                                                  HcclMem *memInfoArray,
                                                  uint64_t commSize,
                                                  uint64_t arraySize) {
  return HCCL_SUCCESS;
}

HcclApiStub &HcclApiStub::GetInstance() {
  if (instance_ != nullptr) {
    return *instance_;
  }
  static HcclApiStub default_instance;
  return default_instance;
}

void HcclApiStub::SetStub(std::unique_ptr<HcclApiStub> instance) {
  instance_ = std::move(instance);
}

void *MockMmpaForHcclApi::DlOpen(const char *file_name, int32_t mode) {
  return (void *) 0x10000000;
}

void *MockMmpaForHcclApi::DlSym(void *handle, const char *func_name) {
  if (std::string(func_name) == "HcclCommInitClusterInfoMemConfig") {
    auto ptr = &HcclCommInitClusterInfoMem;
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclRegisterMem") {
    auto ptr = &HcclRegisterMem;
    GELOGI("HcclRegisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclDeregisterMem") {
    auto ptr = &HcclDeregisterMem;
    GELOGI("HcclDeregisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclCommConfigInit") {
    auto ptr = &HcclCommConfigInit;
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclExchangeMemDesc") {
    auto ptr = &HcclExchangeMemDesc;
    GELOGI("HcclExchangeMemDesc addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclEnableMemAccess") {
    auto ptr = &HcclEnableMemAccess;
    GELOGI("HcclEnableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclDisableMemAccess") {
    auto ptr = &HcclDisableMemAccess;
    GELOGI("HcclDisableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclCommDestroy") {
    auto ptr = &HcclCommDestroy;
    GELOGI("HcclCommDestroy addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclBatchPut") {
    auto ptr = &HcclBatchPut;
    GELOGI("HcclBatchPut addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclBatchGet") {
    auto ptr = &HcclBatchGet;
    GELOGI("HcclBatchGGet addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  } else if (std::string(func_name) == "HcclRemapRegistedMemory") {
    auto ptr = &HcclRemapRegistedMemory;
    GELOGI("HcclRemapRegistedMemory addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
    return reinterpret_cast<void *>(ptr);
  }
  return nullptr;
}

int32_t MockMmpaForHcclApi::DlClose(void *handle) {
  return 0;
}
}  // namespace llm
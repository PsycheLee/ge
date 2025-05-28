/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <vector>
#include <gtest/gtest.h>

#include "common/cache_engine.h"
#include "llm_datadist_v2.h"
#include "depends/mmpa/src/mmpa_stub.h"

using namespace std;
using namespace ::testing;
using namespace ge;

namespace llm {
namespace {
HcclResult HcclRegisterMem1(HcclComm comm, uint32_t remoteRank, int type, void *addr, uint64_t size,
                            HcclMemDesc *desc) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclRegisterMemLongTime(HcclComm comm, uint32_t remoteRank, int type, void *addr, uint64_t size,
                            HcclMemDesc *desc) {
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclRegisterMemFail(HcclComm comm, uint32_t remoteRank, int type, void *addr, uint64_t size,
                               HcclMemDesc *desc) {
  return HcclResult::HCCL_E_DRV;
}
HcclResult HcclDeregisterMem1(HcclComm comm, HcclMemDesc *desc) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclExchangeMemDesc1(HcclComm comm, uint32_t remoteRank, HcclMemDescs *local, int timeout,
                                HcclMemDescs *remote, uint32_t *actualNum) {
  *actualNum = local->arrayLength;
  remote->arrayLength = local->arrayLength;
  remote->array = local->array;
  return HcclResult::HCCL_SUCCESS;
}
int times = 0;
HcclMemDesc remote_array[16];
HcclResult HcclExchangeMemDescMemNumNotSame(HcclComm comm, uint32_t remoteRank, HcclMemDescs *local, int timeout,
                                            HcclMemDescs *remote, uint32_t *actualNum) {
  if (times < 2) {
    *actualNum = 16;
    remote->arrayLength = 16;
    remote->array = remote_array;
  } else if (times == 2) {
    *actualNum = 3;
    remote->arrayLength = 3;
    remote->array = remote_array;
  } else {
    *actualNum = 0;
    remote->arrayLength = 0;
  }
  times++;
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclEnableMemAccess1(HcclComm comm, HcclMemDesc *remoteDesc, HcclMem *remoteMem) {
  remoteMem->addr = reinterpret_cast<void *>(0x8001);
  remoteMem->size = 2U * 1024U * 1024U;
  remoteMem->type = HCCL_MEM_TYPE_HOST;
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclDisableMemAccess1(HcclComm comm, HcclMemDesc *remoteDesc) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclCommInitClusterInfoMem1(const char *cluster, uint32_t rank, HcclCommConfig *config, HcclComm *comm) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclCommDestroy1(HcclComm comm) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclRemapRegistedMemory1(HcclComm *comm, HcclMem *memInfoArray, uint64_t commSize, uint64_t arraySize) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclBatchPut1(HcclComm comm, uint32_t remoteRank, HcclOneSideOpDesc *desc, uint32_t descNum,
                         rtStream_t stream) {
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclBatchGet1(HcclComm comm, uint32_t remoteRank, HcclOneSideOpDesc *desc, uint32_t descNum,
                         rtStream_t stream) {
  *static_cast<uint64_t *>(desc->localAddr) = UINT64_MAX;
  return HcclResult::HCCL_SUCCESS;
}
uintptr_t mock_handle = 0x8001;
class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return reinterpret_cast<void *>(mock_handle);
  }

  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "HcclCommInitClusterInfoMemConfig") {
      auto ptr = &HcclCommInitClusterInfoMem1;
      GELOGI("HcclCommInitClusterInfoMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRegisterMem") {
      auto ptr = &HcclRegisterMem1;
      GELOGI("HcclRegisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDeregisterMem") {
      auto ptr = &HcclDeregisterMem1;
      GELOGI("HcclDeregisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclExchangeMemDesc") {
      auto ptr = &HcclExchangeMemDesc1;
      GELOGI("HcclExchangeMemDesc addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclEnableMemAccess") {
      auto ptr = &HcclEnableMemAccess1;
      GELOGI("HcclEnableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDisableMemAccess") {
      auto ptr = &HcclDisableMemAccess1;
      GELOGI("HcclDisableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclCommDestroy") {
      auto ptr = &HcclCommDestroy1;
      GELOGI("HcclCommDestroy addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchPut") {
      auto ptr = &HcclBatchPut1;
      GELOGI("HcclBatchPut addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchGet") {
      auto ptr = &HcclBatchGet1;
      GELOGI("HcclBatchGet addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRemapRegistedMemory") {
      auto ptr = &HcclRemapRegistedMemory1;
      GELOGI("HcclRemapRegistedMemory addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    }
    return nullptr;
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};
class MockMmpaRegisterMemFail : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return reinterpret_cast<void *>(mock_handle);
  }
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "HcclCommInitClusterInfoMemConfig") {
      auto ptr = &HcclCommInitClusterInfoMem1;
      GELOGI("HcclCommInitClusterInfoMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRegisterMem") {
      auto ptr = &HcclRegisterMemFail;
      GELOGI("HcclRegisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDeregisterMem") {
      auto ptr = &HcclDeregisterMem1;
      GELOGI("HcclDeregisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclExchangeMemDesc") {
      auto ptr = &HcclExchangeMemDesc1;
      GELOGI("HcclExchangeMemDesc addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclEnableMemAccess") {
      auto ptr = &HcclEnableMemAccess1;
      GELOGI("HcclEnableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDisableMemAccess") {
      auto ptr = &HcclDisableMemAccess1;
      GELOGI("HcclDisableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclCommDestroy") {
      auto ptr = &HcclCommDestroy1;
      GELOGI("HcclCommDestroy addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchPut") {
      auto ptr = &HcclBatchPut1;
      GELOGI("HcclBatchPut addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchGet") {
      auto ptr = &HcclBatchGet1;
      GELOGI("HcclBatchGet addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRemapRegistedMemory") {
      auto ptr = &HcclRemapRegistedMemory1;
      GELOGI("HcclRemapRegistedMemory addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    }
    return nullptr;
  }
  int32_t DlClose(void *handle) override {
    return 0;
  }
};
class MockMmpaMemNumNotSame : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return reinterpret_cast<void *>(mock_handle);
  }

  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "HcclCommInitClusterInfoMemConfig") {
      auto ptr = &HcclCommInitClusterInfoMem1;
      GELOGI("HcclCommInitClusterInfoMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRegisterMem") {
      auto ptr = &HcclRegisterMem1;
      GELOGI("HcclRegisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDeregisterMem") {
      auto ptr = &HcclDeregisterMem1;
      GELOGI("HcclDeregisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclExchangeMemDesc") {
      auto ptr = &HcclExchangeMemDescMemNumNotSame;
      GELOGI("HcclExchangeMemDesc addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclEnableMemAccess") {
      auto ptr = &HcclEnableMemAccess1;
      GELOGI("HcclEnableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDisableMemAccess") {
      auto ptr = &HcclDisableMemAccess1;
      GELOGI("HcclDisableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclCommDestroy") {
      auto ptr = &HcclCommDestroy1;
      GELOGI("HcclCommDestroy addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchPut") {
      auto ptr = &HcclBatchPut1;
      GELOGI("HcclBatchPut addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchGet") {
      auto ptr = &HcclBatchGet1;
      GELOGI("HcclBatchGet addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRemapRegistedMemory") {
      auto ptr = &HcclRemapRegistedMemory1;
      GELOGI("HcclRemapRegistedMemory addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    }
    return nullptr;
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};
class MockMmpaLongTimeRegister : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return reinterpret_cast<void *>(mock_handle);
  }

  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "HcclCommInitClusterInfoMemConfig") {
      auto ptr = &HcclCommInitClusterInfoMem1;
      GELOGI("HcclCommInitClusterInfoMemConfig addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRegisterMem") {
      auto ptr = &HcclRegisterMemLongTime;
      GELOGI("HcclRegisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDeregisterMem") {
      auto ptr = &HcclDeregisterMem1;
      GELOGI("HcclDeregisterMem addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclExchangeMemDesc") {
      auto ptr = &HcclExchangeMemDesc1;
      GELOGI("HcclExchangeMemDesc addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclEnableMemAccess") {
      auto ptr = &HcclEnableMemAccess1;
      GELOGI("HcclEnableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclDisableMemAccess") {
      auto ptr = &HcclDisableMemAccess1;
      GELOGI("HcclDisableMemAccess addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclCommDestroy") {
      auto ptr = &HcclCommDestroy1;
      GELOGI("HcclCommDestroy addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchPut") {
      auto ptr = &HcclBatchPut1;
      GELOGI("HcclBatchPut addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclBatchGet") {
      auto ptr = &HcclBatchGet1;
      GELOGI("HcclBatchGet addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRemapRegistedMemory") {
      auto ptr = &HcclRemapRegistedMemory1;
      GELOGI("HcclRemapRegistedMemory addr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    }
    return nullptr;
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};
}  // namespace
class LLMCommLinkManagerUTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {}
};

TEST_F(LLMCommLinkManagerUTest, LINK_REGISTER_FAILED_AND_NOUNLINK) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaRegisterMemFail>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  CacheDesc cache_desc{};
  cache_desc.num_tensors = 1U;
  cache_desc.data_type = ge::DT_FLOAT;
  cache_desc.shape = {2, 3};
  cache_desc.placement = 1U;
  Cache cache{};
  (void)cache.per_device_tensor_addrs.emplace_back(std::vector<uint64_t>{0x8001U});
  std::vector<CacheKey> cache_keys = {};
  CacheKey cache_key{};
  cache_key.is_allocate_blocks = true;
  cache_key.model_id = 0;
  cache_key.req_id = UINT64_MAX;
  cache_keys.emplace_back(cache_key);
  EXPECT_EQ(llm_datadist.RegisterCache(cache_desc, cache, cache_keys), ge::SUCCESS);

  std::map<uint64_t, uint32_t> cluster2rank{{1, 0}, {2, 1}};
  std::string rank_table;
  uint64_t comm_id;
  std::string cluster_name = "link";
  EXPECT_EQ(llm_datadist.Link(cluster_name, cluster2rank, rank_table, comm_id), ge::SUCCESS);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  RegisterMemoryStatus status;
  EXPECT_EQ(llm_datadist.QueryRegisterMemStatus(comm_id, status), ge::SUCCESS);
  EXPECT_EQ(status, RegisterMemoryStatus::FAILED);
  llm_datadist.LLMDataDistFinalize();
}

TEST_F(LLMCommLinkManagerUTest, LinkAndUnlinkSuc) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  CacheDesc cache_desc{};
  cache_desc.num_tensors = 1U;
  cache_desc.data_type = ge::DT_FLOAT;
  cache_desc.shape = {2, 3};
  cache_desc.placement = 1U;
  Cache cache{};
  (void)cache.per_device_tensor_addrs.emplace_back(std::vector<uint64_t>{0x8001U});
  std::vector<CacheKey> cache_keys = {};
  CacheKey cache_key{};
  cache_key.is_allocate_blocks = true;
  cache_key.model_id = 0;
  cache_key.req_id = UINT64_MAX;
  cache_keys.emplace_back(cache_key);
  EXPECT_EQ(llm_datadist.RegisterCache(cache_desc, cache, cache_keys), ge::SUCCESS);

  std::map<uint64_t, uint32_t> cluster2rank{{1, 0}, {2, 1}};
  std::string rank_table;
  uint64_t comm_id;
  std::string cluster_name = "link";
  EXPECT_EQ(llm_datadist.Link(cluster_name, cluster2rank, rank_table, comm_id), ge::SUCCESS);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  RegisterMemoryStatus status;
  EXPECT_EQ(llm_datadist.QueryRegisterMemStatus(comm_id, status), ge::SUCCESS);
  EXPECT_EQ(status, RegisterMemoryStatus::OK);
  EXPECT_EQ(llm_datadist.Unlink(comm_id), ge::SUCCESS);
  llm_datadist.LLMDataDistFinalize();
}

TEST_F(LLMCommLinkManagerUTest, LinkWhenMemNumNotSame) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaMemNumNotSame>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  CacheDesc cache_desc{};
  cache_desc.num_tensors = 1U;
  cache_desc.data_type = ge::DT_FLOAT;
  cache_desc.shape = {2, 3};
  cache_desc.placement = 1U;
  Cache cache{};
  (void)cache.per_device_tensor_addrs.emplace_back(std::vector<uint64_t>{0x8001U});
  std::vector<CacheKey> cache_keys = {};
  CacheKey cache_key{};
  cache_key.is_allocate_blocks = true;
  cache_key.model_id = 0;
  cache_key.req_id = UINT64_MAX;
  cache_keys.emplace_back(cache_key);
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(llm_datadist.RegisterCache(cache_desc, cache, cache_keys), ge::SUCCESS);
  }

  std::map<uint64_t, uint32_t> cluster2rank{{1, 0}, {2, 1}};
  std::string rank_table;
  uint64_t comm_id;
  std::string cluster_name = "link";
  EXPECT_EQ(llm_datadist.Link(cluster_name, cluster2rank, rank_table, comm_id), ge::SUCCESS);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  RegisterMemoryStatus status;
  EXPECT_EQ(llm_datadist.QueryRegisterMemStatus(comm_id, status), ge::SUCCESS);
  EXPECT_EQ(status, RegisterMemoryStatus::OK);
  EXPECT_EQ(llm_datadist.Unlink(comm_id), ge::SUCCESS);
  llm_datadist.LLMDataDistFinalize();
}

TEST_F(LLMCommLinkManagerUTest, UnlinkWhenLinkNotFinished) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaLongTimeRegister>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  CacheDesc cache_desc{};
  cache_desc.num_tensors = 1U;
  cache_desc.data_type = ge::DT_FLOAT;
  cache_desc.shape = {2, 3};
  cache_desc.placement = 1U;
  Cache cache{};
  (void)cache.per_device_tensor_addrs.emplace_back(std::vector<uint64_t>{0x8001U});
  std::vector<CacheKey> cache_keys = {};
  CacheKey cache_key{};
  cache_key.is_allocate_blocks = true;
  cache_key.model_id = 0;
  cache_key.req_id = UINT64_MAX;
  cache_keys.emplace_back(cache_key);
  EXPECT_EQ(llm_datadist.RegisterCache(cache_desc, cache, cache_keys), ge::SUCCESS);

  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  std::map<uint64_t, uint32_t> cluster2rank{{1, 0}, {2, 1}};
  std::string rank_table;
  uint64_t comm_id;
  std::string cluster_name = "link";
  EXPECT_EQ(llm_datadist.Link(cluster_name, cluster2rank, rank_table, comm_id), ge::SUCCESS);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_EQ(llm_datadist.Unlink(comm_id), ge::SUCCESS);
  llm_datadist.LLMDataDistFinalize();
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(LLMCommLinkManagerUTest, FinalizeWhenLinkNotFinished) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaLongTimeRegister>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  CacheDesc cache_desc{};
  cache_desc.num_tensors = 1U;
  cache_desc.data_type = ge::DT_FLOAT;
  cache_desc.shape = {2, 3};
  cache_desc.placement = 1U;
  Cache cache{};
  (void)cache.per_device_tensor_addrs.emplace_back(std::vector<uint64_t>{0x8001U});
  std::vector<CacheKey> cache_keys = {};
  CacheKey cache_key{};
  cache_key.is_allocate_blocks = true;
  cache_key.model_id = 0;
  cache_key.req_id = UINT64_MAX;
  cache_keys.emplace_back(cache_key);
  EXPECT_EQ(llm_datadist.RegisterCache(cache_desc, cache, cache_keys), ge::SUCCESS);

  dlog_setlevel(GE_MODULE_NAME, DLOG_INFO, 1);
  std::map<uint64_t, uint32_t> cluster2rank{{1, 0}, {2, 1}};
  std::string rank_table;
  uint64_t comm_id;
  std::string cluster_name = "link";
  EXPECT_EQ(llm_datadist.Link(cluster_name, cluster2rank, rank_table, comm_id), ge::SUCCESS);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  llm_datadist.LLMDataDistFinalize();
  dlog_setlevel(GE_MODULE_NAME, DLOG_ERROR, 1);
}

TEST_F(LLMCommLinkManagerUTest, LinkMultipleComm) {
  dlog_setlevel(0, 1, 1);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  CacheDesc cache_desc{};
  cache_desc.num_tensors = 1U;
  cache_desc.data_type = ge::DT_FLOAT;
  cache_desc.shape = {2, 3};
  cache_desc.placement = 1U;
  Cache cache{};
  (void)cache.per_device_tensor_addrs.emplace_back(std::vector<uint64_t>{0x8001U});
  std::vector<CacheKey> cache_keys = {};
  CacheKey cache_key{};
  cache_key.is_allocate_blocks = true;
  cache_key.model_id = 0;
  cache_key.req_id = UINT64_MAX;
  cache_keys.emplace_back(cache_key);
  for (int i = 0; i < 16; ++i) {
    EXPECT_EQ(llm_datadist.RegisterCache(cache_desc, cache, cache_keys), ge::SUCCESS);
  }

  std::map<uint64_t, uint32_t> cluster2rank{{1, 0}, {2, 1}};
  std::string rank_table;
  uint64_t comm_id;
  std::string cluster_name = "link";
  EXPECT_EQ(llm_datadist.Link(cluster_name, cluster2rank, rank_table, comm_id), ge::SUCCESS);

  std::map<uint64_t, uint32_t> cluster2rank2{{1, 0}, {3, 1}};
  std::string rank_table2;
  uint64_t comm_id2;
  std::string cluster_name2 = "link2";
  EXPECT_EQ(llm_datadist.Link(cluster_name2, cluster2rank2, rank_table2, comm_id2), ge::SUCCESS);

  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  RegisterMemoryStatus status;
  EXPECT_EQ(llm_datadist.QueryRegisterMemStatus(comm_id, status), ge::SUCCESS);
  EXPECT_EQ(status, RegisterMemoryStatus::OK);

  RegisterMemoryStatus status2;
  EXPECT_EQ(llm_datadist.QueryRegisterMemStatus(comm_id2, status2), ge::SUCCESS);
  EXPECT_EQ(status, RegisterMemoryStatus::OK);

  llm_datadist.LLMDataDistFinalize();
  dlog_setlevel(0, 3, 0);
}

TEST_F(LLMCommLinkManagerUTest, RemapRegistedMemorySuc) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  LLMDataDistV2 llm_datadist(1U);
  std::map<ge::AscendString, ge::AscendString> options{};
  options["llm.Role"] = "Decoder";
  EXPECT_EQ(llm_datadist.LLMDataDistInitialize(options), ge::SUCCESS);

  LLMMemInfo mem_info{};
  EXPECT_EQ(llm_datadist.RemapRegistedMemory({mem_info}), ge::SUCCESS);
  llm_datadist.LLMDataDistFinalize();
}
}  // namespace llm

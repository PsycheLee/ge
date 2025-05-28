/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/ge_common/util.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "depends/runtime/src/runtime_stub.h"
#include "v2/hccl_mem_comm.h"
#include "runtime/rt.h"

HcclMem hccl_mems[9];
int cnt = 0;
HcclResult HcclRegisterMem1(HcclComm comm, uint32_t remoteRank, int type, void *addr, uint64_t size,
                            HcclMemDesc *desc) {
  if (cnt >= 9) {
    return HCCL_E_INTERNAL;
  }
  hccl_mems[cnt++] = {static_cast<HcclMemType>(type), addr, size};
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclDeregisterMem1(HcclComm comm, HcclMemDesc *desc) {
  cnt--;
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclExchangeMemDesc1(HcclComm comm, uint32_t remoteRank, HcclMemDescs *local, int timeout,
                                HcclMemDescs *remote, uint32_t *actualNum) {
  *actualNum = local->arrayLength;
  remote->arrayLength = local->arrayLength;
  remote->array = local->array;
  return HcclResult::HCCL_SUCCESS;
}
int access_cnt = 0;
HcclResult HcclEnableMemAccess1(HcclComm comm, HcclMemDesc *remoteDesc, HcclMem *remoteMem) {
  if (access_cnt >= 9) {
    return HCCL_E_INTERNAL;
  }
  *remoteMem = hccl_mems[access_cnt++];
  return HcclResult::HCCL_SUCCESS;
}
HcclResult HcclDisableMemAccess1(HcclComm comm, HcclMemDesc *remoteDesc) {
  access_cnt--;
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
  GELOGI("remote_rank = %u, num_tasks = %u", remoteRank, descNum);
  for (uint32_t i = 0; i < descNum; ++i) {
    auto src = desc[i].localAddr;
    auto dst = desc[i].remoteAddr;
    auto size = desc[i].count;
    (void)memcpy(dst, src, size);
  }
  return HCCL_SUCCESS;
}
namespace ge {
namespace {
uintptr_t mock_handle = 0x8001;

HcclResult HcclBatchGet(HcclComm comm, uint32_t remoteRank, HcclOneSideOpDesc *desc, uint32_t descNum,
                        rtStream_t stream) {
  GELOGI("remote_rank = %u, num_tasks = %u", remoteRank, descNum);
  for (uint32_t i = 0; i < descNum; ++i) {
    auto src = desc[i].localAddr;
    auto dst = desc[i].remoteAddr;
    auto size = desc[i].count;
    (void) memcpy(src, dst, size);
  }
  return HCCL_SUCCESS;
}
}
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
      auto ptr = &HcclBatchGet;
      GELOGI("HcclBatchGetaddr:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    } else if (std::string(func_name) == "HcclRemapRegistedMemory") {
      auto ptr = &HcclRemapRegistedMemory1;
      GELOGI("HcclRemapRegistedMemory:%lu", static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
      return reinterpret_cast<void *>(ptr);
    }
    return nullptr;
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};
class RuntimeMock : public RuntimeStub {
 public:
  rtError_t rtEventQueryStatus(rtEvent_t evt, rtEventStatus_t *status)  {
    count++;
    if ((count % 5) == 0) {
      *status = RT_EVENT_RECORDED;
    } else {
      *status = RT_EVENT_INIT;
    }
    return RT_ERROR_NONE;
  }
 private:
  int count;
};
class StartMock {
 public:
  StartMock() {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
    RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  }
};
static StartMock start_mock;
}  // namespace ge
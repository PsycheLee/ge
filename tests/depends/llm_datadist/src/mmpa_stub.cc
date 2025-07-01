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
#include "hccl_stub.h"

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

HcclResult HcclBatchGet1(HcclComm comm, uint32_t remoteRank, HcclOneSideOpDesc *desc, uint32_t descNum,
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
    static const std::map<std::string, void*> func_map = {
        {"HcclCommInitClusterInfoMemConfig", reinterpret_cast<void*>(&HcclCommInitClusterInfoMemConfig)},
        {"HcclRegisterMem", reinterpret_cast<void*>(&HcclRegisterMem1)},
        {"HcclDeregisterMem", reinterpret_cast<void*>(&HcclDeregisterMem1)},
        {"HcclExchangeMemDesc", reinterpret_cast<void*>(&HcclExchangeMemDesc1)},
        {"HcclEnableMemAccess", reinterpret_cast<void*>(&HcclEnableMemAccess1)},
        {"HcclDisableMemAccess", reinterpret_cast<void*>(&HcclDisableMemAccess1)},
        {"HcclCommDestroy", reinterpret_cast<void*>(&HcclCommDestroy)},
        {"HcclBatchPut", reinterpret_cast<void*>(&HcclBatchPut1)},
        {"HcclBatchGet", reinterpret_cast<void*>(&HcclBatchGet1)},
        {"HcclRemapRegistedMemory", reinterpret_cast<void*>(&HcclRemapRegistedMemory)},
        {"HcclRegisterGlobalMem", reinterpret_cast<void*>(&HcclRegisterGlobalMem)},
        {"HcclDeregisterGlobalMem", reinterpret_cast<void*>(&HcclDeregisterGlobalMem)},
        {"HcclCommBindMem", reinterpret_cast<void*>(&HcclCommBindMem)},
        {"HcclCommUnbindMem", reinterpret_cast<void*>(&HcclCommUnbindMem)},
        {"HcclCommPrepare", reinterpret_cast<void*>(&HcclCommPrepare)},
    };
    auto it = func_map.find(func_name);
    if (it != func_map.end()) {
      GELOGI("%s addr:%lu", func_name, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(it->second)));
      return it->second;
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
/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_HCCL_SO_MANAGER_H_
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_HCCL_SO_MANAGER_H_

#include <map>
#include <mutex>
#include "runtime/rt.h"
#include "llm_datadist/llm_error_codes.h"
#include "hccl_mem_comm.h"
#include "common/common.h"

namespace llm {
using HcclRegisterMemFunc = HcclResult (*)(HcclComm comm, uint32_t remote_rank, int type, void *addr, uint64_t size,
                                           HcclMemDesc *desc);
using HcclDeregisterMemFunc = HcclResult (*)(HcclComm comm, HcclMemDesc *desc);
using HcclExchangeMemDescFunc = HcclResult (*)(HcclComm comm, uint32_t remote_rank, HcclMemDescs *local, int timeout,
                                               HcclMemDescs *remote, uint32_t *actual_num);
using HcclEnableMemAccessFunc = HcclResult (*)(HcclComm comm, HcclMemDesc *remote_desc, HcclMem *remote_mem);
using HcclDisableMemAccessFunc = HcclResult (*)(HcclComm comm, HcclMemDesc *remote_desc);
using HcclCommConfigInitFunc = void (*)(HcclCommConfig *config);
using HcclCommInitClusterInfoMemConfigFunc = HcclResult (*)(const char *cluster, uint32_t rank, HcclCommConfig *config,
                                                      HcclComm *comm);
using HcclCommDestroyFunc = HcclResult (*)(HcclComm comm);
using HcclBatchPutFunc = HcclResult (*)(HcclComm comm, uint32_t remote_rank, HcclOneSideOpDesc *desc, uint32_t descNum,
                                        rtStream_t stream);
using HcclBatchGetFunc = HcclResult (*)(HcclComm comm, uint32_t remote_rank, HcclOneSideOpDesc *desc, uint32_t descNum,
                                        rtStream_t stream);
using HcclRemapRegisteredMemoryFunc = HcclResult (*)(HcclComm *comm, HcclMem *memInfoArray, uint64_t commSize,
                                                     uint64_t arraySize);

using HcclRegisterGlobalMemFunc = HcclResult (*)(HcclMem *mem, void **memHandle);
using HcclDeregisterGlobalMemFunc = HcclResult (*)(void *memHandle);
using HcclCommBindMemFunc = HcclResult (*)(HcclComm comm, void *memHandle);
using HcclCommUnbindMemFunc = HcclResult (*)(HcclComm comm, void *memHandle);
using HcclCommPrepareFunc = HcclResult (*)(HcclComm comm, HcclPrepareConfig *prepareConfig, int32_t timeout);

class HcclAdapter {
 public:
  static HcclAdapter &GetInstance();
  ~HcclAdapter();
  ge::Status Initialize();
  void Finalize();
  HcclResult HcclRegisterMem(HcclComm comm, uint32_t remote_rank, int type, void *addr, uint64_t size,
                             HcclMemDesc *desc);
  HcclResult HcclDeregisterMem(HcclComm comm, HcclMemDesc *desc);
  HcclResult HcclExchangeMemDesc(HcclComm comm, uint32_t remote_rank, HcclMemDescs *local, int timeout,
                                 HcclMemDescs *remote, uint32_t *actual_num);
  HcclResult HcclEnableMemAccess(HcclComm comm, HcclMemDesc *remote_desc, HcclMem *remote_mem);
  HcclResult HcclDisableMemAccess(HcclComm comm, HcclMemDesc *remote_desc);
  void HcclCommConfigInit(HcclCommConfig *config);
  HcclResult HcclCommInitClusterInfoMemConfig(const char *cluster, uint32_t rank, HcclCommConfig *config,
                                              HcclComm *comm);
  HcclResult HcclCommDestroy(HcclComm comm);
  HcclResult HcclBatchPut(HcclComm comm, uint32_t remote_rank, HcclOneSideOpDesc *desc, uint32_t desc_num,
                          rtStream_t stream);
  HcclResult HcclBatchGet(HcclComm comm, uint32_t remote_rank, HcclOneSideOpDesc *desc, uint32_t desc_num,
                          rtStream_t stream) const;
  HcclResult HcclRemapRegisteredMemory(HcclComm *comm, HcclMem *memInfoArray, uint64_t commSize,
                                       uint64_t arraySize) const;
  HcclResult HcclRegisterGlobalMem(HcclMem *mem, void **memHandle);
  HcclResult HcclDeregisterGlobalMem(void *memHandle);
  HcclResult HcclCommBindMem(HcclComm comm, void *memHandle);
  HcclResult HcclCommUnbindMem(HcclComm comm, void *memHandle);
  HcclResult HcclCommPrepare(HcclComm comm, HcclPrepareConfig *prepareConfig, int32_t timeout);
  HcclAdapter(const HcclAdapter &) = delete;
  HcclAdapter(const HcclAdapter &&) = delete;
  HcclAdapter &operator=(const HcclAdapter &) = delete;
  HcclAdapter &operator=(const HcclAdapter &&) = delete;

 private:
  ge::Status LoadSo();
  ge::Status UnloadSo();
  HcclAdapter() = default;

  std::mutex mutex_;
  void *so_handle_ = nullptr;
  void *hetero_so_handle_ = nullptr;
  HcclRegisterMemFunc hccl_register_mem_func_{};
  HcclDeregisterMemFunc hccl_deregister_mem_func_{};
  HcclExchangeMemDescFunc hccl_exchange_mem_desc_func_{};
  HcclEnableMemAccessFunc hccl_enable_mem_access_func_{};
  HcclDisableMemAccessFunc hccl_disable_mem_access_func_{};
  HcclCommInitClusterInfoMemConfigFunc hccl_comm_init_cluster_info_mem_func_{};
  HcclCommDestroyFunc hccl_comm_destroy_func_{};
  HcclBatchPutFunc hccl_batch_put_func_{};
  HcclBatchGetFunc hccl_batch_get_func_{};
  HcclRemapRegisteredMemoryFunc hccl_remap_registered_memory_func_{};
  HcclRegisterGlobalMemFunc hccl_register_global_mem_func_{};
  HcclDeregisterGlobalMemFunc hccl_deregister_global_mem_func_{};
  HcclCommBindMemFunc hccl_comm_bind_mem_func_{};
  HcclCommUnbindMemFunc hccl_comm_unbind_mem_func_{};
  HcclCommPrepareFunc hccl_comm_prepare_func_{};
};

class HcclUtils {
 public:
  static ge::Status ConvertHcclErrorCode(HcclResult hccl_result, ge::Status default_status = ge::FAILED);
};
}  // namespace llm

#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_DATADIST_V2_HCCL_SO_MANAGER_H_

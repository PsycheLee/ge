/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "stub/hccl_stub.h"

HcclResult HcclRawAcceptStub(HcclConn listen_conn, HcclAddr *accept_addr, HcclConn *accept_conn) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawIsendStub(const void *buf, int32_t count, HcclDataType data_type, HcclConn conn,
                            HcclRequest *request) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawImprobeStub(HcclConn conn, int32_t *flag, HcclMessage *msg, HcclStatus *status) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawGetCountStub(const HcclStatus *status, HcclDataType data_type, int *count) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawImrecvStub(void *buf, int32_t count, HcclDataType data_type, HcclMessage *msg, HcclRequest *request) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawImrecvScatterStub(void *buf[], int counts[], int buf_count, HcclDataType data_type, HcclMessage *msg,
                                    HcclRequest *request) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawTestSomeStub(int32_t count, HcclRequest request_array[], int32_t *comp_count, int32_t comp_indices[],
                               HcclStatus comp_status[]) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawConnectStub(HcclConn conn, HcclAddr *connect_addr) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawBindStub(HcclConn conn, HcclAddr *bind_addr) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawListenStub(HcclConn conn, int back_log) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawOpenStub(HcclConn *conn) {
  return HCCL_SUCCESS;
}

HcclResult HcclRawCloseStub(HcclConn conn) {
  return HCCL_SUCCESS;
}

HcclResult HcclRegisterGlobalMemoryStub(void *addr, u64 size) {
  return HCCL_SUCCESS;
}

HcclResult HcclUnregisterGlobalMemoryStub(void *addr) {
  return HCCL_SUCCESS;
}
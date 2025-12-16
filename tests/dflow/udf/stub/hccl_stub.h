//
// Created by root on 12/5/23.
//

#ifndef UDF_HCCL_STUB_H
#define UDF_HCCL_STUB_H

#include "hccl/base.h"

HcclResult HcclRawAcceptStub(HcclConn listen_conn, HcclAddr *accept_addr, HcclConn *accept_conn);

HcclResult HcclRawIsendStub(const void *buf, int32_t count, HcclDataType data_type, HcclConn conn,
                            HcclRequest *request);

HcclResult HcclRawImprobeStub(HcclConn conn, int32_t *flag, HcclMessage *msg, HcclStatus *status);

HcclResult HcclRawGetCountStub(const HcclStatus *status, HcclDataType data_type, int *count);

HcclResult HcclRawImrecvStub(void *buf, int32_t count, HcclDataType data_type, HcclMessage *msg, HcclRequest *request);

HcclResult HcclRawImrecvScatterStub(void *buf[], int counts[], int buf_count, HcclDataType data_type, HcclMessage *msg,
                                    HcclRequest *request);

HcclResult HcclRawTestSomeStub(int32_t count, HcclRequest request_array[], int32_t *comp_count, int32_t comp_indices[],
                               HcclStatus comp_status[]);

HcclResult HcclRawConnectStub(HcclConn conn, HcclAddr *connect_addr);

HcclResult HcclRawBindStub(HcclConn conn, HcclAddr *bind_addr);

HcclResult HcclRawListenStub(HcclConn conn, int back_log);

HcclResult HcclRawOpenStub(HcclConn *conn);

HcclResult HcclRawCloseStub(HcclConn conn);

HcclResult HcclRawForceCloseStub(HcclConn conn);

HcclResult HcclRegisterGlobalMemoryStub(void *addr, u64 size);

HcclResult HcclUnregisterGlobalMemoryStub(void *addr);

#endif  // UDF_HCCL_STUB_H

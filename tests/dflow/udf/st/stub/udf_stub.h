/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#ifndef UDF_ST_DRV_STUB_H
#define UDF_ST_DRV_STUB_H

#include "flow_func/mbuf_flow_msg.h"

namespace FlowFunc {

constexpr uint32_t UDF_ST_QUEUE_MAX_DEPTH = 10;

#pragma pack(push, 1)
struct MbufStImpl {
  uint32_t mbuf_size;
  uint8_t reserve_head[256 - sizeof(MbufHeadMsg)];
  MbufHeadMsg head_msg;
  RuntimeTensorDesc tensor_desc;
  uint8_t data[4096];
};

#pragma pack(pop)

void ClearStubEschedEvents();

uint32_t CreateQueue(uint32_t depth = UDF_ST_QUEUE_MAX_DEPTH);
void DestroyQueue(uint32_t queue_id);

int32_t LinkQueueInTest(uint32_t queue_id, uint32_t linked_queue_id);

void UnlinkQueueInTest(uint32_t queue_id);
}  // namespace FlowFunc
#endif  // UDF_ST_DRV_STUB_H

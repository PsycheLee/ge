/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SEND_RECV_RESHARD_TASK_HANDLER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SEND_RECV_RESHARD_TASK_HANDLER_H_

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/reshard_task_handler.h"
#include "dflow/inc/data_flow/model/pne_model.h"

namespace ge {
namespace tp {
class SendRecvReshardTaskHandler : public ReshardTaskHandler {
 public:
  Status HandleReshardTask() override;

 private:
  Status HandleReshardTaskWithQueue();
  Status GenSrTag();
  int32_t GenOrderedIndexId(const CommPair &comm_pair) const;
  static int32_t FindCommPair(const std::vector<CommPair> &comm_pairs, const DeviceIndex &device_index);
  static Status AllControlDependencyFromHcomSends(const Node &receive_node);
  static std::string ToDeviceIdAndEngine(const vector<int32_t> &id_vec, const std::string &engine_type = PNE_ID_NPU);

  Status HandleSendAndReceive(const CommPair &comm_pair);
  Status CreateHcomSend(const CommPair &comm_pair,
                        OpDescPtr &send_op_desc);
  Status CreateHcomReceive(const CommPair &comm_pair,
                           OpDescPtr &recv_op_desc);
  Status SetCommPairGraphEngine(const CommPair &comm_pair) const;
  Status HandleRecvReshardTask(const CommPair &comm_pair, OpDescPtr recv_op, const int32_t &ordered_index_id,
                               int32_t &logic_rank_id);
  Status HandleSendReshardTask(const CommPair &comm_pair, OpDescPtr &send_op, int32_t &ordered_index_id,
                               int32_t &logic_rank_id);
  std::shared_ptr<Endpoint> CreateHcomSendEndpoint(const CommPair &comm_pair,
                                                   const std::string &unique_suffix_name,
                                                   int32_t &model_rank_id);
  std::shared_ptr<Endpoint> CreateHcomReceiveEndpoint(const CommPair &comm_pair,
                                                      int32_t &logic_rank_id);

  thread_local static std::atomic<uint32_t> sr_tag_gen_;
  thread_local static std::atomic<int32_t> logic_rank_id_gen_;
  // key1: graph name, key2: device index, val: logic_rank_id
  static std::map<std::string, std::map<DeviceIndex, int32_t>> logic_rank_ids_;
  const SendRecvReshardTask *task_info_ = nullptr;
  GeTensorDesc tensor_desc_;
  int64_t sr_tag_ = 0L;
  int32_t group_index_ = 0;
  std::string sr_tag_str_;
  std::string group_name_;
  std::map<DeviceIndex, std::vector<int32_t>> device_index_to_logic_id_;
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_SEND_RECV_RESHARD_TASK_HANDLER_H_

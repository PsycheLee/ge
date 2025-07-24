/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/reshard/send_recv_reshard_task_handler.h"
#include "common/checker.h"
#include "common/model/model_relation.h"
#include "common/plugin/ge_util.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "graph/utils/graph_utils.h"

namespace ge {
namespace tp {
namespace {
constexpr const char_t *kHcclWorldGroupName = "hccl_world_group";
constexpr const char_t *kHcomOrderedIndexId = "_hcom_ordered_index_id";
constexpr int32_t kBaseSrTagId = 10000;
constexpr int32_t kBaseLogicRankId = 10000;
constexpr uint8_t kMaxBitmapWidth = 8U;
}  // namespace
thread_local std::atomic<uint32_t> SendRecvReshardTaskHandler::sr_tag_gen_{kBaseSrTagId};
thread_local std::atomic<int32_t> SendRecvReshardTaskHandler::logic_rank_id_gen_{kBaseLogicRankId};
std::map<std::string, std::map<DeviceIndex, int32_t>> SendRecvReshardTaskHandler::logic_rank_ids_{};

Status SendRecvReshardTaskHandler::HandleSendAndReceive(const CommPair &comm_pair) {
  OpDescPtr end_op;
  GE_CHK_STATUS_RET_NOLOG(CreateOpDesc("end" + GetNameSuffix(), END, end_op));
  GE_CHK_STATUS_RET_NOLOG(end_op->UpdateInputDesc(0U, tensor_desc_));
  GE_CHK_STATUS_RET_NOLOG(end_op->UpdateOutputDesc(0U, tensor_desc_));
  auto send_node = context_->AddNode(end_op);
  GE_CHECK_NOTNULL(send_node);
  GE_CHK_STATUS_RET(context_->LinkSrcAnchorTo(send_node->GetInDataAnchor(0)));

  OpDescPtr pld_op;
  GE_CHK_STATUS_RET_NOLOG(CreateOpDesc("placeholder" + GetNameSuffix(), PLACEHOLDER, pld_op));
  const auto &src_node = context_->GetSrcNode();
  GE_ASSERT_NOTNULL(src_node);
  const auto &src_op = src_node->GetOpDesc();
  for (auto &attr : src_op->GetAllAttrs()) {
    pld_op->SetAttr(attr.first, attr.second);
  }
  GE_CHK_STATUS_RET_NOLOG(pld_op->UpdateInputDesc(0U, tensor_desc_));
  GE_CHK_STATUS_RET_NOLOG(pld_op->UpdateOutputDesc(0U, tensor_desc_));
  auto recv_node = context_->AddNode(pld_op, &comm_pair.dst_device_index);
  GE_CHECK_NOTNULL(recv_node);
  GE_CHK_STATUS_RET_NOLOG(AllControlDependencyFromHcomSends(*recv_node));
  if (group_index_ < 0) {
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(send_node->GetOutControlAnchor(), recv_node->GetInControlAnchor()));
    return SUCCESS;
  } else {
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(send_node->GetOutDataAnchor(0), recv_node->GetInDataAnchor(0)));
  }
  context_->SetOutputNode(recv_node);
  return SUCCESS;
}

Status SendRecvReshardTaskHandler::HandleReshardTaskWithQueue() {
  if (group_index_ < 0) {
    GELOGD("device index not found in comm groups");
    CommPair comm_pair;
    comm_pair.src_device_index = *context_->GetDeviceIndex();
    comm_pair.dst_device_index = DeviceIndex{PNE_ID_CPU, {0, 0, 1}};
    GE_CHK_STATUS_RET_NOLOG(HandleSendAndReceive(comm_pair));
    context_->SetOutputNode(nullptr);
    return SUCCESS;
  }
  const auto &comm_pair = task_info_->comm_pairs[group_index_];

  GE_CHK_STATUS_RET_NOLOG(HandleSendAndReceive(comm_pair));
  return SUCCESS;
}

Status SendRecvReshardTaskHandler::HandleReshardTask() {
  task_info_ = context_->GetCommTask()->send_recv_reshard_task.get();
  GE_CHECK_NOTNULL(task_info_);
  const auto &output_tensor_desc = context_->GetSrcTensorDesc();
  GE_CHECK_NOTNULL(output_tensor_desc);
  tensor_desc_ = CreateTensorDesc(*output_tensor_desc);
  if (!context_->GetDeviceIndexToLogicDeviceId().empty()) {
    device_index_to_logic_id_ = context_->GetDeviceIndexToLogicDeviceId();
  }
  GE_CHK_STATUS_RET(GenSrTag());
  group_index_ = FindCommPair(task_info_->comm_pairs, *context_->GetDeviceIndex());
  if (TensorParallelUtils::IsConnectedViaQueue()) {
    GE_CHK_STATUS_RET(HandleReshardTaskWithQueue());
  } else {
    if (group_index_ < 0) {
      GELOGD("device index not found in comm groups");
      context_->SetOutputNode(nullptr);
      return SUCCESS;
    }
    int32_t logic_rank_id = 0;
    const auto &comm_pair = task_info_->comm_pairs[group_index_];
    int32_t ordered_index_id = GenOrderedIndexId(comm_pair);
    std::vector<DeviceIndex> world_group{comm_pair.src_device_index, comm_pair.dst_device_index};
    group_name_ = context_->GetOrCreateWorldGroup();
    context_->AddUsedGroup(kHcclWorldGroupName);
    // Determine the type and deployment location of the send/recv node
    OpDescPtr send_op;
    GE_CHK_STATUS_RET(HandleSendReshardTask(comm_pair, send_op, ordered_index_id, logic_rank_id));
    OpDescPtr recv_op;
    GE_CHK_STATUS_RET(HandleRecvReshardTask(comm_pair, recv_op, ordered_index_id, logic_rank_id));
  }

  return SUCCESS;
}

Status SendRecvReshardTaskHandler::HandleSendReshardTask(const CommPair &comm_pair, OpDescPtr &send_op,
                                                         int32_t &ordered_index_id, int32_t &logic_rank_id) {
  if (comm_pair.src_device_index.engine_type == PNE_ID_CPU) {
    const auto unique_name_suffix = GetNameSuffix();
    GE_CHK_STATUS_RET_NOLOG(CreateOpDesc("cpu_send" + unique_name_suffix, END, send_op));
    (void)AttrUtils::SetInt(send_op, kHcomOrderedIndexId, ordered_index_id);
    GE_ASSERT_GRAPH_SUCCESS(send_op->UpdateInputDesc(0U, tensor_desc_), "[Update][OutputDesc] failed, send_op[%s]",
                            send_op->GetName().c_str());
    auto endpoint = CreateHcomSendEndpoint(comm_pair, unique_name_suffix, logic_rank_id);
    GE_CHECK_NOTNULL(endpoint);
    (void)P2pNode(*endpoint).SetNeedDeploy(true);
    auto send_node = context_->AddNode(send_op);
    GE_CHECK_NOTNULL(send_node);
    GE_CHK_STATUS_RET(context_->LinkSrcAnchorTo(send_node->GetInDataAnchor(0)));
  } else {
    GE_CHK_STATUS_RET_NOLOG(CreateHcomSend(comm_pair, send_op));
    (void)AttrUtils::SetBool(send_op, ATTR_NAME_NEED_MAP_RANK_ID, true);
    auto send_node = context_->AddNode(send_op);
    GE_CHECK_NOTNULL(send_node);
    GE_CHK_STATUS_RET(context_->LinkSrcAnchorTo(send_node->GetInDataAnchor(0)));
    context_->AddSendNode(send_node->GetOwnerComputeGraph()->GetName(), send_node);
  }
  return SUCCESS;
}

Status SendRecvReshardTaskHandler::HandleRecvReshardTask(const CommPair &comm_pair, OpDescPtr recv_op,
                                                         const int32_t &ordered_index_id, int32_t &logic_rank_id) {
  if (comm_pair.dst_device_index.engine_type == PNE_ID_CPU) {
    GE_CHK_STATUS_RET_NOLOG(CreateOpDesc("cpu_recv" + GetNameSuffix(), PLACEHOLDER, recv_op));
    (void)AttrUtils::SetInt(recv_op, kHcomOrderedIndexId, ordered_index_id);
    GE_ASSERT_GRAPH_SUCCESS(recv_op->UpdateOutputDesc(0U, tensor_desc_), "[Update][OutputDesc] failed, recv_op[%s]",
                            recv_op->GetName().c_str());
    auto endpoint = CreateHcomReceiveEndpoint(comm_pair, logic_rank_id);
    GE_CHECK_NOTNULL(endpoint);
    (void)P2pNode(*endpoint).SetNeedDeploy(true);
    GE_CHK_STATUS_RET_NOLOG(SetCommPairGraphEngine(comm_pair));
    auto recv_node = context_->AddNode(recv_op, &comm_pair.dst_device_index);
    GE_CHECK_NOTNULL(recv_node);
    context_->SetOutputNode(recv_node);
  } else {
    GE_CHK_STATUS_RET_NOLOG(CreateHcomReceive(comm_pair, recv_op));
    (void)AttrUtils::SetBool(recv_op, ATTR_NAME_NEED_MAP_RANK_ID, true);
    GE_CHK_STATUS_RET_NOLOG(SetCommPairGraphEngine(comm_pair));
    auto recv_node = context_->AddNode(recv_op, &comm_pair.dst_device_index);
    GE_CHECK_NOTNULL(recv_node);
    context_->AddRecvNode(recv_node->GetOwnerComputeGraph()->GetName(), recv_node);
    context_->SetOutputNode(recv_node);
  }
  GELOGD("HandleReshardTask End, ordered_index_id = %d.", ordered_index_id);
  return SUCCESS;
}

Status SendRecvReshardTaskHandler::SetCommPairGraphEngine(const CommPair &comm_pair) const {
  const auto src_graph = context_->GetOrCreateGraph(&comm_pair.src_device_index);
  GE_CHECK_NOTNULL(src_graph);
  GE_ASSERT_TRUE(AttrUtils::SetStr(src_graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, comm_pair.src_device_index.engine_type),
                 "[Set][Attr] %s to src graph[%s]", comm_pair.src_device_index.engine_type.c_str(),
                 src_graph->GetName().c_str());
  const auto dst_graph = context_->GetOrCreateGraph(&comm_pair.dst_device_index);
  GE_CHECK_NOTNULL(dst_graph);
  GE_ASSERT_TRUE(AttrUtils::SetStr(dst_graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, comm_pair.dst_device_index.engine_type),
                 "[Set][Attr] %s to dst graph[%s]", comm_pair.dst_device_index.engine_type.c_str(),
                 src_graph->GetName().c_str());
  return SUCCESS;
}

std::string SendRecvReshardTaskHandler::ToDeviceIdAndEngine(const vector<int32_t> &id_vec,
                                                            const std::string &engine_type) {
  if (id_vec.empty()) {
    GELOGW("id_vec must not be null !");
    return "";
  }
  string device_id_and_engine;
  for (const auto &id : id_vec) {
    device_id_and_engine.append(std::to_string(id)).append(":");
  }
  device_id_and_engine.append(engine_type);
  return device_id_and_engine;
}

Status SendRecvReshardTaskHandler::GenSrTag() {
  // this part is master code
  sr_tag_str_ = "tp_tag_from_" + context_->GetSrcNode()->GetName();

  // this part is added to support offload
  const auto indices = context_->GetDeviceIndex()->indices;
  GE_ASSERT_TRUE(indices.size() <= kMaxBitmapWidth);

  uint64_t device_bitmap = 0U;
  uint32_t id = 0;
  for (const auto &indice : indices) {
    if (indice > 0) {
      device_bitmap |= 1U << id;
    }
    id++;
  }
  sr_tag_ = static_cast<int64_t>((device_bitmap << 24UL) | sr_tag_gen_++);
  return SUCCESS;
}

int32_t SendRecvReshardTaskHandler::GenOrderedIndexId(const CommPair &comm_pair) const {
  // setattr index_id to keep the order of endpoint (place_holder and end node)
  return context_->GenOrderedIndexId(comm_pair, context_->GetRootGraph()->GetName());
}

std::shared_ptr<Endpoint> SendRecvReshardTaskHandler::CreateHcomSendEndpoint(const CommPair &comm_pair,
                                                                             const std::string &unique_suffix_name,
                                                                             int32_t &model_rank_id) {
  // REQUIRED_ATTR(group, String)
  // REQUIRED_ATTR(sr_tag, Int)
  // REQUIRED_ATTR(dest_rank, Int)
  GE_ASSERT_NOTNULL(context_->GetRootGraph());
  model_rank_id = logic_rank_ids_[context_->GetRootGraph()->GetName()][comm_pair.dst_device_index];
  if (model_rank_id == 0) {
    model_rank_id = logic_rank_id_gen_++;
  }

  // construct endpoint for this device and graph, store in partition state
  // endpoint name should be same as queue name
  GE_ASSERT_NOTNULL(context_->GetSrcNode());
  GE_ASSERT_NOTNULL(context_->GetSrcAnchor());
  GE_ASSERT_NOTNULL(context_->GetSrcNode());
  const auto endpoint_name = context_->GetRootGraph()->GetName() + "_" + unique_suffix_name + "_" +
                             context_->GetSrcNode()->GetName() + "_" +
                             std::to_string(context_->GetSrcAnchor()->GetIdx());
  auto endpoint = MakeShared<Endpoint>(endpoint_name, EndpointType::kEvent);
  GE_ASSERT_NOTNULL(endpoint);
  context_->SetEndpointSrcNode(endpoint_name + std::to_string(sr_tag_), context_->GetSrcNode());
  std::vector<int32_t> id_vec;
  if (!device_index_to_logic_id_.empty()) {
    id_vec = device_index_to_logic_id_[comm_pair.dst_device_index];
  }

  P2pNode(*endpoint)
      .SetGroupName(kHcclWorldGroupName)
      .SetTag(sr_tag_)
      .SetType(HCOMSEND)
      .SetPeerRank(model_rank_id)
      .SetDeviceIndices(ToDeviceIdAndEngine(id_vec, comm_pair.dst_device_index.engine_type))
      .SetIsOutput(true);

  context_->AddEndpoint(*endpoint, comm_pair.src_device_index);
  GELOGI("created endpoint [%s], engine_type:%s, group = [%s], tag = [%d], logic_peer_rank = [%d], type = [%s]",
         endpoint_name.c_str(), comm_pair.dst_device_index.engine_type.c_str(), kHcclWorldGroupName, sr_tag_,
         model_rank_id, HCOMSEND);
  return endpoint;
}

Status SendRecvReshardTaskHandler::CreateHcomSend(const CommPair &comm_pair, OpDescPtr &send_op_desc) {
  // REQUIRED_ATTR(group, String)
  // REQUIRED_ATTR(sr_tag, Int)
  // REQUIRED_ATTR(dest_rank, Int)
  const auto unique_name_suffix = GetNameSuffix();
  GE_CHK_STATUS_RET_NOLOG(CreateOpDesc("hcom_send" + unique_name_suffix, HCOMSEND, send_op_desc));
  send_op_desc->UpdateInputDesc(0U, tensor_desc_);
  GE_CHECK_NOTNULL(send_op_desc);
  (void) AttrUtils::SetStr(send_op_desc, ATTR_NAME_GROUP, kHcclWorldGroupName);
  (void) AttrUtils::SetStr(send_op_desc, HCOM_ATTR_SR_TAG, sr_tag_str_);
  (void) AttrUtils::SetInt(send_op_desc, HCOM_ATTR_SR_TAG, sr_tag_);
  (void) AttrUtils::SetBool(send_op_desc, ATTR_NAME_NEED_MAP_RANK_ID, true);
  int32_t model_rank_id = 1;
  auto endpoint = CreateHcomSendEndpoint(comm_pair, unique_name_suffix, model_rank_id);
  GE_ASSERT_NOTNULL(endpoint);
  (void) P2pNode(*endpoint).SetNeedDeploy(false);
  (void) AttrUtils::SetInt(send_op_desc, HCOM_ATTR_DEST_RANK, model_rank_id);
  GELOGI("[%s] created, group = [%s], tag = [%d], peer_rank_id = [%d]", send_op_desc->GetName().c_str(),
         kHcclWorldGroupName, sr_tag_, model_rank_id);
  return SUCCESS;
}

std::shared_ptr<Endpoint> SendRecvReshardTaskHandler::CreateHcomReceiveEndpoint(const CommPair &comm_pair,
                                                                                int32_t &logic_rank_id) {
  // REQUIRED_ATTR(group, String)
  // REQUIRED_ATTR(sr_tag, Int)
  // REQUIRED_ATTR(src_rank, Int)
  // REQUIRED_ATTR(shape, ListInt)
  // REQUIRED_ATTR(dtype, Type)
  logic_rank_id = logic_rank_ids_[context_->GetRootGraph()->GetName()][comm_pair.src_device_index];
  if (logic_rank_id == 0) {
    logic_rank_id = logic_rank_id_gen_++;
  }
  // construct endpoint for this device and graph, store in partition state
  GE_ASSERT_NOTNULL(context_->GetSrcNode());
  GE_ASSERT_NOTNULL(context_->GetSrcAnchor());
  GE_ASSERT_NOTNULL(context_->GetRootGraph());
  const auto endpoint_name = context_->GetRootGraph()->GetName() + "_" + context_->GetSrcNode()->GetName() + "_" +
                             std::to_string(context_->GetSrcAnchor()->GetIdx());
  auto endpoint = MakeShared<Endpoint>(endpoint_name, EndpointType::kEvent);
  GE_ASSERT_NOTNULL(endpoint);
  context_->SetEndpointSrcNode(endpoint_name + std::to_string(sr_tag_), context_->GetSrcNode());
  std::vector<int32_t> id_vec;
  if (!device_index_to_logic_id_.empty()) {
    id_vec = device_index_to_logic_id_[comm_pair.src_device_index];
  }
  P2pNode(*endpoint)
      .SetGroupName(kHcclWorldGroupName)
      .SetTag(sr_tag_)
      .SetType(HCOMRECEIVE)
      .SetPeerRank(logic_rank_id)
      .SetDeviceIndices(ToDeviceIdAndEngine(id_vec, comm_pair.src_device_index.engine_type))
      .SetIsOutput(false);
  context_->AddEndpoint(*endpoint, comm_pair.dst_device_index);
  GELOGI("created endpoint [%s], engine_type:%s, group = [%s], tag = [%d], logic_peer_rank = [%d], type = [%s]",
         endpoint_name.c_str(), comm_pair.src_device_index.engine_type.c_str(), kHcclWorldGroupName, sr_tag_,
         logic_rank_id, HCOMRECEIVE);
  return endpoint;
}

Status SendRecvReshardTaskHandler::CreateHcomReceive(const CommPair &comm_pair, OpDescPtr &recv_op_desc) {
  // REQUIRED_ATTR(group, String)
  // REQUIRED_ATTR(sr_tag, Int)
  // REQUIRED_ATTR(src_rank, Int)
  // REQUIRED_ATTR(shape, ListInt)
  // REQUIRED_ATTR(dtype, Type)
  GE_CHK_STATUS_RET_NOLOG(CreateOpDesc("hcom_recv" + GetNameSuffix(), HCOMRECEIVE, recv_op_desc));
  recv_op_desc->UpdateOutputDesc(0U, tensor_desc_);
  (void) AttrUtils::SetStr(recv_op_desc, ATTR_NAME_GROUP, kHcclWorldGroupName);
  (void) AttrUtils::SetStr(recv_op_desc, HCOM_ATTR_SR_TAG, sr_tag_str_);
  (void) AttrUtils::SetInt(recv_op_desc, HCOM_ATTR_SR_TAG, sr_tag_);
  (void) AttrUtils::SetListInt(recv_op_desc, HCOM_ATTR_SHAPE, tensor_desc_.GetShape().GetDims());
  (void) AttrUtils::SetDataType(recv_op_desc, HCOM_ATTR_DATA_TYPE, tensor_desc_.GetDataType());
  (void) AttrUtils::SetBool(recv_op_desc, ATTR_NAME_NEED_MAP_RANK_ID, true);
  int32_t logic_rank_id = 0;
  auto endpoint = CreateHcomReceiveEndpoint(comm_pair, logic_rank_id);
  GE_ASSERT_NOTNULL(endpoint);
  (void) P2pNode(*endpoint).SetNeedDeploy(false);
  (void) AttrUtils::SetInt(recv_op_desc, HCOM_ATTR_SRC_RANK, logic_rank_id);
  GELOGD("[%s] created, group = [%s], tag = [%d], peer_rank_id = [%d]", recv_op_desc->GetName().c_str(),
         kHcclWorldGroupName, sr_tag_, logic_rank_id);
  return SUCCESS;
}

int32_t SendRecvReshardTaskHandler::FindCommPair(const std::vector<CommPair> &comm_pairs,
                                                 const DeviceIndex &device_index) {
  int32_t group_index = 0;
  for (const auto &comm_pair : comm_pairs) {
    if (comm_pair.src_device_index == device_index) {
      return group_index;
    }
    ++group_index;
  }
  return -1;
}

Status SendRecvReshardTaskHandler::AllControlDependencyFromHcomSends(const Node &receive_node) {
  const auto &parent_graph = receive_node.GetOwnerComputeGraph();
  for (const auto &node : parent_graph->GetDirectNode()) {
    if (node->GetType() == HCOMSEND) {
      GE_CHK_GRAPH_STATUS_RET(node->GetOutControlAnchor()->LinkTo(receive_node.GetInControlAnchor()));
    }
  }
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge

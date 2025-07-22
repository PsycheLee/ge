/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/model/endpoint.h"
#include <iomanip>
#include <google/protobuf/text_format.h>
#include "common/types.h"
#include "common/util.h"
#include "common/util/mem_utils.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "inc/common/checker.h"

namespace ge {
namespace {
/**
 * P2pNode 扩展属性的索引，若需要扩展，请新增枚举类型
 */
constexpr const char_t kP2pNodeType[] = "P2pNodeType";
constexpr const char_t kP2pNodeGroupName[] = "P2pNodeGroupName";
constexpr const char_t kP2pNodeTag[] = "P2pNodeTag";
constexpr const char_t kP2pNodePeerRank[] = "P2pNodePeerRank";
constexpr const char_t kP2pNodeRealEventPeerRank[] = "P2pNodeRealEventPeerRank";
constexpr const char_t kP2pNodeDeviceIndices[] = "P2pNodeDeviceIndices";
constexpr const char_t kP2pNodeIsOutput[] = "P2pNodeIsOutput";
constexpr const char_t kP2pNodeNeedDeploy[] = "P2pNodeNeedDeploy";

/**
 * QueueDef 属性的索引，若需要扩展，请新增枚举类型
 */
constexpr const char_t kQueueDepth[] = "QueueDepth";
constexpr const char_t kQueueEnqueuePolicy[] = "QueueEnqueuePolicy";
constexpr const char_t kQueueNodeAction[] = "QueueNodeAction";

constexpr bool kDefaultBool = false;
constexpr char_t kDefaultStrVal[] = "";
constexpr int64_t kDefaultInt64Val = -1;
constexpr char_t kDefaultEnqueuePolicy[] = "FIFO";
constexpr int64_t kDefaultDepth = 128L;
}  // namespace

const std::map<AnyValue::ValueType, Endpoint::SetAttrFunc> Endpoint::set_attr_funcs_ = {
    {AnyValue::ValueType::VT_STRING, &Endpoint::SetStringAttr},
    {AnyValue::ValueType::VT_INT, &Endpoint::SetIntAttr},
    {AnyValue::ValueType::VT_BOOL, &Endpoint::SetBoolAttr}};

const std::map<ge::flow_model::proto::ModelRelationDef::AttrValue::ValueCase, Endpoint::SetAnyValueFunc>
    Endpoint::set_any_value_funcs_ = {
        {ge::flow_model::proto::ModelRelationDef::AttrValue::kS, &Endpoint::SetStringAnyValue},
        {ge::flow_model::proto::ModelRelationDef::AttrValue::kI, &Endpoint::SetIntAnyValue},
        {ge::flow_model::proto::ModelRelationDef::AttrValue::kB, &Endpoint::SetBoolAnyValue}};

EndpointType Endpoint::GetEndpointType() const {
  return endpoint_type_;
}
const std::string &Endpoint::GetName() const {
  return name_;
}
std::string &Endpoint::MutableName() {
  return name_;
}

Endpoint &Endpoint::SetName(const std::string &name) {
  name_ = name;
  return *this;
}

Endpoint &Endpoint::SetEndpointType(const EndpointType endpoint_type) {
  endpoint_type_ = endpoint_type;
  return *this;
}

void Endpoint::SetAnyValueByName(const std::string &name, const AnyValue &value) {
  (void)attrs_.SetAnyValueByName(name, value);
}

std::map<std::string, AnyValue> Endpoint::GetAllAttrs() const {
  return attrs_.GetAllAttrs();
}

Status Endpoint::SetStringAttr(const AnyValue &value, ge::flow_model::proto::ModelRelationDef::AttrValue &attr) {
  std::string attr_value;
  GE_CHK_STATUS_RET(value.GetValue(attr_value), "Get string from AnyValue failed.");
  attr.set_s(attr_value);
  return SUCCESS;
}

Status Endpoint::SetIntAttr(const AnyValue &value, ge::flow_model::proto::ModelRelationDef::AttrValue &attr) {
  int64_t attr_value = 0;
  GE_CHK_STATUS_RET(value.GetValue(attr_value), "Get int64_t from AnyValue failed.");
  attr.set_i(attr_value);
  return SUCCESS;
}

Status Endpoint::SetBoolAttr(const AnyValue &value, ge::flow_model::proto::ModelRelationDef::AttrValue &attr) {
  bool attr_value = false;
  GE_CHK_STATUS_RET(value.GetValue(attr_value), "Get bool from AnyValue failed.");
  attr.set_b(attr_value);
  return SUCCESS;
}

Status Endpoint::SetStringAnyValue(const ge::flow_model::proto::ModelRelationDef::AttrValue &attr, AnyValue &value) {
  GE_CHK_STATUS_RET(value.SetValue(attr.s()), "Get string from AttrValue failed.");
  return SUCCESS;
}

Status Endpoint::SetIntAnyValue(const ge::flow_model::proto::ModelRelationDef::AttrValue &attr, AnyValue &value) {
  GE_CHK_STATUS_RET(value.SetValue(attr.i()), "Get int from AttrValue failed.");
  return SUCCESS;
}

Status Endpoint::SetBoolAnyValue(const ge::flow_model::proto::ModelRelationDef::AttrValue &attr, AnyValue &value) {
  GE_CHK_STATUS_RET(value.SetValue(attr.b()), "Get bool from AttrValue failed.");
  return SUCCESS;
}

Status Endpoint::Serialize(ge::flow_model::proto::ModelRelationDef_Endpoint *proto_endpoint) const {
  // intrinsic attr
  proto_endpoint->set_name(GetName());
  proto_endpoint->set_endpoint_type(static_cast<int32_t>(GetEndpointType()));

  // attrs attr
  const std::map<std::string, AnyValue> name_to_value = GetAllAttrs();
  google::protobuf::Map<std::string, ge::flow_model::proto::ModelRelationDef::AttrValue> *attrs_iter =
      proto_endpoint->mutable_attrs();
  for (const auto &iter : name_to_value) {
    const auto &attr_name = iter.first;
    const auto &any_value = iter.second;
    const auto &attr_type = any_value.GetValueType();
    const auto &func_iter = set_attr_funcs_.find(attr_type);
    GE_ASSERT_TRUE(func_iter != set_attr_funcs_.cend(), "Endpoint attr type(%u) does not has process function.",
                   static_cast<int64_t>(attr_type));

    ge::flow_model::proto::ModelRelationDef::AttrValue attr_value;
    GE_CHK_STATUS_RET(func_iter->second(any_value, attr_value), "Failed to set %s attr.", attr_name.c_str());
    const auto value_type = AttrValueMap::value_type(attr_name, attr_value);
    (void)attrs_iter->insert(value_type);
  }
  return SUCCESS;
}

std::string Endpoint::SerializeToString() const {
  auto proto_endpoint = MakeShared<ge::flow_model::proto::ModelRelationDef_Endpoint>();
  GE_ASSERT_NOTNULL(proto_endpoint, "[New][EndpointProto] failed, endpoint name = %s", GetName().c_str());
  GE_ASSERT_SUCCESS(Serialize(proto_endpoint.get()), "[Serialize][Endpoint] failed, name = %s", GetName().c_str());
  std::string output;
  GE_ASSERT_TRUE(google::protobuf::TextFormat::PrintToString(*proto_endpoint, &output),
                 "[Print][ToString] failed, endpoint name = %s", GetName().c_str());
  return output;
}

bool Endpoint::ParseFromString(const std::string &data) {
  auto proto_endpoint = MakeShared<ge::flow_model::proto::ModelRelationDef_Endpoint>();
  GE_ASSERT_NOTNULL(proto_endpoint, "[New][EndpointProto] failed, endpoint name = %s", GetName().c_str());
  GE_ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(data, proto_endpoint.get()),
                 "[Parse][FromString] failed, endpoint name = %s", GetName().c_str());
  GE_ASSERT_SUCCESS(Deserialize(*proto_endpoint), "[Deserialize][Endpoint] failed, endpoint name = %s",
                    GetName().c_str());
  return true;
}

Status Endpoint::Deserialize(const ge::flow_model::proto::ModelRelationDef_Endpoint &proto_endpoint) {
  // intrinsic attr
  (void)SetName(proto_endpoint.name());
  (void)SetEndpointType(static_cast<EndpointType>(proto_endpoint.endpoint_type()));

  // attrs attr
  const auto attrs_iter = proto_endpoint.attrs();
  for (const auto &iter : attrs_iter) {
    const auto &attr_name = iter.first;
    const auto &attr_value = iter.second;
    const auto &attr_value_case = attr_value.value_case();
    const auto &func_iter = set_any_value_funcs_.find(attr_value_case);
    GE_ASSERT_TRUE(func_iter != set_any_value_funcs_.cend(), "Endpoint attr type(%u) does not has process function.",
                   static_cast<int64_t>(attr_value_case));

    AnyValue any_value;
    GE_CHK_STATUS_RET(func_iter->second(attr_value, any_value), "Failed to get %s 's any_value.", attr_name.c_str());
    this->SetAnyValueByName(attr_name, any_value);
  }
  return SUCCESS;
}

Status P2pNode::GetNameByWrappedPartitionedCall(const NodePtr &src_node, std::string &new_endpoint_name) const {
  // all pair endpoint's src anchors are all same
  const ge::ComputeGraphPtr &src_graph = src_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(src_graph);
  const auto &parent_node = src_graph->GetParentNode();
  GE_CHECK_NOTNULL(parent_node);
  // must call after partitioned call has been wrapped
  // PARTITIONED_CALL all data output has been used as the name of queue,
  // send/recv event relation is not shown in the graph, out index should add out data size
  // so, use wrapped PARTITIONED_CALL node name + event tag as the unique endpoint name,
  new_endpoint_name = parent_node->GetName() + ":sr_tag_" + std::to_string(GetTag()) + "_" + GetType();
  GELOGD("Get endpoint name %s, partitioned call out size[%u], tag[%ld]", new_endpoint_name.c_str(),
         parent_node->GetOutDataNodesSize(), GetTag());
  return SUCCESS;
}

P2pNode &P2pNode::SetType(const std::string &event_type) {
  endpoint_.SetAttr(kP2pNodeType, event_type);
  return *this;
}

P2pNode &P2pNode::SetGroupName(const std::string &group_name) {
  endpoint_.SetAttr(kP2pNodeGroupName, group_name);
  return *this;
}

P2pNode &P2pNode::SetTag(const int64_t tag) {
  endpoint_.SetAttr(kP2pNodeTag, tag);
  return *this;
}

P2pNode &P2pNode::SetPeerRank(const int64_t peer_rank) {
  endpoint_.SetAttr(kP2pNodePeerRank, peer_rank);
  return *this;
}

P2pNode &P2pNode::SetLogicPeerRank(const int64_t logic_peer_rank) {
  endpoint_.SetAttr(kP2pNodeRealEventPeerRank, logic_peer_rank);
  return *this;
}

P2pNode &P2pNode::SetDeviceIndices(const std::string &indices) {
  endpoint_.SetAttr(kP2pNodeDeviceIndices, indices);
  return *this;
}

P2pNode &P2pNode::SetIsOutput(const bool is_output) {
  endpoint_.SetAttr(kP2pNodeIsOutput, is_output);
  return *this;
}

P2pNode &P2pNode::SetNeedDeploy(const bool need_deploy) {
  endpoint_.SetAttr(kP2pNodeNeedDeploy, need_deploy);
  return *this;
}

std::string P2pNode::GetType() const {
  return endpoint_.GetAttr<std::string>(kP2pNodeType, kDefaultStrVal);
}

std::string P2pNode::GetGroupName() const {
  return endpoint_.GetAttr<std::string>(kP2pNodeGroupName, kDefaultStrVal);
}

int64_t P2pNode::GetTag() const {
  return endpoint_.GetAttr<int64_t>(kP2pNodeTag, kDefaultInt64Val);
}

int64_t P2pNode::GetPeerRank() const {
  return endpoint_.GetAttr<int64_t>(kP2pNodePeerRank, kDefaultInt64Val);
}

int64_t P2pNode::GetLogicPeerRank() const {
  return endpoint_.GetAttr<int64_t>(kP2pNodeRealEventPeerRank, kDefaultInt64Val);
}

std::string P2pNode::GetDeviceIndices() const {
  return endpoint_.GetAttr<std::string>(kP2pNodeDeviceIndices, kDefaultStrVal);
}

bool P2pNode::IsOutput() const {
  return endpoint_.GetAttr<bool>(kP2pNodeIsOutput, kDefaultBool);
}

bool P2pNode::GetNeedDeploy() const {
  return endpoint_.GetAttr<bool>(kP2pNodeNeedDeploy, kDefaultBool);
}
QueueNodeUtils &QueueNodeUtils::SetDepth(const int64_t depth) {
  endpoint_.SetAttr(kQueueDepth, depth);
  return *this;
}

QueueNodeUtils &QueueNodeUtils::SetEnqueuePolicy(const std::string &enqueue_policy) {
  endpoint_.SetAttr(kQueueEnqueuePolicy, enqueue_policy);
  return *this;
}

QueueNodeUtils &QueueNodeUtils::SetNodeAction(const int64_t action) {
  endpoint_.SetAttr(kQueueNodeAction, action);
  return *this;
}

int64_t QueueNodeUtils::GetDepth() const {
  const int64_t depth = endpoint_.GetAttr<int64_t>(kQueueDepth, kDefaultInt64Val);
  return (depth == -1L) ? kDefaultDepth : depth;
}

int64_t QueueNodeUtils::GetDepth(const Endpoint &endpoint) {
  const int64_t depth = endpoint.GetAttr<int64_t>(kQueueDepth, kDefaultInt64Val);
  return (depth == -1L) ? kDefaultDepth : depth;
}

std::string QueueNodeUtils::GetEnqueuePolicy() const {
  const std::string enqueue_policy = endpoint_.GetAttr<std::string>(kQueueEnqueuePolicy, kDefaultStrVal);
  return (enqueue_policy.empty()) ? kDefaultEnqueuePolicy : enqueue_policy;
}

std::string QueueNodeUtils::GetEnqueuePolicy(const Endpoint &endpoint) {
  const std::string enqueue_policy = endpoint.GetAttr<std::string>(kQueueEnqueuePolicy, kDefaultStrVal);
  return (enqueue_policy.empty()) ? kDefaultEnqueuePolicy : enqueue_policy;
}

bool QueueNodeUtils::GetIsControl() const {
  const int64_t action = endpoint_.GetAttr<int64_t>(kQueueNodeAction, kQueueActionDefault);
  return action == kQueueActionControl;
}

bool QueueNodeUtils::GetIsControl(const Endpoint &endpoint) {
  const int64_t action = endpoint.GetAttr<int64_t>(kQueueNodeAction, kQueueActionDefault);
  return action == kQueueActionControl;
}

bool QueueNodeUtils::GetIsStatus(const Endpoint &endpoint) {
  const int64_t action = endpoint.GetAttr<int64_t>(kQueueNodeAction, kQueueActionDefault);
  return action == kQueueActionStatus;
}

bool QueueNodeUtils::GetIsSched(const Endpoint &endpoint) {
  const int64_t action = endpoint.GetAttr<int64_t>(kQueueNodeAction, kQueueActionDefault);
  return action == kQueueActionSched;
}
}  // namespace ge

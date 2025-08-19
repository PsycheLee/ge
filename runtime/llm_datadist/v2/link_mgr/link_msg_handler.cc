/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "link_msg_handler.h"
#include <fstream>
#include <chrono>
#include "nlohmann/json.hpp"
#include "llm_datadist/llm_datadist.h"
#include "rank_table_generator.h"
#include "common/llm_utils.h"

namespace llm {
namespace {
constexpr uint32_t kMaxLinkNum = 512;
constexpr const char kOptionRdmaTrafficClass[] = "llm.RdmaTrafficClass";
constexpr const char kOptionRdmaServiceLevel[] = "llm.RdmaServiceLevel";
}

static void from_json(const nlohmann::json &j, LLMExchangeInfo &l) {
  j.at("cache_table_addr").get_to(l.cache_table_addr);
  j.at("cache_table_size").get_to(l.cache_table_size);
  j.at("req_addr").get_to(l.req_addr);
  j.at("req_size").get_to(l.req_size);
  j.at("resp_addr").get_to(l.resp_addr);
  j.at("resp_size").get_to(l.resp_size);
  j.at("cluster_id").get_to(l.cluster_id);
  j.at("comm_res").get_to(l.comm_res);
  j.at("comm_name").get_to(l.comm_name);
  j.at("timeout").get_to(l.timeout);
  j.at("force_link").get_to(l.force_link);
}

static void to_json(nlohmann::json &j, const LLMExchangeInfo &l) {
  j = nlohmann::json{};
  j["cache_table_addr"] = l.cache_table_addr;
  j["cache_table_size"] = l.cache_table_size;
  j["req_addr"] = l.req_addr;
  j["req_size"] = l.req_size;
  j["resp_addr"] = l.resp_addr;
  j["resp_size"] = l.resp_size;
  j["cluster_id"] = l.cluster_id;
  j["comm_res"] = l.comm_res;
  j["comm_name"] = l.comm_name;
  j["timeout"] = l.timeout;
  j["force_link"] = l.force_link;
}

static void from_json(const nlohmann::json &j, LLMLinkStatus &l) {
  j.at("error_code").get_to(l.error_code);
  j.at("error_message").get_to(l.error_message);
}

static void to_json(nlohmann::json &j, const LLMLinkStatus &l) {
  j = nlohmann::json{};
  j["error_code"] = l.error_code;
  j["error_message"] = l.error_message;
}

static void from_json(const nlohmann::json &j, LLMDisconnectInfo &l) {
  j.at("cluster_id").get_to(l.cluster_id);
  j.at("timeout").get_to(l.timeout);
}

static void to_json(nlohmann::json &j, const LLMDisconnectInfo &l) {
  j = nlohmann::json{};
  j["cluster_id"] = l.cluster_id;
  j["timeout"] = l.timeout;
}

ge::Status LinkMsgHandler::Initialize(const std::map<ge::AscendString, ge::AscendString> &options) {
  GE_CHECK_NOTNULL(comm_entity_manager_);
  GE_CHECK_NOTNULL(comm_mem_manager_);
  GE_CHECK_NOTNULL(cache_manager_);
  GE_CHK_STATUS_RET(LLMUtils::ParseFlag(kLlmOptionEnableRemoteCacheAccessible,
                                        options,
                                        remote_cache_accessible_),
                    "Failed to parse option %s", kLlmOptionEnableRemoteCacheAccessible);
  const auto &ip_iter = options.find(kLlmOptionListenIp);
  if (ip_iter != options.cend()) {
    local_ip_ = ip_iter->second.GetString();
  }
  const auto &it = options.find(llm_datadist::OPTION_LOCAL_COMM_RES);
  if (it != options.cend()) {
    local_comm_res_ = it->second.GetString();
  }
  if (local_comm_res_.empty() && (!local_ip_.empty())) {
    GE_CHK_STATUS_RET(LocalCommResGenerator::Generate(local_ip_, device_id_, local_comm_res_),
                      "Failed to generate local comm res, local_ip:%s, device_id:%d",
                      local_ip_.c_str(), device_id_);
  }
  local_comm_name_ = CommNameGenerator::Generate();
  HcclAdapter::GetInstance().HcclCommConfigInit(&comm_config_);
  const auto &traffic_it = options.find(kOptionRdmaTrafficClass);
  if (traffic_it != options.cend()) {
    uint32_t traffic_class = 0U;
    GE_CHK_STATUS_RET(LLMUtils::ToNumber(traffic_it->second.GetString(), traffic_class),
                      "llm.RdmaTrafficClass is invalid, value = %s",
                      traffic_it->second.GetString());
    comm_config_.hcclRdmaTrafficClass = traffic_class;
    GELOGI("set rdma traffic class to %u.", traffic_class);
  }
  const auto &service_it = options.find(kOptionRdmaServiceLevel);
  if (service_it != options.cend()) {
    uint32_t service_level = 0U;
    GE_CHK_STATUS_RET(LLMUtils::ToNumber(service_it->second.GetString(), service_level),
                      "llm.RdmaServiceLevel is invalid, value = %s", service_it->second.GetString());
    comm_config_.hcclRdmaServiceLevel = service_level;
    GELOGI("set rdma service level to %u.", service_level);
  }
  GE_ASSERT_RT_OK(aclrtGetCurrentContext(&rt_context_));
  const auto &buffer_and_size = cache_manager_->GetCacheTableBufferAndSize();
  GE_CHK_STATUS_RET(comm_mem_manager_->RegisterCommMemAddr(buffer_and_size.first,
                                                          buffer_and_size.second,
                                                          HcclMemType::HCCL_MEM_TYPE_DEVICE),
                    "Failed to register cache table addr");
  return ge::SUCCESS;
}

void LinkMsgHandler::Finalize() {
  handler_plugin_.Finalize();
  comm_entity_manager_ = nullptr;
  comm_mem_manager_ = nullptr;
  cache_manager_ = nullptr;
}

ge::Status LinkMsgHandler::StartDaemon(uint32_t listen_port) {
  handler_plugin_.RegisterConnectedProcess([this](int32_t fd) { (void) ConnectedProcess(fd); });
  return handler_plugin_.StartDaemon(listen_port);
}

ge::Status LinkMsgHandler::StopDaemon() {
  handler_plugin_.Finalize();
  return ge::SUCCESS;
}

template<typename T>
ge::Status LinkMsgHandler::SendMsg(int32_t fd, LinkMsgType msg_type, const T &msg) {
  std::string msg_str;
  try {
    nlohmann::json j = msg;
    msg_str = j.dump();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to dump msg to str, exception:%s", e.what());
    return ge::LLM_PARAM_INVALID;
  }

  uint64_t length = msg_str.size() + sizeof(msg_type);
  auto len = MsgHandlerPlugin::Write(fd, &length, sizeof(length));
  GE_CHK_BOOL_RET_STATUS(len == static_cast<ssize_t>(sizeof(length)), ge::FAILED,
                         "Failed to send msg len:%zu, expect write len:%zu, actually write len:%zd",
                         length, sizeof(length), len);
  len = MsgHandlerPlugin::Write(fd, &msg_type, sizeof(msg_type));
  GE_CHK_BOOL_RET_STATUS(len == static_cast<ssize_t>(sizeof(msg_type)),
                         ge::FAILED, "Failed to send msg type:%d, expect write len:%zu, actually write len:%zd",
                         static_cast<int32_t>(msg_type), sizeof(msg_type), len);
  len = MsgHandlerPlugin::Write(fd, msg_str.c_str(), msg_str.size());
  GE_CHK_BOOL_RET_STATUS(len == static_cast<ssize_t>(msg_str.size()),
                         ge::FAILED, "Failed to send msg:%s, expect write len:%zu, actually write len:%zd",
                         msg_str.c_str(), msg_str.size(), len);
  return ge::SUCCESS;
}

template<typename T>
ge::Status LinkMsgHandler::RecvMsg(int32_t fd, LinkMsgType msg_type, T &msg) {
  uint64_t length = 0;
  auto n = MsgHandlerPlugin::Read(fd, &length, sizeof(length));
  GE_CHK_BOOL_RET_STATUS(n == static_cast<ssize_t>(sizeof(length)),
                         ge::FAILED, "Failed to recv msg len:%zd, expect len:%zu", n, sizeof(length));
  GE_CHK_BOOL_RET_STATUS(length >= sizeof(int32_t),
                         ge::FAILED, "Failed to check msg len:%lu, expect >= %zu",
                         length, sizeof(int32_t));
  int32_t type = 0;
  n = MsgHandlerPlugin::Read(fd, &type, sizeof(type));
  GE_CHK_BOOL_RET_STATUS(n == static_cast<ssize_t>(sizeof(type)),
                         ge::FAILED, "Failed to recv msg type len:%zd, expect len:%zu", n, sizeof(type));
  GE_CHK_BOOL_RET_STATUS(msg_type == static_cast<LinkMsgType>(type),
                         ge::FAILED, "Failed to check recv msg type:%d, expect type:%d",
                         type, static_cast<int32_t>(msg_type));
  size_t msg_len = static_cast<size_t>(length) - sizeof(int32_t);
  std::vector<char> msg_str;
  msg_str.resize(msg_len + 1U);
  n = MsgHandlerPlugin::Read(fd, &msg_str[0], msg_len);
  GE_CHK_BOOL_RET_STATUS(n == static_cast<ssize_t>(msg_len),
                         ge::FAILED, "Failed to check recv msg len:%zd, expect len:%zu", n, msg_len);
  msg_str[msg_len] = '\0';
  try {
    auto j = nlohmann::json::parse(&msg_str[0]);
    msg = j.get<T>();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to load msg, exception:%s", e.what());
    return ge::LLM_PARAM_INVALID;
  }
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::RecvMsg(int32_t fd, LinkMsgType &msg_type, std::vector<char> &msg) {
  const static size_t kMaxLength = 1ULL << 20;
  uint64_t length = 0;
  auto n = MsgHandlerPlugin::Read(fd, &length, sizeof(length));
  GE_CHK_BOOL_RET_STATUS(n == static_cast<ssize_t>(sizeof(length)),
                         ge::FAILED, "Failed to recv msg len:%zd, expect len:%zu", n, sizeof(length));
  GE_CHK_BOOL_RET_STATUS(length <= kMaxLength && length > sizeof(int32_t),
                         ge::FAILED, "Failed to check msg len:%lu, must in range: (%zu, %zu]",
                         length, sizeof(int32_t), kMaxLength);
  int32_t type = 0;
  n = MsgHandlerPlugin::Read(fd, &type, sizeof(type));
  GE_CHK_BOOL_RET_STATUS(n == static_cast<ssize_t>(sizeof(type)),
                         ge::FAILED, "Failed to recv msg type len:%zd, expect len:%zu", n, sizeof(type));
  msg_type = static_cast<LinkMsgType>(type);
  size_t msg_len = static_cast<size_t>(length) - sizeof(int32_t);
  msg.resize(msg_len + 1U);
  n = MsgHandlerPlugin::Read(fd, msg.data(), msg_len);
  GE_CHK_BOOL_RET_STATUS(n == static_cast<ssize_t>(msg_len),
                         ge::FAILED, "Failed to check recv msg type:%d, recv msg len:%zd, expect len:%zu",
                         type, n, msg_len);
  msg[msg_len] = '\0';
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::ProcessConnectRequest(int32_t fd, const std::vector<char> &msg) {
  EntityMemInfoPtr mem_info_ptr = nullptr;
  GE_CHK_STATUS_RET(CreateEntityMemInfo(mem_info_ptr), "Failed to create entity mem info");
  LLMExchangeInfo exchange_info = {};
  const auto &buffer_and_size = cache_manager_->GetCacheTableBufferAndSize();
  exchange_info.cache_table_addr = PtrToValue(buffer_and_size.first);
  exchange_info.cache_table_size = static_cast<uint64_t>(buffer_and_size.second);
  exchange_info.comm_res = local_comm_res_;
  exchange_info.comm_name = local_comm_name_;
  exchange_info.cluster_id = cluster_id_;
  exchange_info.req_addr = PtrToValue(mem_info_ptr->req_);
  exchange_info.req_size = mem_info_ptr->msg_size_;
  exchange_info.resp_addr = PtrToValue(mem_info_ptr->resp_);
  exchange_info.resp_size = mem_info_ptr->msg_size_;
  GE_CHK_STATUS_RET(SendMsg(fd, LinkMsgType::kConnect, exchange_info), "Failed to send connect msg");

  auto ret = ge::SUCCESS;
  GE_MAKE_GUARD(send_status, ([fd, &ret]() {
    LLMLinkStatus status{};
    status.error_code = ret;
    LinkMsgHandler::SendMsg(fd, LinkMsgType::kStatus, status);
  }));

  LLMExchangeInfo peer_exchange_info{};
  try {
    auto j = nlohmann::json::parse(&msg[0]);
    peer_exchange_info = j.get<LLMExchangeInfo>();
  } catch (const nlohmann::json::exception &e) {
    ret = ge::LLM_PARAM_INVALID;
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to load exchange info, exception:%s", e.what());
    return ge::LLM_PARAM_INVALID;
  }
  GELOGI("Start to process link cluster, local cluster_id:%lu, remote cluster_id:%lu, timeout:%d ms.",
         cluster_id_, peer_exchange_info.cluster_id, peer_exchange_info.timeout);
  ret = ExchangeInfoProcess(peer_exchange_info, peer_exchange_info.timeout, peer_exchange_info.force_link,
                            mem_info_ptr);
  if (ret == ge::SUCCESS) {
    GELOGI("Success to process link cluster, local cluster_id:%lu, remote cluster_id:%lu.",
           cluster_id_, peer_exchange_info.cluster_id);
  }
  GE_CHK_STATUS(ret, "Failed to process peer exchange info, timeout:%d ms", peer_exchange_info.timeout);
  return ret;
}

ge::Status LinkMsgHandler::ProcessDisconnectRequest(int32_t fd, const std::vector<char> &msg) {
  auto ret = ge::SUCCESS;
  GE_MAKE_GUARD(send_status, ([fd, &ret]() {
    LLMLinkStatus status{};
    status.error_code = ret;
    LinkMsgHandler::SendMsg(fd, LinkMsgType::kStatus, status);
  }));

  LLMDisconnectInfo peer_disconnect_info{};
  try {
    auto j = nlohmann::json::parse(&msg[0]);
    peer_disconnect_info = j.get<LLMDisconnectInfo>();
  } catch (const nlohmann::json::exception &e) {
    ret = ge::LLM_PARAM_INVALID;
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to load disconnect info, exception:%s", e.what());
    return ge::LLM_PARAM_INVALID;
  }
  GELOGI("Start to process disconnect cluster, local cluster_id:%lu, remote cluster_id:%lu.",
         cluster_id_, peer_disconnect_info.cluster_id);
  ret = DisconnectInfoProcess(peer_disconnect_info);
  if (ret == ge::SUCCESS) {
    GELOGI("Success to process disconnect cluster, local cluster_id:%lu, remote cluster_id:%lu.",
           cluster_id_, peer_disconnect_info.cluster_id);
  }
  GE_CHK_STATUS(ret, "Failed to process disconnect info, local cluster_id:%lu, remote cluster_id:%lu",
                cluster_id_, peer_disconnect_info.cluster_id);
  return ret;
}

ge::Status LinkMsgHandler::ConnectedProcess(int32_t fd) {
  LinkMsgType msg_type{};
  std::vector<char> msg;
  GE_CHK_STATUS_RET(RecvMsg(fd, msg_type, msg), "Failed to recv msg");
  GE_CHK_BOOL_RET_STATUS(msg_type == LinkMsgType::kConnect || msg_type == LinkMsgType::kDisconnect,
                         ge::LLM_PARAM_INVALID,
                         "Failed to check msg type:%d", static_cast<int32_t>(msg_type));

  if (msg_type == LinkMsgType::kConnect) {
    GE_CHK_STATUS_RET(ProcessConnectRequest(fd, msg), "Failed to process connect request");
  } else {
    GE_CHK_STATUS_RET(ProcessDisconnectRequest(fd, msg), "Failed to process disconnect request");
  }
  return ge::SUCCESS;
}

std::string LinkMsgHandler::GetUniqueCommName(const std::string &local_name, const std::string &peer_name) {
  std::set<std::string> name_set;
  name_set.emplace(local_name);
  name_set.emplace(peer_name);
  return "comm_" + *name_set.begin() + "_" + *name_set.rbegin();
}

ge::Status LinkMsgHandler::SetEntityMemInfo(const LLMExchangeInfo &peer_exchange_info,
                                            EntityPtr entity, EntityMemInfoPtr &mem_info_ptr) {
  // prepare mem
  entity->SetEntityMemInfo(mem_info_ptr);
  auto &remote_mems = entity->GetRemoteMems();
  HcclMem remote_mem{};
  remote_mem.type = HcclMemType::HCCL_MEM_TYPE_DEVICE;
  remote_mem.addr = ValueToPtr(peer_exchange_info.cache_table_addr);
  remote_mem.size = peer_exchange_info.cache_table_size;
  remote_mems.emplace_back(remote_mem);
  remote_mem.type = HcclMemType::HCCL_MEM_TYPE_HOST;
  remote_mem.addr = ValueToPtr(peer_exchange_info.req_addr);
  remote_mem.size = peer_exchange_info.req_size;
  remote_mems.emplace_back(remote_mem);
  remote_mem.type = HcclMemType::HCCL_MEM_TYPE_HOST;
  remote_mem.addr = ValueToPtr(peer_exchange_info.resp_addr);
  remote_mem.size = peer_exchange_info.resp_size;
  remote_mems.emplace_back(remote_mem);
  GE_CHK_STATUS_RET(entity->SetInfo(), "Failed to set entity mem info");
  entity->MarkEntityIdle();
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::ExchangeInfoProcess(const LLMExchangeInfo &peer_exchange_info, int32_t timeout,
                                               bool force_link, EntityMemInfoPtr &mem_info_ptr) {
  auto rank_table_generator = RankTableGeneratorFactory::Create(local_comm_res_, peer_exchange_info.comm_res);
  GE_CHK_BOOL_RET_STATUS(rank_table_generator != nullptr, ge::LLM_PARAM_INVALID,
                         "Failed to create rank table generator.");
  std::string rank_table;
  GE_CHK_STATUS_RET(rank_table_generator->Generate(device_id_, rank_table), "Failed to generate rank table");
  auto local_rank_id = rank_table_generator->GetLocalRankId();
  GE_CHK_BOOL_RET_STATUS(local_rank_id >= 0, ge::LLM_PARAM_INVALID,
                         "Failed to get local rank id, please check rank table.");
  auto peer_rank_id = rank_table_generator->GetPeerRankId();
  auto comm_name = GetUniqueCommName(local_comm_name_, peer_exchange_info.comm_name);
  GE_ASSERT_EOK(strcpy_s(comm_config_.hcclCommName, COMM_NAME_MAX_LENGTH, comm_name.c_str()));

  if (force_link) {
    GE_CHK_STATUS_RET(comm_entity_manager_->DestroyEntity(peer_exchange_info.cluster_id),
                      "Failed to destroy previous entity, peer cluster id:%lu.",
                      peer_exchange_info.cluster_id);
  }
  CommEntityParams entity_param{};
  entity_param.comm_id = UINT64_MAX;  // do not use comm_id
  entity_param.peer_cluster_id = peer_exchange_info.cluster_id;
  entity_param.peer_rank_id = peer_rank_id;
  entity_param.local_cluster_id = cluster_id_;
  entity_param.local_rank_id = local_rank_id;
  entity_param.remote_cache_accessible = remote_cache_accessible_;
  EntityCommInfo::CommParams comm_params{};
  comm_params.rank_id = local_rank_id;
  comm_params.comm_config = comm_config_;
  comm_params.rank_table = rank_table;
  comm_params.mem_handles = comm_mem_manager_->GetAllRegisterMemHandles();
  constexpr uint32_t kTimeInSec = 1000;
  auto left_time = timeout % kTimeInSec == 0 ? 0 : 1;
  comm_params.timeout = timeout / kTimeInSec + left_time;
  EntityPtr entity = nullptr;
  GE_CHK_STATUS_RET(comm_entity_manager_->CreateEntity(entity_param, comm_params, entity),
                    "Failed to create entity");
  GELOGI("Success to create comm entity:%s", entity->GetDesc().c_str());
  entity->SetContext(rt_context_);
  entity->SetCacheManager(cache_manager_);
  GE_DISMISSABLE_GUARD(fail_guard, ([this, &peer_exchange_info]() {
    (void) comm_entity_manager_->DestroyEntity(peer_exchange_info.cluster_id);
  }));
  GE_CHK_STATUS_RET(SetEntityMemInfo(peer_exchange_info, entity, mem_info_ptr), "Failed ti set entity mem info");
  GE_DISMISS_GUARD(fail_guard);
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::GenerateLocalCommRes(const ClusterInfo &cluster) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!local_comm_res_.empty()) {
    return ge::SUCCESS;
  }
  GE_CHK_BOOL_RET_STATUS(cluster.local_ip_infos.size() == 1U, ge::LLM_PARAM_INVALID,
                         "In scenarios where local comm res is not configured, "
                         "local_ip_infos must be specified and only supports a size of 1.");
  GE_CHK_STATUS_RET(LLMUtils::IntToIp(cluster.local_ip_infos[0].ip, local_ip_), "Failed to covert local ip.");
  GE_CHK_STATUS_RET(LocalCommResGenerator::Generate(local_ip_, device_id_, local_comm_res_),
                    "Failed to generate local comm res, local_ip:%s, device_id:%d",
                    local_ip_.c_str(), device_id_);
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::DisconnectInfoProcess(const LLMDisconnectInfo &peer_disconnect_info) {
  return comm_entity_manager_->DestroyEntity(peer_disconnect_info.cluster_id);
}

ge::Status LinkMsgHandler::CreateEntityMemInfo(EntityMemInfoPtr &mem_info_ptr) {
  mem_info_ptr = MakeUnique<EntityMemInfo>(remote_cache_accessible_);
  GE_CHECK_NOTNULL(mem_info_ptr);
  GE_CHK_STATUS_RET(mem_info_ptr->Initialize(), "Failed to init mem info");
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::LinkCluster(const ClusterInfo &cluster, int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(cluster.remote_ip_infos.size() == 1U, ge::LLM_PARAM_INVALID,
                         "remote_ip_infos size != 1 is unsupported.");
  std::string remote_ip_str;
  GE_CHK_STATUS_RET(LLMUtils::IntToIp(cluster.remote_ip_infos[0].ip, remote_ip_str), "Failed to covert remote ip.");
  GE_CHK_STATUS_RET(GenerateLocalCommRes(cluster), "Failed to generate local comm res");
  int32_t conn_fd = 0;
  uint32_t remote_port = static_cast<uint32_t>(cluster.remote_ip_infos[0].port);
  GELOGI("Start to link cluster, local cluster_id:%lu, remote info %s:%u, timeout:%d ms.",
         cluster_id_, remote_ip_str.c_str(), remote_port, timeout);
  GE_CHK_STATUS_RET(MsgHandlerPlugin::Connect(remote_ip_str, remote_port, conn_fd, timeout, ge::LLM_LINK_FAILED),
                    "Failed to connect remote addr %s:%u, timeout=%d ms.",
                    remote_ip_str.c_str(), remote_port, timeout);
  GELOGI("connect to remote addr %s:%u success", remote_ip_str.c_str(), remote_port);

  GE_MAKE_GUARD(close_fd, ([conn_fd]() { MsgHandlerPlugin::Disconnect(conn_fd); }));
  EntityMemInfoPtr mem_info_ptr = nullptr;
  GE_CHK_STATUS_RET(CreateEntityMemInfo(mem_info_ptr), "Failed to create entity mem info");
  LLMExchangeInfo exchange_info = {};
  const auto &buffer_and_size = cache_manager_->GetCacheTableBufferAndSize();
  exchange_info.cache_table_addr = PtrToValue(buffer_and_size.first);
  exchange_info.cache_table_size = static_cast<uint64_t>(buffer_and_size.second);
  exchange_info.comm_res = local_comm_res_;
  exchange_info.comm_name = local_comm_name_;
  exchange_info.cluster_id = cluster_id_;
  exchange_info.timeout = timeout;
  // The local comm does not exist; force the peer link if the peer comm exists.
  exchange_info.force_link = comm_entity_manager_->GetEntityByRemoteClusterId(cluster.remote_cluster_id) == nullptr;
  exchange_info.req_addr = PtrToValue(mem_info_ptr->req_);
  exchange_info.req_size = mem_info_ptr->msg_size_;
  exchange_info.resp_addr = PtrToValue(mem_info_ptr->resp_);
  exchange_info.resp_size = mem_info_ptr->msg_size_;

  GE_CHK_STATUS_RET(SendMsg(conn_fd, LinkMsgType::kConnect, exchange_info), "Failed to send connect msg");
  LLMExchangeInfo peer_exchange_info = {};
  GE_CHK_STATUS_RET(RecvMsg(conn_fd, LinkMsgType::kConnect, peer_exchange_info), "Failed to recv connect msg");

  auto ret = ExchangeInfoProcess(peer_exchange_info, timeout, false, mem_info_ptr);
  LLMLinkStatus status{};
  GE_CHK_STATUS_RET(RecvMsg(conn_fd, LinkMsgType::kStatus, status), "Failed to recv status msg");
  GE_CHK_STATUS_RET(status.error_code, "Failed to check peer process ret status, error code[%u], err msg[%s]",
                    status.error_code, status.error_message.c_str());
  GE_CHK_STATUS_RET(ret, "Failed to process peer exchange info, timeout:%d", timeout);
  GELOGI("Link cluster success, local cluster_id:%lu, remote cluster_id:%lu, remote ip:%s, remote port:%u",
         cluster_id_, peer_exchange_info.cluster_id, remote_ip_str.c_str(), remote_port);
  return ge::SUCCESS;
}

ge::Status LinkMsgHandler::UnlinkCluster(const ClusterInfo &cluster, int32_t timeout, bool force_flag) {
  GELOGI("Start to unlink cluster, local cluster_id:%lu, remote cluster_id:%lu, timeout:%d ms, force_flag:%d",
         cluster_id_, cluster.remote_cluster_id, timeout, static_cast<int32_t>(force_flag));
  GE_CHK_BOOL_RET_STATUS(force_flag || cluster.remote_ip_infos.size() == 1U, ge::LLM_PARAM_INVALID,
                         "When force_flag=false, remote_ip_infos size != 1 is unsupported.");
  int32_t conn_fd = -1;
  GE_MAKE_GUARD(close_fd, ([&conn_fd]() {
    if (conn_fd != -1) {
      MsgHandlerPlugin::Disconnect(conn_fd);
    }
  }));

  if (!force_flag) {
    std::string remote_ip_str;
    GE_CHK_STATUS_RET(LLMUtils::IntToIp(cluster.remote_ip_infos[0].ip, remote_ip_str), "Failed to covert remote ip.");
    uint32_t remote_port = static_cast<uint32_t>(cluster.remote_ip_infos[0].port);
    GE_CHK_STATUS_RET(MsgHandlerPlugin::Connect(remote_ip_str, remote_port, conn_fd, timeout, ge::LLM_UNLINK_FAILED),
                      "Failed to connect remote addr %s:%u, timeout=%d ms.",
                      remote_ip_str.c_str(), remote_port, timeout);
    GELOGI("connect to remote addr %s:%u success", remote_ip_str.c_str(), remote_port);

    LLMDisconnectInfo disconnect_info = {};
    disconnect_info.cluster_id = cluster_id_;
    disconnect_info.timeout = timeout;
    GE_CHK_STATUS_RET(SendMsg(conn_fd, LinkMsgType::kDisconnect, disconnect_info), "Failed to send disconnect msg");
  }
  LLMDisconnectInfo peer_disconnect_info = {};
  peer_disconnect_info.cluster_id = cluster.remote_cluster_id;
  peer_disconnect_info.timeout = timeout;

  auto ret = DisconnectInfoProcess(peer_disconnect_info);
  if (!force_flag) {
    LLMLinkStatus status{};
    GE_CHK_STATUS_RET(RecvMsg(conn_fd, LinkMsgType::kStatus, status), "Failed to recv status msg");
    GE_CHK_STATUS_RET(status.error_code, "Failed to check peer process ret status, error code[%u], err msg[%s]",
                      status.error_code, status.error_message.c_str());
  }
  GE_CHK_STATUS_RET(ret,  "Failed to unlink cluster:%lu", cluster.remote_cluster_id);
  GELOGI("Unlink cluster success, local cluster_id:%lu, remote cluster_id:%lu, force_flag:%d",
         cluster_id_, cluster.remote_cluster_id, force_flag);
  return ge::SUCCESS;
}

size_t LinkMsgHandler::GetLinkSize() const {
  return comm_entity_manager_->GetEntitySize();
}
}  // namespace llm

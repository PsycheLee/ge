/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_utils.h"
#include <iostream>
#include <regex>
#include "mmpa/mmpa_api.h"
#include "llm_datadist/llm_engine_types.h"
#include "common/llm_inner_types.h"
#include "common/checker.h"
#include "common/ge_common/string_util.h"
#include "framework/common/debug/ge_log.h"
#include "llm_datadist/llm_datadist.h"

namespace llm {
namespace {
constexpr const char kDisableFlag[] = "0";
constexpr const char kEnableFlag[] = "1";
constexpr ge::float32_t kDefaultFloatValue = 0.0f;

ge::Status IsPositiveInteger(const std::string &input_string) {
  // 输入 字符串需要是大于0的整数
  // 检查字符串是否为空
  GE_ASSERT_TRUE(!input_string.empty(), "Input string is empty.");
  // 检查字符串是否包含非数字字符
  for (const char &c : input_string) {
    GE_ASSERT_TRUE(std::isdigit(c) != 0, "Input string contains non-numeric characters.");
  }
  return ge::SUCCESS;
}

ge::Status CheckBlocksContinuous(const std::vector<std::pair<int64_t, int64_t>> &current_group) {
  const bool is_contiguous =
      ((current_group.back().first - current_group.front().first) == static_cast<int64_t>(current_group.size() - 1U)) &&
      ((current_group.back().second - current_group.front().second) == static_cast<int64_t>(current_group.size() - 1U));
  GE_CHK_BOOL_RET_STATUS(is_contiguous, ge::FAILED,
                         "aggregate contiguous block failed, src index[%ld-%ld], dst index[%ld-%ld], group size:%zu",
                         current_group.front().first, current_group.back().first, current_group.front().second,
                         current_group.back().second, current_group.size());
  return ge::SUCCESS;
}
}  // namespace

ge::Status LLMUtils::ParserWaitTimeInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                        DecoderWaitTimeInfo &wait_time_info) {
  const auto &input_wait_time_iter = options.find(LLM_OPTION_INPUT_WAIT_TIME);
  if (input_wait_time_iter != options.cend()) {
    GELOGI("get input wait time:%s ms.", input_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(input_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "input wait time:%s is invalid, wait time value should be a positive integer.",
                           input_wait_time_iter->second.GetString());
    wait_time_info.input_wait_time = std::atoi(input_wait_time_iter->second.GetString());
  }
  const auto &sync_kv_wait_time_iter = options.find(LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME);
  if (sync_kv_wait_time_iter != options.cend()) {
    GELOGI("get sync kv wait time:%s ms.", sync_kv_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(sync_kv_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "sync kv wait time:%s is invalid, wait time value should be a positive integer.",
                           sync_kv_wait_time_iter->second.GetString());
    wait_time_info.sync_kv_wait_time = std::atoi(sync_kv_wait_time_iter->second.GetString());
  }
  const auto &nn_execute_wait_time_iter = options.find(LLM_OPTION_NN_EXECUTE_WAIT_TIME);
  if (nn_execute_wait_time_iter != options.cend()) {
    GELOGI("get nn execute wait time:%s ms.", nn_execute_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(nn_execute_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "nn execute wait time:%s is invalid, wait time value should be a positive integer.",
                           nn_execute_wait_time_iter->second.GetString());
    wait_time_info.nn_execute_wait_time = std::atoi(nn_execute_wait_time_iter->second.GetString());
  }
  const auto &proc_req_wait_time_iter = options.find(LLM_OPTION_PROCESS_REQUEST_WAIT_TIME);
  if (proc_req_wait_time_iter != options.cend()) {
    GELOGI("get process request wait time:%s ms.", proc_req_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(proc_req_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "process request wait time:%s is invalid, wait time value should be a positive integer.",
                           proc_req_wait_time_iter->second.GetString());
    wait_time_info.process_req_wait_time = std::atoi(proc_req_wait_time_iter->second.GetString());
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseFlag(const std::string &option_name,
                               const std::map<ge::AscendString, ge::AscendString> &options,
                               bool &enabled) {
  enabled = false;
  const auto iter = options.find(option_name.c_str());
  if (iter != options.cend()) {
    const std::string &value = iter->second.GetString();
    GE_ASSERT_TRUE((value == kEnableFlag) || (value == kDisableFlag),
                   "Option %s value (\"%s\") is invalid, should be \"0\" or \"1\"",
                   option_name.c_str(), value.c_str());
    GELOGI("Option %s = %s", option_name.c_str(), iter->second.GetString());
    enabled = (iter->second == kEnableFlag);
    return ge::SUCCESS;
  }
  GELOGI("Option %s not set", option_name.c_str());
  return ge::SUCCESS;
}

std::string LLMUtils::DebugString(const CacheKey &cache_key) {
  std::stringstream ss;
  ss << "prompt_cluster_id=" << cache_key.prompt_cluster_id;
  if (cache_key.prompt_cache_id == -1) {
    ss << ", model_id=" << cache_key.model_id;
  } else {
    ss << ", prompt_cache_id=" << cache_key.prompt_cache_id
       << ", prompt_batch_index=" << cache_key.prompt_batch_index;
  }
  return ss.str();
}

ge::Status LLMUtils::FindContiguousBlockIndexPair(const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                                  std::vector<std::vector<std::pair<int64_t, int64_t>>> &result) {
  const auto start = std::chrono::steady_clock::now();
  if (block_mapping.empty()) {
    return ge::SUCCESS;
  }
  std::vector<std::pair<int64_t, int64_t>> current_group;
  auto iter = block_mapping.begin();
  current_group.push_back(*iter);
  int64_t prev_key = iter->first;
  int64_t prev_value = iter->second;
  ++iter;

  while (iter != block_mapping.end()) {
    if ((iter->first == prev_key + 1) && (iter->second == prev_value + 1)) {
      current_group.push_back(*iter);
    } else {
      GE_CHK_STATUS_RET(CheckBlocksContinuous(current_group), "check blocks continuous failed");
      result.push_back(current_group);
      current_group.clear();
      current_group.push_back(*iter);
    }
    prev_key = iter->first;
    prev_value = iter->second;
    ++iter;
  }
  if (!current_group.empty()) {
    GE_CHK_STATUS_RET(CheckBlocksContinuous(current_group), "check blocks continuous failed");
    result.push_back(current_group);
  }
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] find contiguous block index pair cost time:%zu us",
         std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

ge::Status LLMUtils::FindContiguousBlockIndexPair(const std::vector<uint64_t> &src_blocks,
                                                  const std::vector<uint64_t> &dst_blocks,
                                                  std::vector<std::vector<std::pair<int64_t, int64_t>>> &result) {
  GE_CHK_BOOL_RET_STATUS(src_blocks.size() == dst_blocks.size(), ge::LLM_PARAM_INVALID,
                         "src_block num:%zu not match dst_block num:%zu", src_blocks.size(), dst_blocks.size());
  std::vector<std::pair<int64_t, int64_t>> block_mapping;
  for (size_t i = 0UL; i < src_blocks.size(); ++i) {
    block_mapping.emplace_back(std::make_pair(src_blocks[i], dst_blocks[i]));
  }
  GE_CHK_STATUS_RET(LLMUtils::FindContiguousBlockIndexPair(block_mapping, result));
  return ge::SUCCESS;
}

ge::Status LLMUtils::IpToInt(const std::string &ip, uint32_t &ip_int) {
  const std::string
      kIpPatternStr = R"(^(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)$)";
  constexpr uint32_t kNumBits = 8U;
  std::regex ip_pattern(kIpPatternStr);
  GE_CHK_BOOL_RET_STATUS(std::regex_match(ip, ip_pattern), ge::LLM_PARAM_INVALID,
                         "%s is not a valid ip address", ip.c_str());
  const auto items = ge::StringUtils::Split(ip, '.');
  ip_int = 0;
  uint32_t shift = 0;
  for (const auto &item : items) {
    ip_int = ip_int | static_cast<uint8_t>(std::stoi(item)) << shift;
    shift += kNumBits;
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseDeviceId(const std::map<ge::AscendString, ge::AscendString> &options,
                                   std::vector<int32_t> &device_ids, const char *option) {
  const auto it = options.find(option);
  if (it == options.end()) {
    GELOGW("%s is not set, default value is 0.", option);
    return ge::SUCCESS;
  }
  GE_CHK_BOOL_RET_STATUS(it->second.GetLength() > 0UL, ge::LLM_PARAM_INVALID, "option %s can not be empty.", option);
  const auto items = ge::StringUtils::Split(it->second.GetString(), ';');
  GE_CHK_BOOL_RET_STATUS(!items.empty(), ge::LLM_PARAM_INVALID, "option %s can not be empty.", option);
  for (const auto &item : items) {
    int32_t device_id = -1;
    GE_CHK_STATUS_RET(llm::LLMUtils::ToNumber(item, device_id),
                      "%s:%s is invalid, it should be composed of numbers, separated by semicolons.", option,
                      it->second.GetString());
    GE_CHK_BOOL_RET_STATUS(device_id >= 0, ge::LLM_PARAM_INVALID, "Invalid device_id: %s", it->second.GetString());
    GELOGI("Parse device success, device_id = %d", device_id);
    device_ids.emplace_back(device_id);
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::GenerateClusterInfo(uint64_t cluster_id,
                                         bool need_listen_ip,
                                         size_t device_num,
                                         std::map<ge::AscendString, ge::AscendString> &options) {
  std::stringstream ss;
  ss << "{\"cluster_id\": " << cluster_id << ", \"logic_device_id\": [";
  for (size_t i = 0; i < device_num; ++i) {
    ss << "\"0:0:" << i <<":0\"";
    if (i != (device_num - 1U)) {
      ss << ", ";
    }
  }
  ss << "]";
  if (need_listen_ip) {
    auto it = options.find(llm_datadist::OPTION_LISTEN_IP_INFO);
    GE_CHK_BOOL_RET_STATUS(it != options.cend(), ge::LLM_PARAM_INVALID, "option llm.ListenIpInfo not set");
    GELOGI("Option %s = %s", llm_datadist::OPTION_LISTEN_IP_INFO, it->second.GetString());
    const auto ip_infos = ge::StringUtils::Split(it->second.GetString(), ';');
    GE_CHK_BOOL_RET_STATUS(ip_infos.size() == device_num, ge::LLM_PARAM_INVALID,
                           "ip info num:%zu in llm.ListenIpInfo is not equal to device num:%zu", ip_infos.size(),
                           device_num);
    ss << ", \"listen_ip_info\": [";
    for (size_t i = 0; i < ip_infos.size(); ++i) {
      const auto &ip_info = ip_infos[i];
      uint32_t ip = 0;
      uint32_t port = 0;
      GE_CHK_STATUS_RET(ParseListenIpInfo(ip_info, ip, port), "Failed to parse listen ip info");
      ss << "{\"ip\": " << ip << ", \"port\": " << port << "}";
      if (i != (device_num - 1)) {
        ss << ", ";
      }
    }
    ss << "]";
  }
  ss << "}";
  const auto &cluster_config = ss.str();
  options[LLM_OPTION_CLUSTER_INFO] = cluster_config.c_str();
  GELOGI("cluster config generated: %s", cluster_config.c_str());
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseListenIpInfo(const map<ge::AscendString, ge::AscendString> &options,
                                       uint32_t &ip_int,
                                       uint32_t &port) {
  auto it = options.find(llm_datadist::OPTION_LISTEN_IP_INFO);
  GE_CHK_BOOL_RET_STATUS(it != options.cend(), ge::LLM_PARAM_INVALID, "option llm.ListenIpInfo not set");
  GELOGI("Option %s = %s", llm_datadist::OPTION_LISTEN_IP_INFO, it->second.GetString());
  std::string option_str(it->second.GetString());
  GE_CHK_STATUS_RET(ParseListenIpInfo(option_str, ip_int, port));
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseListenIpInfo(const std::string &option, uint32_t &ip_int, uint32_t &port) {
  constexpr size_t kValidItemNum = 2U;
  const auto ip_and_port = ge::StringUtils::Split(option, ':');
  GE_CHK_BOOL_RET_STATUS(ip_and_port.size() == kValidItemNum, ge::LLM_PARAM_INVALID,
                         "llm.ListenIpInfo is invalid: %s, expect ${ip}:${port}", option.c_str());
  GE_CHK_STATUS_RET(IpToInt(ip_and_port.front(), ip_int), "IP is invalid: %s, option_val = %s", ip_and_port[0].c_str(),
                    option.c_str());
  int64_t port_val = -1;
  GE_CHK_STATUS_RET(ToNumber(ip_and_port.back(), port_val), "port is invalid: %s, option_val = %s",
                    ip_and_port[1].c_str(), option.c_str());
  GE_CHK_BOOL_RET_STATUS((port_val >= 0) && (port_val <= UINT32_MAX), ge::LLM_PARAM_INVALID,
                         "port is invalid: %s, option_val = %s", ip_and_port[1].c_str(), option.c_str());
  port = static_cast<uint32_t>(port_val);
  return ge::SUCCESS;
}

std::string LLMUtils::GenerateNumaConfig(std::vector<int32_t> &device_ids) {
  std::stringstream ss;
  for (size_t i = 0; i < device_ids.size(); ++i) {
    const auto &device_id = device_ids[i];
    ss << "{\"item_id\":" << device_id << ", \"device_id\":" << device_id << R"(, "ipaddr": "192.168.0.1"})";
    if (i != (device_ids.size() - 1)) {
      ss << ", ";
    }
  }
  const auto numa_config_template = R"(
{
  "cluster": [
    {
      "cluster_nodes": [
        {
          "node_id": 0,
          "node_type": "FakeNodeType",
          "ipaddr": "127.0.0.1",
          "port": -1,
          "is_local": true,
          "data_panel": {
            "avail_ports": "65000~65535"
          },
          "item_list": [
            ITEM_LISTS
          ]
        }
      ]
    }
  ],
  "node_def": [
    {
      "node_type": "FakeNodeType",
      "resource_type": "Aarch",
      "support_links": "[HCCS,PCIE,ROCE]",
      "item_type": "FakeItemType"
    }
  ],
  "item_def": [
    {
      "item_type": "FakeItemType",
      "resource_type": "Ascend",
      "memory": "[DDR:64GB]",
      "aic_type": "[FakeAicType]"
    }
  ]
}
)";

  return ge::StringUtils::ReplaceAll(numa_config_template, "ITEM_LISTS", ss.str());
}
}  // namespace llm

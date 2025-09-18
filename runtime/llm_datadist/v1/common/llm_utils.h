/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_LLM_MANAGER_UTILS_H
#define AIR_RUNTIME_LLM_ENGINE_LLM_MANAGER_UTILS_H
#include <unordered_map>
#include <utility>
#include <dirent.h>
#include "llm_datadist/llm_error_codes.h"
#include "ge/ge_api.h"
#include "ge/ge_ir_build.h"
#include "nlohmann/json.hpp"
#include "flow_graph/data_flow.h"
#include "common/flow_graph_manager.h"
#include "common/llm_inner_types.h"

namespace llm {
constexpr const char OPTION_DATA_FLOW_DEPLOY_INFO_PATH[] = "ge.experiment.data_flow_deploy_info_path";
constexpr int32_t kDefaultInputWaitTime = 1;
constexpr int32_t kDefaultSyncKvWaitTime = 1000;
constexpr int32_t kDefaultNnExecuteWaitTime = 1000;
constexpr int32_t kDefaultProcessReqWaitTime = 3000;

struct DecoderWaitTimeInfo {
  int32_t input_wait_time{kDefaultInputWaitTime};
  int32_t sync_kv_wait_time{kDefaultSyncKvWaitTime};
  int32_t nn_execute_wait_time{kDefaultNnExecuteWaitTime};
  int32_t process_req_wait_time{kDefaultProcessReqWaitTime};
};

enum class ServerType : uint32_t { Prompt = 0U, Decoder };

class LLMUtils {
 public:
  static ge::Status ParserWaitTimeInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                       DecoderWaitTimeInfo &wait_time_info);

  template<typename T>
  static ge::Status ToNumber(const std::string &num_str, T &value) {
    std::stringstream ss(num_str);
    ss >> value;
    GE_CHK_BOOL_RET_STATUS(!ss.fail(), ge::LLM_PARAM_INVALID, "Failed to convert [%s] to number", num_str.c_str());
    GE_CHK_BOOL_RET_STATUS(ss.eof(), ge::LLM_PARAM_INVALID, "Failed to convert [%s] to number", num_str.c_str());
    return ge::SUCCESS;
  }

  static std::string DebugString(const CacheKey &cache_key);

  static ge::Status ParseDeviceId(const std::map<ge::AscendString, ge::AscendString> &options,
                                  std::vector<int32_t> &device_ids, const char *option);

  static ge::Status GenerateClusterInfo(uint64_t cluster_id,
                                        bool need_listen_ip,
                                        size_t device_num,
                                        std::map<ge::AscendString, ge::AscendString> &options);

  static std::string GenerateNumaConfig(std::vector<int32_t> &device_ids);

  static ge::Status ParseListenIpInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                      uint32_t &ip_int,
                                      uint32_t &port);

  static ge::Status IpToInt(const std::string &ip, uint32_t &ip_int);

  static ge::Status FindContiguousBlockIndexPair(const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                                 std::vector<std::vector<std::pair<int64_t, int64_t>>> &result);

  static ge::Status FindContiguousBlockIndexPair(const std::vector<uint64_t> &src_blocks,
                                                 const std::vector<uint64_t> &dst_blocks,
                                                 std::vector<std::vector<std::pair<int64_t, int64_t>>> &result);
  static ge::Status ParseFlag(const std::string &option_name,
                              const std::map<ge::AscendString, ge::AscendString> &options,
                              bool &enabled);

 private:
  static ge::Status ParseListenIpInfo(const std::string &option,
                                      uint32_t &ip_int,
                                      uint32_t &port);
};

template <typename T>
std::string ToString(const std::vector<std::vector<T>> &v) {
  bool first = true;
  std::stringstream ss;
  ss << "[";
  for (const auto &x : v) {
    if (first) {
      first = false;
      ss << ge::ToString(x);
    } else {
      ss << ", " << ge::ToString(x);
    }
  }
  ss << "]";
  return ss.str();
}
template <typename T>
std::string ToString(const std::vector<T> &v) {
  return ge::ToString(v);
}
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_LLM_MANAGER_UTILS_H

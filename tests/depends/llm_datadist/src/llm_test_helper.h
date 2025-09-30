/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_TESTS_DEPENDS_LLM_ENGINE_SRC_LLM_TEST_HELPER_H_
#define AIR_TESTS_DEPENDS_LLM_ENGINE_SRC_LLM_TEST_HELPER_H_

#include <vector>
#include <cstdlib>
#include <iostream>
#include <regex>
#include "mmpa/mmpa_api.h"
#include "llm_datadist/llm_engine_types.h"
#include "common/llm_inner_types.h"
#include "llm_datadist/llm_datadist.h"
#include "external/graph/tensor.h"

namespace llm {
const std::string PNE_ID_NPU = "NPU";
constexpr uint64_t kInvalidReqId = UINT64_MAX;
constexpr uint64_t kInvalidPrefixId = UINT64_MAX;

// deleted file runtime/llm_datadist/v1/priority_schedule/priority_schedule_manager.h, which defined RoleType
enum class RoleType : uint32_t { PROMPT = 0, DECODER, ROLE_TYPE_END };

class LLMTestUtils {
 public:
  static void BuildInput(ge::Tensor &input_tensor, const std::vector<int64_t> &shape, const size_t input_size);
};

class LLMReq {
 public:
  LLMReq() = default;
  ~LLMReq() = default;

  void SetReqId(const uint64_t req_id) {
    req_id_ = req_id;
  }

  uint64_t GetReqId() const {
    return req_id_;
  }

  void SetPromptLength(const uint64_t prompt_length) {
    prompt_length_ = prompt_length;
  }

  uint64_t GetPromptLength() const {
    return prompt_length_;
  }

  void SetPromptClusterId(const uint64_t prompt_cluster_id) {
    prompt_cluster_id_ = prompt_cluster_id;
  }

  uint64_t GetPromptClusterId() const {
    return prompt_cluster_id_;
  }

  void SetDecoderClusterId(const uint64_t decoder_cluster_id) {
    decoder_cluster_id_ = decoder_cluster_id;
  }

  uint64_t GetDecoderClusterId() const {
    return decoder_cluster_id_;
  }

  void SetPrefixId(const uint64_t prefix_id) {
    prefix_id_ = prefix_id;
  }

  uint64_t GetPrefixId() const {
    return prefix_id_;
  }

  void SetSequenceLen(const uint64_t sequence_length) {
    sequence_length_ = sequence_length;
  }

  uint64_t GetSequenceLen() const {
    return sequence_length_;
  }

 private:
  uint64_t req_id_{kInvalidReqId};
  // 请求prompt的句子长度，做完padding的值， 用于申请prompt的KVCache
  uint64_t prompt_length_{0UL};
  uint64_t prompt_cluster_id_{0UL};
  uint64_t decoder_cluster_id_{0UL};
  uint64_t prefix_id_{kInvalidPrefixId};
  uint64_t sequence_length_{0UL};
  int8_t reserved_[120];
};

#pragma pack(push, 1)
struct LLMReqInfo {
  uint64_t req_id;     // req id
  uint64_t prefix_id;  // prefix id
  uint64_t model_id;
  uint64_t prompt_length;
  bool operator==(const LLMReqInfo &info) const {
    return ((req_id == info.req_id) && (prefix_id == info.prefix_id));
  }
  bool operator<(const LLMReqInfo &info) const {
    return (req_id != info.req_id) ? (req_id < info.req_id) : (prefix_id < info.prefix_id);
  }
};
#pragma pack(pop)

inline bool operator==(const LLMReq &lhs, const LLMReq &rhs) {
  return (lhs.GetReqId() == rhs.GetReqId()) && (lhs.GetPromptClusterId() == rhs.GetPromptClusterId()) &&
         (lhs.GetPromptLength() == rhs.GetPromptLength()) && (lhs.GetDecoderClusterId() == rhs.GetDecoderClusterId());
}

inline bool operator<(const LLMReq &lhs, const LLMReq &rhs) {
  if (lhs.GetReqId() < rhs.GetReqId()) {
    return true;
  }
  if (rhs.GetReqId() < lhs.GetReqId()) {
    return false;
  }
  return lhs.GetPromptClusterId() < rhs.GetPromptClusterId();
}
} // namespace llm

#endif  // AIR_TESTS_DEPENDS_LLM_ENGINE_SRC_LLM_TEST_HELPER_H_

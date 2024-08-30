/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/manager/graph_manager_utils.h"

#include <set>

#include "common/checker.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "ge/ge_api_types.h"

namespace ge {
const char_t *kFrozenInputIndexes = "ge.exec.frozenInputIndexes";
GraphNode::GraphNode(const GraphId graph_id) : graph_id_(graph_id), sem_(1U), const_mem_(), feature_mem_() {
  std::string opt;
  (void)GetContext().GetOption(GRAPH_MAX_PARALLEL_MODEL_NUM, opt);
  int32_t max_num = 0;
  try {
    max_num = std::stoi(opt);
    if (max_num > 0) {
      max_load_record_ = max_num;
    } else {
      GELOGW("Option %s param failed:%s", GRAPH_MAX_PARALLEL_MODEL_NUM.c_str(), opt.c_str());
    }
  } catch (...) {
    GELOGW("Option %s param failed:%s", GRAPH_MAX_PARALLEL_MODEL_NUM.c_str(), opt.c_str());
  }
  GELOGD("[GraphManager] graphMaxParallelModelNum is %u", max_load_record_);
}

GraphNode::~GraphNode() = default;

void GraphNode::Lock() {
  (void)sem_.Push(0U);
}

void GraphNode::Unlock() {
  uint8_t unused;
  (void)sem_.Pop(unused);
  (void)unused;
}

void GraphNode::IncreaseLoadCount() {
  const std::unique_lock<std::mutex> lock(load_count_mu_);
  if (load_record_ == max_load_record_) {
    GELOGW("Reach the maximum of load_count:%u", kMaxLoadNum);
    return;
  }
  ++load_count_;
}

Status GraphNode::ParseFrozenInputIndex() {
  std::string frozen_input;
  (void)ge::GetContext().GetOption(kFrozenInputIndexes, frozen_input);
  if (frozen_input.empty()) {
    return SUCCESS;
  }

  std::vector<std::string> frozen_inputs = StringUtils::Split(frozen_input, ',');
  for (auto &index : frozen_inputs) {
    for (char c : index) {
      if (c != ' ' && !isdigit(c)) {
        REPORT_INPUT_ERROR("E10001", std::vector<std::string>({"parameter", "value", "reason"}),
                          std::vector<std::string>({kFrozenInputIndexes, index.c_str(),
                          " param index is not digit."}));
        GELOGE(GE_GRAPH_OPTIONS_INVALID, "[Check][Param] Option:%s, param index:%s is not digit, check invalid",
              kFrozenInputIndexes, index.c_str());
        return GE_GRAPH_OPTIONS_INVALID;
      }
    }

    int32_t frozen_input_index = -1;
    GE_ASSERT_SUCCESS(ConvertToInt32(index, frozen_input_index));
    GE_ASSERT_TRUE((frozen_input_index >= 0), "Frozen_input_index must be greater than zero: %u", frozen_input_index);
    frozen_input_indexes_.insert(static_cast<uint32_t>(frozen_input_index));
  }
  return SUCCESS;
}

void GraphNode::SetLoaded() {
  --load_count_;
  ++load_record_;
  load_flag_ = true;
}

SubGraphInfo::SubGraphInfo() : subgraph_ptr_(nullptr), ge_model_ptr_(nullptr) {}

SubGraphInfo::~SubGraphInfo() = default;

GraphModelListener::GraphModelListener() : ModelListener() {}

Status GraphModelListener::OnComputeDone(const uint32_t model_id, const uint32_t data_index, const uint32_t result_code,
                                         std::vector<ge::Tensor> &outputs) {
  (void)outputs;
  GELOGI(
      "[GraphManager] graph compute call back, model_id:%u, task_id:%u, "
      "resultCode:%u.",
      model_id, data_index, result_code);

  const std::lock_guard<std::mutex> lock(mutex_);
  result_code_ = result_code;
  is_finished_ = true;
  condition_.notify_all();

  return SUCCESS;
}

uint32_t GraphModelListener::GetResultCode() {
  // Pending until async execute graph complete
  std::unique_lock<std::mutex> lock(mutex_);
  if (!is_finished_) {
    GELOGI("[GetResultCode] wait model execute finished.");
    condition_.wait(lock);
  }

  if (!is_finished_) {
    REPORT_CALL_ERROR("E19999", "Model not run finish");
    GELOGE(INTERNAL_ERROR, "[Check][Param] model not run finish.");
    return INTERNAL_ERROR;
  }
  return result_code_;
}

Status GraphModelListener::ResetResult() {
  const std::lock_guard<std::mutex> lock(mutex_);
  result_code_ = 0U;
  is_finished_ = false;

  return SUCCESS;
}

void RunAsyncListener::SetCallback(const RunAsyncCallback &callback) {
  (void)sem_.Push(callback);
}

Status RunAsyncListener::OnComputeDone(const uint32_t model_id, const uint32_t data_index, const uint32_t result_code,
                                       std::vector<ge::Tensor> &outputs) {
  GELOGI("[GraphManager] run graph async call back, modelId:%u, taskId:%u, resultCode:%u.",
         model_id, data_index, result_code);
  RunAsyncCallback callback;
  (void)sem_.Pop(callback, 0U); // pop with no wait
  GE_CHECK_NOTNULL(callback);
  callback(result_code, outputs);
  return SUCCESS;
}
}  // namespace ge

/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PARALLEL_PARTITION_PARALLEL_STRATEGY_PARSER_H_
#define GE_GRAPH_PARALLEL_PARTITION_PARALLEL_STRATEGY_PARSER_H_
#include <unordered_map>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/types.h"
#include "nlohmann/json.hpp"

namespace ge {
class ParallelStrategyParser {
 public:
  ParallelStrategyParser() = default;
  virtual ~ParallelStrategyParser() = default;
  virtual Status ParseGraphParallelStrategy() = 0;
};

class ParallelPipelineStrategyParser : public ParallelStrategyParser {
 public:
  Status ParseGraphParallelStrategy() override;
  explicit ParallelPipelineStrategyParser(const std::string &strategy_str) :
        ParallelStrategyParser(), strategy_str_(strategy_str) {};
  ~ParallelPipelineStrategyParser() override = default;
  int32_t GetPipeStagesNum() const;
  std::string GetLogicDevIdByStageName(const std::string &stage_name) const;
  int32_t GetStageOrderByStageName(const std::string &stage_name) const;
 private:
  Status ParsePipeStages(const std::string &strategy_str, const nlohmann::json &pipe_stages);
  std::string strategy_str_;
  int32_t pipe_stage_num_{-1}; // -1 means not assigned
  std::unordered_map<std::string, std::pair<std::string, int32_t>> stage_names_2_logic_devs_;
};
} // namespace ge
#endif  // GE_GRAPH_PARALLEL_PARTITION_PARALLEL_STRATEGY_PARSER_H_

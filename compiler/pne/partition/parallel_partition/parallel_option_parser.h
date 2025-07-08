/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_COMPILER_PNE_PARTITION_PARALLEL_OPTION_PARSER_H
#define D_COMPILER_PNE_PARTITION_PARALLEL_OPTION_PARSER_H

#include "nlohmann/json.hpp"
#include "framework/common/ge_inner_error_codes.h"
#include "graph/parallelism/graph_parallel_option.h"

namespace ge {
class ParallelOptionParser {
 public:
  ParallelOptionParser() = default;
  virtual ~ParallelOptionParser() = default;
  static ParallelOptionParser &Instance() {
    static thread_local ParallelOptionParser parallel_option_parser;
    return parallel_option_parser;
  }
  Status ParseFromOption();
  bool IsGraphParallelEnabled() const;
  bool IsAutoDeploy() const;
  bool IsSemiAutoDeploy() const;
  bool NeedGraphParallelOptimize() const;
  bool IsAutoPipeline() const;
  bool IsExpertPipeline() const;
  // for aoe interactive mode
  bool IsTargetGraphStrategy() const;
  bool IsTargetShardedGraph() const;
  bool IsLoadShardedGraphMode() const;
  void GetOptions(std::map<std::string, std::string> &options) const;
  const PipelineParallelOption &GetPipelineParallelGraphOption() const {
    return graph_parallel_option_.pipeline_parallel_option;
  }
  const std::string &GetPipelineParallelStrategy() const {
    return graph_parallel_option_.pipeline_parallel_option.pipeline_strategy;
  };
  const TensorParallelOption &GetTensorParallelGraphOption() const {
    return graph_parallel_option_.tensor_parallel_option;
  }
  const GraphParallelOption &GetGraphParallelOption() const {
    return graph_parallel_option_;
  }
  const EngineParallelOption &GetEngineParallelOption() const {
    return graph_parallel_option_.engine_parallel_option;
  }
  GraphParallelOption &MutableGraphParallelOption() {
    return graph_parallel_option_;
  }
  void ResetStatus();
 private:
  Status ParseFromJson(const std::string &graph_parallel_option_path);
  Status IsOptionValid() const;
  Status ReadOptionConfigFile();
  Status ParseGraphParallelAdditionInfo(const std::string &option_path,
                                        const nlohmann::json &graph_parallel_option);
  Status GetPipelineParallelOption(const nlohmann::json &graph_parallel_option,
                                   nlohmann::json &pipeline_parallel_option);
  Status GetParallelOption(const nlohmann::json &graph_parallel_option,
                           const std::string &option_name,
                           nlohmann::json &option_json,
                           bool &is_enabled) const;
  Status ParsePipelineParallelOption(const nlohmann::json &pipeline_parallel_option);
  Status GetTensorParallelOption(const nlohmann::json &graph_parallel_option,
                                 nlohmann::json &tensor_parallel_option);
  Status ParseTensorParallelOption(const nlohmann::json &tensor_parallel_option);
  Status GetTensorShardingOption(const ascend_nlohmann::json &graph_parallel_option,
                                 ascend_nlohmann::json &tensor_sharding_option);
  Status GetDataParallelOption(const nlohmann::json &graph_parallel_option,
                               nlohmann::json &data_parallel_option);
  Status GetOffloadOption(const nlohmann::json &graph_parallel_option,
                          nlohmann::json &offload_parallel_option);
  Status ParseTensorShardingOption(const nlohmann::json &option_json,
                                   TensorShardingOption &tensor_sharding_option) const;
  Status ParseDataParallelOption(const nlohmann::json &option_json,
                                 DataParallelOption &data_parallel_option) const;
  Status ParseOffloadOption(const nlohmann::json &option_json,
                            OptimizerOffloadGraphOption &offload_parallel_option);
  static Status ParseEngineParallelOption(EngineParallelOption &engine_parallel_option);
  nlohmann::json graph_parallel_option_json_;
  GraphParallelOption graph_parallel_option_;
  std::string json_file_path_;
};
} // namespace ge
#endif  // D_COMPILER_PNE_PARTITION_PARALLEL_OPTION_PARSER_H

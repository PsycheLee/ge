/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AICPU_AICPU_GRAPH_OPTIMIZER_H_
#define AICPU_AICPU_GRAPH_OPTIMIZER_H_

#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>
#include "aicpu_ops_kernel_info_store/op_struct.h"
#include "common/optimizer/graph_optimizer.h"
#include "common/optimizer/optimize_utility.h"
#include "config/ops_parallel_rule_json_file.h"
#include "graph/option/optimization_option_info.h"
#include "register/optimization_option_registry.h"

namespace {
constexpr uint64_t kAutoCastModeOff = 0;
constexpr uint64_t kAutoCastModeOn = 1;
constexpr uint64_t kMaxOpsParallelNum = 20;
constexpr int32_t kHostAicpuModelType = 8;
constexpr int32_t kDeviceAicpuModelType = 1;
constexpr int32_t kCoreNumInfoType = 3;
constexpr int32_t kCoreFreqInfoType = 4;
constexpr int32_t kDeviceAicpuFreq = 2000;
constexpr double kLossRatio = 1.2;
enum HostAicpuRunMode {
  kAicpuRunBalancedMode = 1,
  kAicpuRunPreferredMode,
  kAicpuRunDeviceMode,
  kAicpuRunHostMode,
  kInvalidRunMode
};
}

namespace aicpu {
class Optimizer;
using OptimizerPtr = std::shared_ptr<Optimizer>;

class AicpuGraphOptimizer : public ge::GraphOptimizer {
 public:
  /**
   * Contructor
   */
  explicit AicpuGraphOptimizer(const std::string &engine_name)
    : engine_name_(engine_name),
      auto_cast_mode_(kAutoCastModeOff),
      ops_run_mode_(kAicpuRunDeviceMode) {}

  /**
   * Destructor
   */
  virtual ~AicpuGraphOptimizer() = default;

  /**
   * Initialize graph optimizer
   * @param options Initial options
   * @return status whether this operation success
   */
  ge::Status Initialize(
      const std::map<std::string, std::string> &options,
      ge::OptimizeUtility *const optimize_utility) override;

  /**
   * Close graph optimizer
   * @param void
   * @return status whether this operation success
   */
  ge::Status Finalize() override;

  /**
   * Optimize original graph, using in graph preparation stage
   * @param graph Computation graph
   * @return status whether this operation success
   */
  ge::Status OptimizeOriginalGraphJudgeInsert(ge::ComputeGraph &graph) override;

  /**
   * Optimize original graph, using in graph preparation stage
   * @param graph Computation graph
   * @return status whether this operation success
   */
  ge::Status OptimizeOriginalGraph(ge::ComputeGraph &graph) override;

  /**
   * Get host aicpu ops run mode
   * @param void
   */
  void GetHostAicpuOpsRunMode(void);

  /**
   * calculte host and device cpu computing ratio
   * @param void
   */
  void CalAicpuComputingRatio(void);

  /**
   * Select aicpu subgraph executor engine
   * @param graph Computation graph
   * @param run_mode Ops run mode
   * @param all_op_info Store op information
   * @param executor_engine Executor engine name
   */
  void SelectExecutorEngine(ge::ComputeGraph &graph, uint32_t run_mode,
                            std::string &executor_engine);
  /**
   * Optimize fused graph
   * @param graph Computation graph
   * @return status whether this operation success
   */
  ge::Status OptimizeFusedGraph(ge::ComputeGraph &graph) override;

  /**
   * Optimize whole graph
   * @param graph Computation graph
   * @return status whether this operation success
   */
  ge::Status OptimizeWholeGraph(ge::ComputeGraph &graph) override {
    return ge::SUCCESS;
  }

  /**
   * Get attribute of graph optimizer
   * @param attrs Graph optimizer attributes
   * @return status whether this operation success
   */
  ge::Status GetAttributes(ge::GraphOptimizerAttribute &attrs) const override;
  
  ge::Status GetOpsParallelRule();

  void SetAicpuAsyncOpTimeout(const ge::OpDescPtr &op_desc_ptr, std::string &op_type);

  void GetGetOpsParallelOoLevel();

  protected:
  // Read json file in specified path
  bool ReadOpsParallelRuleFromJsonFile();
  // ops parallel rule json serialized object
  nlohmann::json ops_parallel_rule_json_file_;
  // store ops name support paralle
  std::vector<string> ops_parallel_rule_infos_;
 private:
  // Copy prohibit
  AicpuGraphOptimizer(const AicpuGraphOptimizer &) = delete;
  // Copy prohibit
  AicpuGraphOptimizer &operator=(const AicpuGraphOptimizer &) = delete;
  // Move prohibit
  AicpuGraphOptimizer(AicpuGraphOptimizer &&) = delete;
  // Move prohibit
  AicpuGraphOptimizer &operator=(AicpuGraphOptimizer &&) = delete;

  /**
   * Check if graph is empty
   * @param graph Computation graph
   * @return bool if graph is empty
   */
  bool IsEmptyGraph(const ge::ComputeGraph &graph) const;

  /**
   * Get op info
   * @param all_op_info store op information
   * @return status whether this operation success
   */
  ge::Status GetOpsInfo(std::map<std::string, aicpu::OpFullInfo> &all_op_info);

  ge::Status AddAicpuSupportedNodeAttr(ge::ComputeGraph &graph);

  bool NodeExistStringOutput(const ge::NodePtr &node) const;

  bool IsSetMaxSize(const ge::NodePtr &node) const;

  ge::Status AddDtStringUnknownAttr(ge::ComputeGraph &graph) const;

  ge::Status SetInputDtStringNodeAttr(const ge::NodePtr &node) const;

  ge::Status SetOutputDtStringNodeAttr(const ge::NodePtr &node) const;

  ge::Status AddTilingModeAttr(const ge::OpDescPtr &op_desc_ptr, const std::string &op_type) const;

  ge::Status FillOpsParallelRuleInfos(RuleInfoDesc &ops_parallel_info);

  ge::Status GetOpsParallelInfo(std::unordered_set<string> &ops_parallel_info) const;

  ge::Status SetStreamLabelForOpsParallel(ge::ComputeGraph &graph) const;

  ge::Status SetStreamLabel(const ge::NodePtr &node, const std::string &label) const;

 private:
  std::string engine_name_;
  // optimizer map
  std::map<std::string, OptimizerPtr> optimizer_map_;
  std::map<std::string, std::string> cust_op_infos_;
  std::map<std::string, OpFullInfo> all_op_info_;
  std::string soc_version_;
  int auto_cast_mode_;
  uint32_t ops_run_mode_;
  double computing_power_ratio_ = 0.0;
  uint64_t host_aicpu_nodes_nums_ = 0;
  uint64_t device_aicpu_nodes_nums_ = 1;
  bool is_op_parallel_oo_enable_ = true;
};
}  // namespace aicpu

#endif  // AICPU_AICPU_GRAPH_OPTIMIZER_H_

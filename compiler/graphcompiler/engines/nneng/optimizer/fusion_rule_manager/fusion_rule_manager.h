/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_FUSION_RULE_MANAGER_FUSION_RULE_MANAGER_H_
#define FUSION_ENGINE_OPTIMIZER_FUSION_RULE_MANAGER_FUSION_RULE_MANAGER_H_

#include <memory>
#include <string>
#include <vector>
#include "fusion_rule_manager/fusion_rule_data/fusion_rule_pattern.h"
#include "fusion_rule_manager/fusion_rule_parser/fusion_rule_pattern_constructor.h"
#include "ops_kernel_store/fe_ops_kernel_info_store.h"

namespace fe {
struct FusionRuleFinder {
  std::string rule_name;

  explicit FusionRuleFinder(std::string name) : rule_name(std::move(name)) {}

  bool operator()(const vector<FusionRulePatternPtr>::value_type &rule_pattern_ptr) {
    return rule_pattern_ptr->GetRuleName() == rule_name;
  }
};

/** @brief implement the manage of fusion rules module.
*        Provide the following methods:
*        initializing the management of fusion rules,
*        finalizing the management of fusion rules,
*        and obtaining fusion rules based on rule types. */
class FusionRuleManager {
 public:
  explicit FusionRuleManager(FEOpsKernelInfoStorePtr fe_ops_kernel_info_store_ptr);

  virtual ~FusionRuleManager();

  /*
   * obtain fusion rules from jsons
   * sort fusion rules based on the number of nodes
   */
  Status Initialize(const std::string &engine_name);

  Status Finalize();

  /*
   * obtain fusion rules based on rule types
   * param[in] RuleType ruletype, which is defined by the users
   * param[out] vector<FusionRulePattern> &out_fusion_rules, which is get from the
   *            initialize func
   * return Status
   */
  Status GetFusionRulesByRuleType(RuleType rule_type, vector<FusionRulePatternPtr> &out_fusion_rules) const;

  Status RunGraphFusionRuleByType(ge::ComputeGraph &graph, RuleType rule_type, const std::string &rule_name);

 private:
  FusionRuleManager(const FusionRuleManager &) = delete;

  FusionRuleManager &operator=(const FusionRuleManager &) = delete;

  Status InitGraphRules(const std::string &engine_name);
  /*
   * Parse and load each fusion rule from json file to fusion_rule_patterns's
   * element
   */
  static Status LoadFusionRule(const std::string &file_path, std::vector<FusionRulePatternPtr> &fusion_rule_patterns,
                               FEOpsKernelInfoStorePtr fe_ops_kernel_info_store_ptr);

  /*
   * Try to open json file, and split whole file to single fusion rules
   */
  static Status OpenJsonFileToItems(const std::string &file_path,
                                    std::vector<nlohmann::json> &fusion_rule_json_objects);

  Status MatchAndReplaceByRules(ge::ComputeGraph &graph, const std::string &rule_name,
                                const vector<FusionRulePatternPtr>::iterator &rule_pattern_ptr_iter);
  /* Store op info */
  FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr_;

  bool init_flag_;
  /* Save graph rules loaded from json */
  vector<FusionRulePatternPtr> graph_rule_vector_;
  /* Save custom rules loaded from json */
  vector<FusionRulePatternPtr> custom_rule_vector_;
};
using FusionRuleManagerPtr = std::shared_ptr<FusionRuleManager>;
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_FUSION_RULE_MANAGER_FUSION_RULE_MANAGER_H_

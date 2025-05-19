/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/

#ifndef AUTOFUSE_REUSE_GROUP_UTILS_H
#define AUTOFUSE_REUSE_GROUP_UTILS_H

#include "base/model_info.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
namespace att {
class ReuseGroupUtils {
 public:
  ReuseGroupUtils() = default;
  ~ReuseGroupUtils() = default;
  static bool IsGroupGraphsEquivalent(const std::vector<ge::AscGraph> &graphs_to,
                                      const std::vector<ge::AscGraph> &graphs_from,
                                      ReuseScheduleGroupInfo &group_info_to,
                                      ReuseScheduleGroupInfo &group_info_from);
  static ge::Status InitReuseScheduleGroup(const size_t result_id, const size_t group_id,
                                           TilingModelInfo &group_tiling_model_info);
  static ge::Status MergeAllReusableGroups(const std::vector<std::vector<std::vector<ge::AscGraph>>> &all_graphs_lists,
                                           std::map<size_t, ParsedScheduleResult> &all_model_infos);

 private:
  static ge::Status MergeEqualReusableGroups(
      const ReuseScheduleGroupPtr &group_from, const ReuseScheduleGroupPtr &group_to,
      const std::vector<std::vector<std::vector<ge::AscGraph>>> &all_graphs_lists,
      std::map<size_t, ParsedScheduleResult> &all_model_infos);
};
}
#endif  // AUTOFUSE_REUSE_GROUP_UTILS_H

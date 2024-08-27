/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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

#ifndef ATT_CXX_ATT_GEN_MODEL_INFO_AXES_TILING_GEN_AXES_TILING_DATA_MANAGER_H_
#define ATT_CXX_ATT_GEN_MODEL_INFO_AXES_TILING_GEN_AXES_TILING_DATA_MANAGER_H_

#include <unordered_map>
#include <utility>
#include <vector>
#include "parser/tuning_space.h"
#include "base_expr.h"
#include "log.h"
#include "error_code.h"
#include "base_types.h"

namespace att {
class AxesTilingDataManager {
 public:
  static AxesTilingDataManager &Instance() {
    static AxesTilingDataManager axes_tiling_data_manager;
    return axes_tiling_data_manager;
  }
  // gen model info
  Status GenAxesTilingData(const TuningSpacePtr &tuning_space, const uint32_t tiling_key);
  // gen code(tiling data name, commit)
  std::vector<std::pair<std::string, std::string>> GetAxesTilingDataNames(const uint32_t tiling_key) const;
  std::vector<std::string> GetAxesTilingFuncImpl(const uint32_t tiling_key) const;
  std::string GetAxesTilingFuncInvoke(const uint32_t tiling_key) const;

 private:
  AxesTilingDataManager() = default;
  AxesTilingDataManager(const AxesTilingDataManager &) = delete;
  AxesTilingDataManager &operator=(const AxesTilingDataManager &) = delete;
  ~AxesTilingDataManager() = default;

  // 添加轴size对齐表达式
  Status AddAxesAlignedSize(const std::vector<SubAxisPtr> &sub_axes);
  // 添加轴的tail_size和loop_num表达式
  Status AddAxesTailSizeAndLoopNum(const std::vector<SubAxisPtr> &sub_axes);
  // 添加尾块的tail_size和尾块的loop_num表达式
  Status AddSplitOuterAxisTailArgs(const std::vector<SubAxisPtr> &sub_axes);

  Status SetAxisArgExpr(const std::string &axis_name, const AxisTilingData &axis_tiling_data);
  std::pair<std::string, std::string> GetAxisTilingData(const string &axis_name,
                                                        const AxisTilingDataType arg_type) const;
  std::vector<AxisTilingData> GetAxisTilingData(const uint32_t tiling_key, const std::string &axis_name) const;
  void MakeSureParentAxesFirst(const TuningSpacePtr &tuning_space, const uint32_t tiling_key);
  // depend on MakeSureParentAxesFirst, get ordered(parent->child) tiling data names
  std::vector<std::string> GetOrderedAxesNames(const uint32_t tiling_key) const;
  std::vector<std::pair<std::string, std::string>> GetTilingFunc(const uint32_t tiling_key) const;
  uint32_t cur_tiling_key_ = 0U;
  // key1: tiling_key
  // key2: axis_name
  // value: [AxisTilingData(AXIS_LOOP_NUM, s0t_loop_num, Ceil(s0T / s0t), AxisTilingData(AXIS_TAIL_SIZE, s0T % s0t)...]
  std::unordered_map<uint32_t, std::unordered_map<std::string, std::vector<AxisTilingData>>>
      graphs_axes_tiling_data_map_;
  // key1: tiling_key
  // value: axis_names
  std::unordered_map<uint32_t, std::vector<std::string>> graphs_ordered_axes_names_;
};
}  // namespace att

#endif  // ATT_CXX_ATT_GEN_MODEL_INFO_AXES_TILING_GEN_AXES_TILING_DATA_MANAGER_H_

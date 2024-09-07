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

#ifndef ATT_CXX_ATT_GEN_MODEL_INFO_TILING_DATA_GEN_TILING_DATA_MANAGER_H_
#define ATT_CXX_ATT_GEN_MODEL_INFO_TILING_DATA_GEN_TILING_DATA_MANAGER_H_

#include <unordered_map>
#include <utility>
#include <vector>
#include "parser/tuning_space.h"
#include "base_expr.h"
#include "log.h"
#include "error_code.h"
#include "base_types.h"

namespace att {
class TilingDataGenBase {
 public:
  TilingDataGenBase() = default;
  ~TilingDataGenBase() = default;
  virtual Status Init(const TuningSpacePtr &tuning_space) = 0;
  virtual std::vector<std::pair<std::string, std::string>> GetTilingDataWithAnnotation() const = 0;
  virtual std::vector<std::string> GetTilingFuncImpl(const uint32_t tiling_key, const std::string &tiling_type) const = 0;
  virtual std::string GetTilingFuncInvoke(const uint32_t tiling_key) const = 0;
};

class AxesTilingDataGen : public TilingDataGenBase {
  friend class GeneralTilingDataGen;
 public:
  AxesTilingDataGen() = default;
  ~AxesTilingDataGen() = default;
  // gen model info
  Status Init(const TuningSpacePtr &tuning_space) override;
  bool IsInitialized() const {
    return is_initialized_;
  }
  // gen code
  std::vector<std::pair<std::string, std::string>> GetTilingDataWithAnnotation() const override;
  std::vector<std::string> GetTilingFuncImpl(const uint32_t tiling_key, const std::string &tiling_type) const override;
  std::string GetTilingFuncInvoke(const uint32_t tiling_key) const override;

 private:
  // 添加轴size对齐表达式
  Status AddAxesAlignedSize(const std::vector<SubAxisPtr> &sub_axes);
  // 添加轴的tail_size和loop_num表达式
  Status AddAxesTailSizeAndLoopNum(const std::vector<SubAxisPtr> &sub_axes);
  // 添加尾块的tail_size和尾块的loop_num表达式
  Status AddSplitOuterAxisTailArgs(const std::vector<SubAxisPtr> &sub_axes);
  Status SetAxisArgExpr(const std::string &axis_name, const AxisTilingData &axis_tiling_data);
  std::vector<AxisTilingData> GetAxisTilingData(const std::string &axis_name) const;
  std::pair<std::string, std::string> GetAxisTilingData(const std::string &axis_name,
                                                        const TilingDataType arg_type) const;
  void MakeSureParentAxesFirst(const TuningSpacePtr &tuning_space);
  std::vector<std::pair<std::string, std::string>> GetAxesTilingDataWithExpr() const;

  // key: axis_name
  // value: [AxisTilingData(AXIS_LOOP_NUM, s0t_loop_num, Ceil(s0T / s0t), AxisTilingData(AXIS_TAIL_SIZE, s0T % s0t)...]
  std::unordered_map<std::string, std::vector<AxisTilingData>> axes_tiling_data_map_{};
  // depend on MakeSureParentAxesFirst, get ordered(parent->child) tiling data names
  std::vector<std::string> ordered_axes_names_;
  bool is_initialized_{false};
};

class GeneralTilingDataGen : public TilingDataGenBase {
 public:
  explicit GeneralTilingDataGen(const std::shared_ptr<AxesTilingDataGen> &axes_tiling_data_gen)
      : axes_tiling_data_gen_(axes_tiling_data_gen){};
  ~GeneralTilingDataGen() = default;
  Status Init(const TuningSpacePtr &tuning_space) override;
  std::vector<std::pair<std::string, std::string>> GetTilingDataWithAnnotation() const override;
  std::vector<std::string> GetTilingFuncImpl(const uint32_t tiling_key, const std::string &tiling_type) const override;
  std::string GetTilingFuncInvoke(const uint32_t tiling_key) const override;
 private:
  Status AddUsedCoreNum(const std::vector<SubAxisPtr> &sub_axes);
  void SetGeneralTilingData(const TilingDataType tiling_data_type, const std::string &tiling_data_name,
                            const std::string &tiling_data_expr);

  // key: tiling_data_type
  // value: {tiling_data_name, tiling data expr}
  std::unordered_map<TilingDataType, std::pair<std::string, std::string>> tiling_data_map_{};
  const std::shared_ptr<const AxesTilingDataGen> axes_tiling_data_gen_;
};

using TilingDataGenPtr = std::shared_ptr<TilingDataGenBase>;
class TilingDataManager {
 public:
  static TilingDataManager &Instance() {
    static TilingDataManager axes_tiling_data_manager;
    return axes_tiling_data_manager;
  }
  // gen model info
  Status GenTilingData(const TuningSpacePtr &tuning_space, const uint32_t tiling_key, bool block_dim_only = false);
  // gen code
  std::vector<std::pair<std::string, std::string>> GetTilingDataWithAnnotation(const uint32_t tiling_key) const;
  std::vector<std::string> GetTilingFuncImpl(const uint32_t tiling_key, const std::string &tiling_type) const;
  std::string GetTilingFuncInvoke(const uint32_t tiling_key) const;
  std::string GetGeneralPostTilingFuncInvoke(const uint32_t tiling_key) const;
  std::vector<std::string> GetGeneralPostTilingFuncImpl(const uint32_t tiling_key,
                                                        const std::string &tiling_type) const;
  std::vector<std::pair<std::string, std::string>> GetGeneralPostAnnotation(const uint32_t tiling_key) const;

 private:
  TilingDataManager() = default;
  TilingDataManager(const TilingDataManager &) = delete;
  TilingDataManager &operator=(const TilingDataManager &) = delete;
  ~TilingDataManager() = default;
  std::vector<TilingDataGenPtr> GetTilingDataGens(const uint32_t tiling_key) const;

  // key: tiling_key
  std::unordered_map<uint32_t, std::vector<TilingDataGenPtr>> graphs_tiling_data_gens_;
  std::unordered_map<uint32_t, TilingDataGenPtr> block_dim_data_gens_;
};
}  // namespace att

#endif  // ATT_CXX_ATT_GEN_MODEL_INFO_AXES_TILING_GEN_TILING_DATA_MANAGER_H_

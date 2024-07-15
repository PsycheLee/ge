/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_BUILD_GRAPH_COMPILE_SUMMARY_IMPL_H
#define GE_GRAPH_BUILD_GRAPH_COMPILE_SUMMARY_IMPL_H

#include <vector>
#include <memory>
#include "common/model/ge_model.h"
#include "external/ge/ge_api_types.h"
#include "common/model/ge_root_model.h"
#include "external/ge/ge_graph_compile_summary.h"
#include "common/memory/feature_memory_impl.h"

namespace ge {
enum class ModelIORole : int32_t {
  KInput = 0,
  KOutput = 1,
  KEnd = 2
};

class CompiledGraphSummary::Builder {
 public:
  Builder() = default;
  ~Builder() = default;
  static CompiledGraphSummaryPtr Build(const GeModelPtr &ge_model, const GeRootModelPtr &ge_root_model);
};

class CompiledGraphSummary::SummaryData {
 public:
  SummaryData() = default;
  ~SummaryData() = default;
  bool IsStatic() const { return is_static_; }
  bool IsFeatureMemoryBaseRefreshable() const { return is_feature_mem_refreshable_; }
  size_t GetConstMemorySize() const { return const_mem_size_; }
  size_t GetFeatureMemorySize() const { return feature_mem_size_; }
  size_t GetFixedFeatureMemorySize() const { return fixed_feature_mem_size_; }
  std::vector<FeatureMemoryPtr> GetAllFeatureMemoryTypeSize() const;
  size_t GetRefreshableFeatureMemorySize() const { return refreshable_feature_mem_size_; }
  size_t GetStreamNum() const { return stream_num_; }
  size_t GetEventNum() const { return event_num_; }
  std::vector<ge::Shape> GetOutputShapes() { return netoutput_shapes_; }
  std::vector<ge::DataType> GetOutputDtypes() { return netoutput_dtypes_;}
  std::vector<std::pair<uint32_t, uint32_t>> GetIOIndexesWithSameAddr() const { return io_indexes_with_same_addr_; }
  const std::map<std::string, std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>>>
      &GetDistributedRefDataDeployment() const {
    return refdata_device_to_dim_slices_;
  }

 private:
  friend class CompiledGraphSummary::Builder;

  Status SetConstMemorySize(const GeModelPtr &ge_model);
  Status SetFeatureMemorySize(const GeModelPtr &ge_model);
  Status SetFixedFeatureMemorySize(const GeModelPtr &ge_model, const GeRootModelPtr &ge_root_model);
  Status SetRefreshablFeatureMemorySize(const GeModelPtr &ge_model);
  Status SetFeatureMemoryBaseRefreshable(const GeModelPtr &ge_model);
  Status SetStreamNum(const GeModelPtr &ge_model);
  Status SetEventNum(const GeModelPtr &ge_model);
  Status SetOutputTensorInfo(const GeModelPtr &ge_model);
  Status ConstructIoOffsetToRoleToIndex(const ComputeGraphPtr &compute_graph,
    std::map<int64_t, map<int32_t, std::vector<uint32_t>>> &io_offset_to_role_to_index) const;
  Status SetIOIndexesWithSameAddr(const GeModelPtr &ge_model);
  Status SetDistributedRefDataTensorSize(const GeModelPtr &ge_model);

  bool is_static_{false};
  bool is_feature_mem_refreshable_{false};
  size_t const_mem_size_{0UL};
  size_t feature_mem_size_{0UL};
  size_t fixed_feature_mem_size_{0UL};
  size_t refreshable_feature_mem_size_{0UL};
  /*
   * fixed_feature_mem_size_也会保存在feature_memory_,
   * 暂时不包含feature_mem_size_/refreshable_feature_mem_size_, 根据需要可扩展
   */
  std::vector<FeatureMemoryPtr> feature_memory_;
  size_t stream_num_{0UL};
  size_t event_num_{0UL};
  std::vector<ge::Shape> netoutput_shapes_;
  std::vector<ge::DataType> netoutput_dtypes_;
  std::vector<std::pair<uint32_t, uint32_t>> io_indexes_with_same_addr_;
  std::map<std::string, std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>>> refdata_device_to_dim_slices_;
};
}  // namespace ge

#endif  // GE_GRAPH_BUILD_GRAPH_COMPILE_SUMMARY_IMPL_H

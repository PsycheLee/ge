/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_HCOM_GROUP_ALLOCATOR_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_HCOM_GROUP_ALLOCATOR_H_

#include <atomic>
#include <vector>
#include "graph/parallelism/tensor_parallel_attrs.h"

namespace ge {
namespace tp {
class HcomGroupAllocator {
 public:
  std::string GetOrCreateHcomGroup(const std::vector<DeviceIndex> &device_indices,
                                   const std::string &comm_key = "",
                                   bool order_sensitive = true);
  std::string AddGroup(std::string group_name, const std::vector<DeviceIndex> &device_indexes);
  std::map<std::string, std::vector<DeviceIndex>> GetGroups() const;

  void AddUsedGroup(const std::string &group_name);

  void SetGroupIndex(int64_t group_index) {
    group_index_ = group_index;
  }

  int64_t GetGroupIndex() {
    return group_index_;
  }

 private:
  class HcomGroup {
   public:
    explicit HcomGroup(std::vector<DeviceIndex> device_indices,
                       std::string comm_key = "",
                       bool order_sensitive = true);

    const std::string &GetCommKey() const;

    const std::vector<DeviceIndex> &GetDeviceIndices() const {
      return device_indices_;
    }

    bool IsOrderSensitive() const {
      return order_sensitive_;
    }

   private:
    std::vector<DeviceIndex> device_indices_;
    std::string comm_key_;
    bool order_sensitive_;
  };

  static std::string GetKey(const HcomGroup &group);

  int64_t group_index_;
  std::map<std::string, std::string> key_to_group_name_;
  std::map<std::string, HcomGroup> comm_groups_;
  std::set<std::string> used_groups_;
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_HCOM_GROUP_ALLOCATOR_H_

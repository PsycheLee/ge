/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/hcom_group_allocator.h"
#include <algorithm>
#include <sstream>
#include "framework/common/util.h"
#include "framework/common/debug/ge_log.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
HcomGroupAllocator::HcomGroup::HcomGroup(std::vector<DeviceIndex> device_indices,
                                         std::string comm_key,
                                         bool order_sensitive)
    : device_indices_(std::move(device_indices)),
      comm_key_(std::move(comm_key)),
      order_sensitive_(order_sensitive) {}

const std::string &HcomGroupAllocator::HcomGroup::GetCommKey() const {
  return comm_key_;
}

std::string HcomGroupAllocator::GetOrCreateHcomGroup(const std::vector<DeviceIndex> &device_indices,
                                                     const std::string &comm_key,
                                                     bool order_sensitive) {
  HcomGroup comm_group(device_indices, comm_key, order_sensitive);
  const auto &key = GetKey(comm_group);
  auto &group_name = key_to_group_name_[key];
  if (!group_name.empty()) {
    GELOGD("reuse group name: %s, device_list = %s",
           group_name.c_str(),
           TensorParallelUtils::DeviceListToString(device_indices).c_str());
    return group_name;
  }
  group_name = "tp_comm_group_" + std::to_string(group_index_++);
  (void) comm_groups_.emplace(group_name, comm_group);
  GELOGD("group name added: %s, device_list = %s",
         group_name.c_str(),
         TensorParallelUtils::DeviceListToString(device_indices).c_str());
  return group_name;
}

std::string HcomGroupAllocator::AddGroup(std::string group_name, const std::vector<DeviceIndex> &device_indexes) {
  HcomGroup comm_group(device_indexes);
  (void) comm_groups_.emplace(group_name, comm_group);
  GELOGD("group_name added: %s, device_list = %s",
         group_name.c_str(),
         TensorParallelUtils::DeviceListToString(device_indexes).c_str());
  return group_name;
}

std::map<std::string, std::vector<DeviceIndex>> HcomGroupAllocator::GetGroups() const {
  std::map<std::string, std::vector<DeviceIndex>> result;
  for (const auto &group_name_and_group : comm_groups_) {
    if (used_groups_.count(group_name_and_group.first) > 0U) {
      const auto &device_list = group_name_and_group.second.GetDeviceIndices();
      result.emplace(group_name_and_group.first, device_list);
    }
  }
  return result;
}

std::string HcomGroupAllocator::GetKey(const HcomGroupAllocator::HcomGroup &group) {
  const auto &device_list = group.GetDeviceIndices();
  std::stringstream ss;
  ss << group.GetCommKey();
  for (const auto &device_index : device_list) {
    ss << '_' << TensorParallelUtils::ShortKey(device_index);
  }
  return ss.str();
}

void HcomGroupAllocator::AddUsedGroup(const string &group_name) {
  used_groups_.emplace(group_name);
}
}  // namespace tp
}  // namespace ge

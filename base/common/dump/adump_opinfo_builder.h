/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_COMMON_DUMP_ADUMP_OPINFO_BUILDER_H_
#define GE_COMMON_DUMP_ADUMP_OPINFO_BUILDER_H_

#include <string>
#include <vector>

#include "adump_api.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
class AdumpOpInfoBuilder {
 public:
  explicit AdumpOpInfoBuilder(const std::string &op_name, const std::string &op_type, bool is_dynamic) {
    info_.opName = op_name;
    info_.opType = op_type;
    info_.agingFlag = is_dynamic;
  }

  ~AdumpOpInfoBuilder() = default;

  AdumpOpInfoBuilder &Task(uint32_t device_id, uint32_t stream_id, uint32_t task_id, uint32_t context_id = UINT32_MAX) {
    info_.deviceId = device_id;
    info_.streamId = stream_id;
    info_.taskId = task_id;
    info_.contextId = context_id;
    return *this;
  }

  AdumpOpInfoBuilder &TersorInfo(std::vector<Adx::TensorInfo> &infos) {
    for (auto &iter : infos) {
      info_.tensorInfos.emplace_back(iter);
    }
    return *this;
  }

  AdumpOpInfoBuilder &AdditionInfo(const std::string &key, const std::string &value) {
    info_.additionalInfo[key] = value;
    return *this;
  }

  AdumpOpInfoBuilder &DeviceInfo(const std::string &name, void *addr, uint64_t length) {
    Adx::DeviceInfo device_info;
    device_info.name = name;
    device_info.addr = addr;
    device_info.length = length;
    info_.deviceInfos.emplace_back(device_info);
    return *this;
  }

  const Adx::OperatorInfo &Build() const {
    return info_;
  }

  void DebugLogString() {
    if (!IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)) {
      return;
    }
    GELOGD("Log op info: %s, opType: %s", info_.opName.c_str(), info_.opType.c_str());
    GELOGD("agingFlag: %s, taskId: %u, streamId:%u, deviceId:%u, contextId:%u", info_.agingFlag ? "true" : "false",
           info_.taskId, info_.streamId, info_.deviceId, info_.contextId);

    for (auto &iter : info_.deviceInfos) {
      GELOGD("deviceInfo: name: %s, addr: %p, length: %lu", iter.name.c_str(), iter.addr, iter.length);
    }

    for (auto &iter : info_.additionalInfo) {
      GELOGD("additionalInfo: %s, value: %s", iter.first.c_str(), iter.second.c_str());
    }

    for (auto &iter : info_.tensorInfos) {
      GELOGD("tensorInfo: TensorType: %d, AddressType: %d, argsOffSet: %u, addr: %p", iter.type, iter.addrType,
             iter.argsOffSet, iter.tensor->GetAddr());
    }

    GELOGD("Log op info ok.");
  }

 private:
  Adx::OperatorInfo info_;
};
}  // namespace ge
#endif
/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 * Description:
 */

#ifndef ASCEND_UDF_TEST_HELPER_H
#define ASCEND_UDF_TEST_HELPER_H
#include <vector>
#include "common/common_define.h"

namespace FlowFunc {
class UdfTestHelper {
 public:
  static QueueDevInfo CreateQueueDevInfo(uint32_t qid, int32_t device_type = Common::kDeviceTypeCpu,
                                         int32_t device_id = 0, bool is_proxy_queue = false, uint32_t logic_qid = 0U) {
    return QueueDevInfo{qid, device_type, device_id, device_id, logic_qid, is_proxy_queue};
  }

  static std::vector<QueueDevInfo> CreateQueueDevInfos(const std::vector<uint32_t> &qids,
                                                       int32_t device_type = Common::kDeviceTypeCpu,
                                                       int32_t device_id = 0, bool is_proxy_queue = false,
                                                       const std::vector<uint32_t> &logic_qids = {}) {
    std::vector<QueueDevInfo> queue_dev_infos;
    queue_dev_infos.reserve(qids.size());
    int32_t index = 0;
    for (const uint32_t qid : qids) {
      if (logic_qids.empty()) {
        queue_dev_infos.emplace_back(CreateQueueDevInfo(qid, device_type, device_id, is_proxy_queue));
      } else {
        queue_dev_infos.emplace_back(
            CreateQueueDevInfo(qid, device_type, device_id, is_proxy_queue, logic_qids[index]));
      }
      index++;
    }
    return queue_dev_infos;
  }
};
}  // namespace FlowFunc
#endif  // ASCEND_UDF_TEST_HELPER_H

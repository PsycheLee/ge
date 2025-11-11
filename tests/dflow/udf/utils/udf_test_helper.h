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
    static QueueDevInfo CreateQueueDevInfo(uint32_t qid, int32_t deviceType = Common::kDeviceTypeCpu,
        int32_t deviceId = 0, bool isProxyQueue = false, uint32_t logicQid = 0U)
    {
        return QueueDevInfo{qid, deviceType, deviceId, deviceId, logicQid, isProxyQueue};
    }

    static std::vector<QueueDevInfo> CreateQueueDevInfos(const std::vector<uint32_t> &qids,
        int32_t deviceType = Common::kDeviceTypeCpu,
        int32_t deviceId = 0, bool isProxyQueue = false, const std::vector<uint32_t> &logicQids = {})
    {
        std::vector<QueueDevInfo> queueDevInfos;
        queueDevInfos.reserve(qids.size());
        int32_t index = 0;
        for (const uint32_t qid : qids) {
            if (logicQids.empty()) {
                queueDevInfos.emplace_back(CreateQueueDevInfo(qid, deviceType, deviceId, isProxyQueue));
            } else {
                queueDevInfos.emplace_back(CreateQueueDevInfo(qid, deviceType, deviceId, isProxyQueue, logicQids[index]));
            }
            index++;
        }
        return queueDevInfos;
    }
};
}
#endif // ASCEND_UDF_TEST_HELPER_H

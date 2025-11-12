/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "flow_func/meta_flow_func.h"
#include "flow_func/flow_func_log.h"

namespace FlowFunc {
class FlowFuncExchangeQueues : public MetaFlowFunc {
public:
    FlowFuncExchangeQueues() = default;

    ~FlowFuncExchangeQueues() override = default;

    int32_t Init() override
    {
        auto getRet = context_->GetAttr("in_to_out_idx_list", inputToOutputIdxList);
        if (getRet != FLOW_FUNC_SUCCESS) {
            return getRet;
        }
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc(const std::vector<std::shared_ptr<FlowMsg>> &inputTensors) override
    {
        size_t queueNum = inputTensors.size();
        if (inputToOutputIdxList.size() != queueNum) {
            FLOW_FUNC_LOG_ERROR("inputToOutputIdxList size=%zu is not same as input tensor size=%zu.",
                inputToOutputIdxList.size(), queueNum);
            return FLOW_FUNC_ERR_PARAM_INVALID;
        }
        for (size_t i = 0; i < queueNum; ++i) {
            auto ret = context_->SetOutput(inputToOutputIdxList[i], inputTensors[i]);
            if (ret != FLOW_FUNC_SUCCESS) {
                FLOW_FUNC_LOG_ERROR("set output failed, input idx=%zu, output idx=%ld.", i, inputToOutputIdxList[i]);
                return ret;
            }
        }
        return FLOW_FUNC_SUCCESS;
    }

private:
    std::vector<int64_t> inputToOutputIdxList;
};

REGISTER_FLOW_FUNC("UdfExchangeQueues", FlowFuncExchangeQueues);
}

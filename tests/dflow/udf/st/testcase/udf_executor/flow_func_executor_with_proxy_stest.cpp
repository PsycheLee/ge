/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include <condition_variable>
#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "common/scope_guard.h"
#include "config/global_config.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "config/global_config.h"


namespace FlowFunc {
class FlowFuncExecutorWithProxySTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        ClearStubEschedEvents();
        CreateModelDir();
        reqQueueId = CreateQueue();
        rspQueueId = CreateQueue();
        GlobalConfig::Instance().SetMessageQueueIds(reqQueueId, rspQueueId);
    }

    virtual void TearDown()
    {
        DeleteModelDir();
        for (auto qid:recordQueueIds) {
            DestroyQueue(qid);
        }
        recordQueueIds.clear();
        DestroyQueue(reqQueueId);
        DestroyQueue(rspQueueId);
        GlobalMockObject::verify();
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
    }

    std::string CreateOnlyOneBatchModel(uint32_t &inputQid, uint32_t &outputQid,
        const std::map<std::string, std::string> &attrs = {})
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "FlowFuncSt", __FILE__, {});
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        ff::udf::AttrValue value;
        value.set_type((uint32_t)TensorDataType::DT_INT64);
        protoAttrs->insert({"out_type", value});
        ff::udf::AttrValue reInitAttr;
        reInitAttr.set_b(true);
        protoAttrs->insert({"need_re_init_attr", reInitAttr});
        ff::udf::AttrValue cpuNumvalue;
        cpuNumvalue.set_i(2);
        protoAttrs->insert({std::string("__cpu_num"), cpuNumvalue});
        auto protoPath = WriteProto(modelDef, "FlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        inputQid = CreateQueue();
        recordQueueIds.emplace_back(inputQid);
        outputQid = CreateQueue();
        recordQueueIds.emplace_back(outputQid);
        AddModelToBatchModel(batchLoadModelReq, protoPath, {inputQid}, {outputQid}, attrs, Common::kDeviceTypeNpu);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(FlowFuncExecutorWithProxySTest, basic_test)
{
    MOCKER(drvQueryProcessHostPid).stubs().will(repeat(DRV_ERROR_NO_PROCESS, 10)).then(returnValue(DRV_ERROR_NONE));
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ScopeGuard executorGuard([&executor]() {
        executor.Stop();
        executor.WaitForStop();
        executor.Destroy();
    });

    std::vector<int64_t> shape = {1, 2, 3, 4};
    float floatValue = 123.1;
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);
    void *outMbufPtr = nullptr;
    constexpr uint32_t maxWaitSecond = 120;
    uint32_t waitSecond = 0;
    while (waitSecond < maxWaitSecond) {
        auto drvRet = halQueueDeQueue(0, outputQid, &outMbufPtr);
        if (drvRet == DRV_ERROR_NONE) {
            break;
        } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            sleep(1);
            waitSecond++;
            continue;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
    ASSERT_NE(outMbufPtr, nullptr) << "waitSecond=" << waitSecond;
    Mbuf *outMbuf = (Mbuf *)outMbufPtr;
    std::vector<int64_t> expectOutput(CalcElementCnt(shape) ,(int64_t)floatValue);
    CheckMbufData(outMbuf, shape, TensorDataType::DT_INT64, expectOutput.data(), expectOutput.size());
    halMbufFree(outMbuf);
}
}

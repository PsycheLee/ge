/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include <condition_variable>
#include "gtest/gtest.h"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "common/scope_guard.h"
#include "flow_func/logger/flow_func_logger_manager.h"
#include "flow_func/flow_func_manager.h"
#include "flow_func/flow_func_processor.h"
#define private public
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "mockcpp/mockcpp.hpp"
#undef private
#include "config/global_config.h"
#include "dlog_pub.h"
#include "toolchain/dump/udf_dump_manager.h"
#include "utils/udf_test_helper.h"

namespace FlowFunc {
namespace {
class DefaultFlowMsg : public FlowMsg {
    FlowFunc::MsgType GetMsgType() const override
    {
        return FlowFunc::MsgType::MSG_TYPE_TENSOR_DATA;
    }

    FlowFunc::Tensor *GetTensor() const override
    {
        return nullptr;
    }

    int32_t GetRetCode() const override
    {
        return 0;
    }

    void SetRetCode(int32_t retCode) override
    {
    }

    void SetStartTime(uint64_t startTime) override
    {
    }

    uint64_t GetStartTime() const override
    {
        return 0;
    }

    void SetEndTime(uint64_t endTime) override
    {
    }

    uint64_t GetEndTime() const override
    {
        return 0;
    }

    void SetFlowFlags(uint32_t flags) override
    {
    }

    uint32_t GetFlowFlags() const override
    {
        return 0;
    }

    void SetRouteLabel(uint32_t routeLabel) override
    {
    }
};

class DefaultMetaRunContext : public MetaRunContext {
public:
    std::shared_ptr<FlowMsg> AllocTensorMsg(const std::vector<int64_t> &shape, TensorDataType dataType) override
    {
        return std::shared_ptr<FlowMsg>(nullptr);
    }

    std::shared_ptr<FlowMsg> AllocEmptyDataMsg(MsgType msg_type) override
    {
        return std::shared_ptr<FlowMsg>(nullptr);
    }

    int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg) override
    {
        return 0;
    }

    int32_t RunFlowModel(const char *modelKey, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs,
        std::vector<std::shared_ptr<FlowMsg>> &outputMsgs, int32_t timeout) override
    {
        return 0;
    }

    int32_t GetUserData(void *data, size_t size, size_t offset = 0U) const override
    {
        return 0;
    }

    int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg, const OutOptions &options) override
    {
        return 0;
    }

    int32_t SetMultiOutputs(uint32_t outIdx, const std::vector<std::shared_ptr<FlowMsg>> &outMsgs,
        const OutOptions &options) override
    {
        return 0;
    }
};

class DefaultMetaParams : public MetaParams {
public:
    const char *GetName() const override
    {
        return nullptr;
    }

    std::shared_ptr<const AttrValue> GetAttr(const char *attrName) const override
    {
        return std::shared_ptr<const AttrValue>(nullptr);
    }

    size_t GetInputNum() const override
    {
        return 0;
    }

    size_t GetOutputNum() const override
    {
        return 0;
    }

    const char *GetWorkPath() const override
    {
        return nullptr;
    }

    int32_t GetRunningDeviceId() const override
    {
        return 0;
    }
};
}
class FlowFuncExecutorSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        ClearStubEschedEvents();
        CreateModelDir();
        reqQueueId = CreateQueue();
        rspQueueId = CreateQueue();
        statusQueueId = CreateQueue();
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
        DestroyQueue(statusQueueId);
        GlobalMockObject::verify();
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
    }

    std::string CreateOnlyOneBatchModel(uint32_t &inputQid, uint32_t &outputQid,
        const std::map<std::string, std::string> &attrs = {}, bool reshape = false,
        const std::vector<BufferConfigItem> &bufCfg = {})
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "FlowFuncSt", __FILE__, {});
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        ff::udf::AttrValue value;
        value.set_type((uint32_t)TensorDataType::DT_INT64);
        protoAttrs->insert({"out_type", value});
        ff::udf::AttrValue boolAttr;
        boolAttr.set_b(true);
        protoAttrs->insert({"need_re_init_attr", boolAttr});
        protoAttrs->insert({"_balance_scatter", boolAttr});
        if (reshape) {
            protoAttrs->insert({"_test_reshape", boolAttr});
        }
        ff::udf::AttrValue cpuNumvalue;
        cpuNumvalue.set_i(2);
        protoAttrs->insert({std::string("__cpu_num"), cpuNumvalue});
        for (auto &cfg : bufCfg) {
            auto cfgProto = udfDef->add_user_buf_cfg();
            cfgProto->set_total_size(cfg.total_size);
            cfgProto->set_blk_size(cfg.blk_size);
            cfgProto->set_max_buf_size(cfg.max_buf_size);
            cfgProto->set_page_type(cfg.page_type);
        }
        auto protoPath = WriteProto(modelDef, "FlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        inputQid = CreateQueue();
        recordQueueIds.emplace_back(inputQid);
        outputQid = CreateQueue();
        recordQueueIds.emplace_back(outputQid);
        AddModelToBatchModel(batchLoadModelReq, protoPath, {inputQid}, {outputQid}, attrs);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    std::string CreateModelWithDummyOutput(uint32_t &inputQid, uint32_t &outputQid,
        const std::map<std::string, std::string> &attrs = {})
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "FlowFuncStWithDummy", __FILE__, {});
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        ff::udf::AttrValue value;
        value.set_type((uint32_t)TensorDataType::DT_INT64);
        protoAttrs->insert({"out_type", value});
        ff::udf::AttrValue boolAttr;
        boolAttr.set_b(true);
        protoAttrs->insert({"need_re_init_attr", boolAttr});
        protoAttrs->insert({"_balance_gather", boolAttr});
        ff::udf::AttrValue cpuNumvalue;
        cpuNumvalue.set_i(2);
        protoAttrs->insert({std::string("__cpu_num"), cpuNumvalue});
        auto protoPath = WriteProto(modelDef, "FlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        inputQid = CreateQueue();
        recordQueueIds.emplace_back(inputQid);
        outputQid = CreateQueue();
        recordQueueIds.emplace_back(outputQid);
        AddModelToBatchModel(batchLoadModelReq, protoPath, {inputQid}, {outputQid, UINT32_MAX}, attrs);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    void SetQueueAttr(::ff::deployer::ExecutorRequest_QueueAttrs *queueAttr, uint32_t qid,
        int32_t deviceType = Common::kDeviceTypeCpu, int32_t deviceId = 0)
    {
        queueAttr->set_queue_id(qid);
        queueAttr->set_device_type(deviceType);
        queueAttr->set_device_id(deviceId);
    }

    ff::deployer::ExecutorRequest_ModelQueuesAttrs CreateModelQueues(bool linkModelOutToIn, int32_t deviceType)
    {
        ff::deployer::ExecutorRequest_ModelQueuesAttrs modelQueuesAttrs;
        auto inputQid1 = CreateQueue();
        auto inputQid2 = CreateQueue();
        auto outputQid1 = CreateQueue();
        auto outputQid2 = CreateQueue();
        recordQueueIds.emplace_back(inputQid1);
        recordQueueIds.emplace_back(inputQid2);
        recordQueueIds.emplace_back(outputQid1);
        recordQueueIds.emplace_back(outputQid2);
        if (linkModelOutToIn) {
            LinkQueueInTest(outputQid1, inputQid1);
            LinkQueueInTest(outputQid2, inputQid2);
        }

        for (auto inputQid : {inputQid1, inputQid2}) {
            auto inputQueueAttr = modelQueuesAttrs.add_input_queues_attrs();
            SetQueueAttr(inputQueueAttr, inputQid, deviceType);
        }

        for (auto outputQid : {outputQid1, outputQid2}) {
            auto outputQueueAttr = modelQueuesAttrs.add_output_queues_attrs();
            SetQueueAttr(outputQueueAttr, outputQid, deviceType);
        }
        return modelQueuesAttrs;
    }

    std::string CreateModelWithInvoke(std::vector<uint32_t> &inputQueues, std::vector<uint32_t> &outputQueues,
        const std::string &modelKey, const std::string &scope)
    {
        int32_t deviceType = Common::kDeviceTypeCpu;
        int64_t timeout = 1000;
        ff::udf::UdfModelDef modelDef;
        std::map<AscendString, ff::udf::AttrValue> attrMap;
        ff::udf::AttrValue timeoutAttr;
        timeoutAttr.set_i(timeout);
        attrMap["_TEST_ATTR_TIMEOUT"] = timeoutAttr;
        ff::udf::AttrValue invokeScopeAttr;
        invokeScopeAttr.set_s(scope);
        attrMap["_dflow_data_flow_scope"] = invokeScopeAttr;
        ff::udf::AttrValue visibleAttr2;
        visibleAttr2.mutable_array()->add_s("scope/model_key");
        attrMap["_dflow_data_flow_invoked_scopes"] = visibleAttr2;
        CreateUdfModel(modelDef, "ST_FlowFuncCallDataFlow", __FILE__, attrMap);

        auto protoPath = WriteProto(modelDef, "st_call_df.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;

        for (size_t idx = 0; idx < 1; ++idx) {
            auto inputQid = CreateQueue();
            auto outputQid = CreateQueue();
            inputQueues.emplace_back(inputQid);
            outputQueues.emplace_back(outputQid);
        }

        AddModelToBatchModel(batchLoadModelReq, protoPath, inputQueues, outputQueues, {}, deviceType);
        auto invoked_model_queues_attrs = batchLoadModelReq.mutable_models(0)->mutable_invoked_model_queues_attrs();
        (*invoked_model_queues_attrs)[modelKey] = CreateModelQueues(true, deviceType);

        return WriteProto(batchLoadModelReq, "invoked_model.pb");
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
    uint32_t statusQueueId;
};

TEST_F(FlowFuncExecutorSTest, basic_test)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(executor.cpu_num_, 3U);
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

TEST_F(FlowFuncExecutorSTest, basic_test_with_valid_buf_cfg)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    BufferConfigItem cfg0 = {2 * 1024 * 1024, 256, 8 * 1024, "normal"};
    BufferConfigItem cfg1 = {32 * 1024 * 1024, 8 * 1024, 8 * 1024 * 1024, "normal"};
    BufferConfigItem cfg2 = {2 * 1024 * 1024, 256, 8 * 1024, "huge"};
    BufferConfigItem cfg3 = {52 * 1024 * 1024, 8 * 1024, 50 * 1024 * 1024, "huge"};
    BufferConfigItem cfg4 = {66 * 1024 * 1024, 8 * 1024, 64 * 1024 * 1024, "huge"};
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs, false,
                                                         {cfg0, cfg1, cfg2, cfg3, cfg4});
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(executor.cpu_num_, 3U);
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

TEST_F(FlowFuncExecutorSTest, basic_test_with_tensor_list)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(executor.cpu_num_, 3U);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ScopeGuard executorGuard([&executor]() {
        executor.Stop();
        executor.WaitForStop();
        executor.Destroy();
    });

    std::vector<int64_t> shape = {1, 2, 3, 4};
    float floatValue = 123.1;

    MbufHeadMsg headMsg{0};
    headMsg.flags = 1;
    headMsg.msg_type = static_cast<uint16_t>(MsgType::MSG_TYPE_TENSOR_LIST);
    uint64_t size = 64;
    uint8_t input_data[size];
    DataEnqueue(inputQid, {static_cast<int64_t>(size)}, TensorDataType::DT_FLOAT, headMsg, input_data);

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
    Mbuf *outMbuf = (Mbuf *)outMbufPtr;
    halMbufFree(outMbuf);
}

TEST_F(FlowFuncExecutorSTest, ReshapeTest)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs, true);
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

    std::vector<int64_t> expectShape = {CalcElementCnt(shape)};
    std::vector<int64_t> expectOutput(CalcElementCnt(shape) ,(int64_t)floatValue);
    CheckMbufData(outMbuf, expectShape, TensorDataType::DT_INT64, expectOutput.data(), expectOutput.size());
    halMbufFree(outMbuf);
}

TEST_F(FlowFuncExecutorSTest, basic_test_dummy_q)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateModelWithDummyOutput(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(executor.cpu_num_, 3U);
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

TEST_F(FlowFuncExecutorSTest, data_size_over_tensor_size)
{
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
    int64_t dataSize = CalcDataSize(shape, TensorDataType::DT_FLOAT);
    Mbuf *mbuf = nullptr;
    auto drvRet = halMbufAllocEx(sizeof(RuntimeTensorDesc) + dataSize + 1, 0, 0, 0, &mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    SetMbufTensorDesc(mbuf, shape, TensorDataType::DT_FLOAT);
    drvRet = halQueueEnQueue(0, inputQid, mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    void *outMbufPtr = nullptr;
    constexpr uint32_t maxWaitSecond = 1;
    uint32_t waitSecond = 0;
    while (waitSecond <= maxWaitSecond) {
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
    ASSERT_NE(outMbufPtr, nullptr) << "waitSecond=" << waitSecond;;
    Mbuf *outMbuf = (Mbuf *)outMbufPtr;
    halMbufFree(outMbuf);
}

TEST_F(FlowFuncExecutorSTest, data_size_less_than_tensor_size)
{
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
    int64_t dataSize = CalcDataSize(shape, TensorDataType::DT_FLOAT);
    Mbuf *mbuf = nullptr;
    auto drvRet = halMbufAllocEx(sizeof(RuntimeTensorDesc) + dataSize - 1, 0, 0, 0, &mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    SetMbufTensorDesc(mbuf, shape, TensorDataType::DT_FLOAT);
    drvRet = halQueueEnQueue(0, inputQid, mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    void *outMbufPtr = nullptr;
    constexpr uint32_t maxWaitSecond = 1;
    uint32_t waitSecond = 0;
    while (waitSecond <= maxWaitSecond) {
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
    ASSERT_NE(outMbufPtr, nullptr);
    Mbuf *outMbuf = (Mbuf *)outMbufPtr;
    halMbufFree(outMbuf);
}

TEST_F(FlowFuncExecutorSTest, shape_negative)
{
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

    std::vector<int64_t> shape = {1, -2, 3, 4};
    Mbuf *mbuf = nullptr;
    auto drvRet = halMbufAllocEx(sizeof(RuntimeTensorDesc) + 100, 0, 0, 0, &mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    SetMbufTensorDesc(mbuf, shape, TensorDataType::DT_FLOAT);
    drvRet = halQueueEnQueue(0, inputQid, mbuf);
    EXPECT_EQ(drvRet, DRV_ERROR_NONE);
    void *outMbufPtr = nullptr;
    constexpr uint32_t maxWaitSecond = 1;
    uint32_t waitSecond = 0;
    while (waitSecond <= maxWaitSecond) {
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
    ASSERT_EQ(outMbufPtr, nullptr);
}

TEST_F(FlowFuncExecutorSTest, alloc_tensor_success)
{
    auto tensor = FlowBufferFactory::AllocTensor({1, 2}, TensorDataType::DT_INT32);
    EXPECT_NE(tensor, nullptr);
    auto tensorData = tensor->GetData();
    EXPECT_NE(tensorData, nullptr);
    auto tensorShape = tensor->GetShape();
    EXPECT_EQ(tensorShape[0], 1);
    EXPECT_EQ(tensorShape[1], 2);
}

TEST_F(FlowFuncExecutorSTest, alloc_tensor_failed)
{
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue((int)DRV_ERROR_PARA_ERROR));
    auto tensor = FlowBufferFactory::AllocTensor({1, 2}, TensorDataType::DT_INT32);
    EXPECT_EQ(tensor, nullptr);
}

TEST_F(FlowFuncExecutorSTest, mbug_flow_msg_data_label_test)
{
    auto mbufFlowMsg = MbufFlowMsg::AllocRawDataMsg(1, 0);
    EXPECT_NE(mbufFlowMsg, nullptr);
    uint32_t dataLabel = 1000;
    mbufFlowMsg->SetDataLabel(dataLabel);
    std::string debugStr = mbufFlowMsg->DebugString();
    EXPECT_TRUE(debugStr.find("data_label=") != std::string::npos);
}


TEST_F(FlowFuncExecutorSTest, mbug_flow_msg_tensor_data_size)
{
    MbufHead head{};
    auto mbufFlowMsg = MbufFlowMsg::AllocTensorMsg({2, 3}, TensorDataType::DT_INT32, 0, head);
    EXPECT_NE(mbufFlowMsg, nullptr);
    uint32_t dataLabel = 1000;
    mbufFlowMsg->SetDataLabel(dataLabel);
    std::string debugStr = mbufFlowMsg->DebugString();
    EXPECT_TRUE(debugStr.find("data_size=24") != std::string::npos);
}

TEST_F(FlowFuncExecutorSTest, mbug_flow_msg_tensor_list)
{
    MbufHead head{};
    auto mbufFlowMsg = MbufFlowMsg::AllocTensorListMsg({{2, 3}, {2, 2}},
        {TensorDataType::DT_INT32, TensorDataType::DT_INT32}, 0, head, 64);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto tensorList = mbufFlowMsg->GetTensorList();
    EXPECT_EQ(tensorList.size() , 2);
    EXPECT_EQ(tensorList[0]->GetDataBufferSize() , 64);
    EXPECT_EQ(tensorList[0]->GetDataSize() , 24);
    EXPECT_EQ(tensorList[0]->GetElementCnt() , 6);
    EXPECT_EQ(tensorList[1]->GetDataBufferSize() , 64);
    EXPECT_EQ(tensorList[1]->GetDataSize() , 16);
    EXPECT_EQ(tensorList[1]->GetElementCnt() , 4);
}

TEST_F(FlowFuncExecutorSTest, raw_data_alloc_param_check)
{
    auto mbufFlowMsg = MbufFlowMsg::AllocRawDataMsg(-1, 0);
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(FlowFuncExecutorSTest, raw_data_alloc_alloc_failed)
{
    MOCKER(halMbufAllocEx).stubs().will(returnValue((int)DRV_ERROR_INNER_ERR));
    auto mbufFlowMsg = MbufFlowMsg::AllocRawDataMsg(100, 0);
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(FlowFuncExecutorSTest, init_drv_failed)
{
    MOCKER(halQueueInit).stubs().will(returnValue(3));
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_QUEUE_ERROR);
}

TEST_F(FlowFuncExecutorSTest, full_to_not_full)
{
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

    float floatValue = 123.1;
    for (int64_t i = 0; i < UDF_ST_QUEUE_MAX_DEPTH * 2; ++i) {
        DataEnqueue(inputQid, {i}, TensorDataType::DT_FLOAT, floatValue);
    }
    sleep(1);
    for (int64_t i = 0; i < UDF_ST_QUEUE_MAX_DEPTH * 2; ++i) {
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
        ASSERT_NE(outMbufPtr, nullptr) << "waitSecond=" << waitSecond;;
        Mbuf *outMbuf = (Mbuf *)outMbufPtr;
        std::vector<int64_t> expectOutput(CalcElementCnt({i}) ,(int64_t)floatValue);
        CheckMbufData(outMbuf, {i}, TensorDataType::DT_INT64, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }
}

TEST_F(FlowFuncExecutorSTest, Start_Failed)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MOCKER(halEschedSubmitEvent).stubs().will(returnValue(DRV_ERROR_NO_SUBSCRIBE_THREAD));
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_ERR_DRV_ERROR);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(FlowFuncExecutorSTest, default_get_trans_id)
{
    DefaultFlowMsg defaultFlowMsg;
    EXPECT_EQ(defaultFlowMsg.GetTransactionId(), UINT64_MAX);
}
TEST_F(FlowFuncExecutorSTest, default_get_tensor_list)
{
    DefaultFlowMsg defaultFlowMsg;
    EXPECT_EQ(defaultFlowMsg.GetTensorList().empty(), true);
}

TEST_F(FlowFuncExecutorSTest, default_get_raw_data)
{
    DefaultFlowMsg defaultFlowMsg;
    defaultFlowMsg.SetMsgType(MsgType::MSG_TYPE_RAW_MSG);
    void * data;
    uint64_t len = 0;
    EXPECT_EQ(defaultFlowMsg.GetRawData(data, len), FLOW_FUNC_ERR_NOT_SUPPORT);
}

TEST_F(FlowFuncExecutorSTest, default_run_context_test)
{
    DefaultMetaRunContext defaultContext;
    // void method, for cover
    auto ret = defaultContext.AllocRawDataMsg(1, 1);
    EXPECT_EQ(ret, nullptr);
    DefaultMetaParams defaultParams;
    auto insId = defaultParams.GetRunningInstanceId();
    EXPECT_EQ(insId, -1);
    auto insNum = defaultParams.GetRunningInstanceNum();
    EXPECT_EQ(insNum, -1);
}

TEST_F(FlowFuncExecutorSTest, basic_test_with_exception_msg)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    batchModels[0]->model_param_.exception_catch = true;
    batchModels[0]->input_align_attrs_.align_max_cache_num = 2;
    batchModels[0]->input_align_attrs_.align_timeout = 20;
    batchModels[0]->input_align_attrs_.drop_when_not_align = false;
    
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    executor.status_output_queue_map_[0] = {statusQueueId};
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    void *rspMbuff = nullptr;
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ScopeGuard executorGuard([&executor]() {
        executor.Stop();
        executor.WaitForStop();
        executor.Destroy();
    });

    std::vector<int64_t> shape = {1, 2, 3, 4};
    float floatValue = 123.1;

    const uint32_t privSize = 256;
    uint8_t privInfo[privSize];
    uint64_t transid = 100;
    MbufHeadMsg *headMsg = reinterpret_cast<MbufHeadMsg *>(privInfo + privSize - sizeof(MbufHeadMsg));
    headMsg->trans_id = transid;
    ff::deployer::ExecutorRequest executor_request;
    auto expNotify = executor_request.mutable_exception_request();
    auto expRequest = expNotify->mutable_exception_notify();
    ASSERT_NE(expRequest, nullptr);
    expRequest->set_type(1);
    expRequest->set_exception_code(-1);
    expRequest->set_trans_id(transid);
    expRequest->set_scope("");
    expRequest->set_user_context_id(101);
    expRequest->set_exception_context(&privInfo[0], privSize);

    EnqueueControlMsg(reqQueueId, executor_request);

    constexpr uint32_t maxWaitSecond = 60;
    uint32_t waitSecond = 0;
    while(waitSecond < maxWaitSecond) {
        auto drvRet = halQueueDeQueue(0, rspQueueId, &rspMbuff);
        if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            sleep(1);
            ++waitSecond;
            continue;
        } else if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(rspMbuff, nullptr) << "waitSecond=" << waitSecond;
            void *dataPtr = nullptr;
            EXPECT_EQ(halMbufGetBuffAddr(rspMbuff, &dataPtr), DRV_ERROR_NONE);
            uint64_t dataLen = 0UL;
            EXPECT_EQ(halMbufGetBuffSize(rspMbuff, &dataLen), DRV_ERROR_NONE);
            google::protobuf::io::ArrayInputStream stream(dataPtr, static_cast<int32_t>(dataLen));
            ff::deployer::ExecutorResponse response;
            EXPECT_TRUE(response.ParseFromZeroCopyStream(&stream));
            EXPECT_EQ(response.status_code(), 0);
            EXPECT_EQ(response.error_message(), "Execute exception message success.");
            halMbufFree(rspMbuff);
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
    expRequest->set_type(0);
    transid = 101;
    headMsg->trans_id = transid;
    expRequest->set_trans_id(transid);
    expRequest->set_exception_context(&privInfo[0], privSize);
    EnqueueControlMsg(reqQueueId, executor_request);
    while(waitSecond < maxWaitSecond) {
        auto drvRet = halQueueDeQueue(0, rspQueueId, &rspMbuff);
        if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            sleep(1);
            ++waitSecond;
            continue;
        } else if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(rspMbuff, nullptr) << "waitSecond=" << waitSecond;
            void *dataPtr = nullptr;
            EXPECT_EQ(halMbufGetBuffAddr(rspMbuff, &dataPtr), DRV_ERROR_NONE);
            uint64_t dataLen = 0UL;
            EXPECT_EQ(halMbufGetBuffSize(rspMbuff, &dataLen), DRV_ERROR_NONE);
            google::protobuf::io::ArrayInputStream stream(dataPtr, static_cast<int32_t>(dataLen));
            ff::deployer::ExecutorResponse response;
            EXPECT_TRUE(response.ParseFromZeroCopyStream(&stream));
            EXPECT_EQ(response.status_code(), 0);
            EXPECT_EQ(response.error_message(), "Execute exception message success.");
            halMbufFree(rspMbuff);
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);
    void *outMbufPtr = nullptr;
    while (true) {
        auto drvRet = halQueueDeQueue(0, outputQid, &outMbufPtr);
        if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            std::vector<int64_t> expectOutput(CalcElementCnt(shape) ,(int64_t)floatValue);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT64, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
            continue;
        } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
}

TEST_F(FlowFuncExecutorSTest, basic_test_with_suspend_msg)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    batchModels[0]->input_align_attrs_.align_max_cache_num = 2;
    batchModels[0]->input_align_attrs_.align_timeout = 2000;
    batchModels[0]->input_align_attrs_.drop_when_not_align = false;
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    void *rspMbuff = nullptr;
    EXPECT_EQ(executor.cpu_num_, 3U);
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
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);

    ff::deployer::ExecutorRequest executor_request;
    auto controlMsg = executor_request.mutable_clear_model_message();
    ASSERT_NE(controlMsg, nullptr);
    controlMsg->set_clear_msg_type(1);
    controlMsg->set_model_id(1);
    EnqueueControlMsg(reqQueueId, executor_request);
    constexpr uint32_t maxWaitSecond = 60;
    uint32_t waitSecond = 0;
    while(waitSecond < maxWaitSecond) {
        auto drvRet = halQueueDeQueue(0, rspQueueId, &rspMbuff);
        if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            sleep(1);
            ++waitSecond;
            continue;
        } else if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(rspMbuff, nullptr) << "waitSecond=" << waitSecond;
            void *dataPtr = nullptr;
            EXPECT_EQ(halMbufGetBuffAddr(rspMbuff, &dataPtr), DRV_ERROR_NONE);
            uint64_t dataLen = 0UL;
            EXPECT_EQ(halMbufGetBuffSize(rspMbuff, &dataLen), DRV_ERROR_NONE);
            google::protobuf::io::ArrayInputStream stream(dataPtr, static_cast<int32_t>(dataLen));
            ff::deployer::ExecutorResponse response;
            EXPECT_TRUE(response.ParseFromZeroCopyStream(&stream));
            EXPECT_EQ(response.status_code(), 0);
            EXPECT_EQ(response.error_message(), "Execute suspend success.");
            halMbufFree(rspMbuff);
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
    void *outMbufPtr = nullptr;
    while (true) {
        auto drvRet = halQueueDeQueue(0, outputQid, &outMbufPtr);
        if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            std::vector<int64_t> expectOutput(CalcElementCnt(shape) ,(int64_t)floatValue);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT64, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
            continue;
        } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
}

TEST_F(FlowFuncExecutorSTest, basic_test_with_suspend_and_recover_msg)
{
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    void *rspMbuff = nullptr;
    EXPECT_EQ(executor.cpu_num_, 3U);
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
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);

    ff::deployer::ExecutorRequest executor_request;
    auto controlMsg = executor_request.mutable_clear_model_message();
    ASSERT_NE(controlMsg, nullptr);
    controlMsg->set_clear_msg_type(1);
    controlMsg->set_model_id(1);
    EnqueueControlMsg(reqQueueId, executor_request);
    constexpr uint32_t maxWaitSecond = 60;
    uint32_t waitSecond = 0;
    while(waitSecond < maxWaitSecond) {
        auto drvRet = halQueueDeQueue(0, rspQueueId, &rspMbuff);
        if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            sleep(1);
            ++waitSecond;
            continue;
        } else if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(rspMbuff, nullptr) << "waitSecond=" << waitSecond;
            void *dataPtr = nullptr;
            EXPECT_EQ(halMbufGetBuffAddr(rspMbuff, &dataPtr), DRV_ERROR_NONE);
            uint64_t dataLen = 0UL;
            EXPECT_EQ(halMbufGetBuffSize(rspMbuff, &dataLen), DRV_ERROR_NONE);
            google::protobuf::io::ArrayInputStream stream(dataPtr, static_cast<int32_t>(dataLen));
            ff::deployer::ExecutorResponse response;
            EXPECT_TRUE(response.ParseFromZeroCopyStream(&stream));
            EXPECT_EQ(response.status_code(), 0);
            EXPECT_EQ(response.error_message(), "Execute suspend success.");
            halMbufFree(rspMbuff);
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);

    controlMsg->set_clear_msg_type(2);
    controlMsg->set_model_id(1);
    EnqueueControlMsg(reqQueueId, executor_request);
    waitSecond = 0;
    while(waitSecond < maxWaitSecond) {
        auto drvRet = halQueueDeQueue(0, rspQueueId, &rspMbuff);
        if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            sleep(1);
            ++waitSecond;
            continue;
        } else if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(rspMbuff, nullptr) << "waitSecond=" << waitSecond;
            void *dataPtr = nullptr;
            EXPECT_EQ(halMbufGetBuffAddr(rspMbuff, &dataPtr), DRV_ERROR_NONE);
            uint64_t dataLen = 0UL;
            EXPECT_EQ(halMbufGetBuffSize(rspMbuff, &dataLen), DRV_ERROR_NONE);
            google::protobuf::io::ArrayInputStream stream(dataPtr, static_cast<int32_t>(dataLen));
            ff::deployer::ExecutorResponse response;
            EXPECT_TRUE(response.ParseFromZeroCopyStream(&stream));
            EXPECT_EQ(response.status_code(), 0);
            EXPECT_EQ(response.error_message(), "Execute recover success.");
            halMbufFree(rspMbuff);
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
    DataEnqueue(inputQid, shape, TensorDataType::DT_FLOAT, floatValue);
    void *outMbufPtr = nullptr;
    while (true) {
        auto drvRet = halQueueDeQueue(0, outputQid, &outMbufPtr);
        if (drvRet == DRV_ERROR_NONE) {
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            std::vector<int64_t> expectOutput(CalcElementCnt(shape) ,(int64_t)floatValue);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT64, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
            continue;
        } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
            break;
        } else {
            ADD_FAILURE() << "drvRet=" << drvRet;
            break;
        }
    }
}


TEST_F(FlowFuncExecutorSTest, basic_test_with_dump)
{
    UdfDumpManager::Instance().SetHostPid(9999);
    UdfDumpManager::Instance().EnableDump();
    UdfDumpManager::Instance().SetDumpPath("./");
    UdfDumpManager::Instance().SetDeviceId(0);
    EXPECT_EQ(UdfDumpManager::Instance().Init(), FLOW_FUNC_SUCCESS);
    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    EXPECT_EQ(batchModels[0]->model_esched_process_priority_, 0);
    EXPECT_EQ(batchModels[0]->model_esched_event_priority_, 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(executor.cpu_num_, 3U);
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
    UdfDumpManager::Instance().ClearDumpInfo();
}

TEST_F(FlowFuncExecutorSTest, FlowFuncExecutor_Start_Failed)
{
    FlowFuncExecutor executor;
    GlobalConfig::Instance().SetRunOnAiCpu(true);
    MOCKER(halGetDeviceInfo).stubs().will(returnValue(DRV_ERROR_NOT_SUPPORT)).then(returnValue(DRV_ERROR_NONE));
    auto ret = executor.Start();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    GlobalConfig::Instance().SetRunOnAiCpu(false);

    MOCKER_CPP(&FlowFuncManager::Init).stubs().will(returnValue(FLOW_FUNC_FAILED)).then(returnValue(0));
    ret = executor.Start();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);

    MOCKER_CPP(&FlowFuncLoggerManager::Init).stubs().will(returnValue(FLOW_FUNC_FAILED));
    ret = executor.Start();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    executor.Stop(true);
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_SubscribeWaitEventMask_failed)
{
    MOCKER(halEschedSubscribeEvent)
        .stubs()
        .will(returnValue(DRV_ERROR_NONE))
        .then(returnValue(DRV_ERROR_NONE))
        .then(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ProcessProcessorInitEvent_Failed)
{
    MOCKER(halQueueAttach).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.dev_output_queue_map_[0][0U] = false;
    struct event_info event {};
    executor.ProcessProcessorInitEvent(event, 0);
    EXPECT_FALSE(executor.running_);

    FlowFuncExecutor executor1;
    executor1.running_ = true;
    executor1.status_output_queue_map_[0] = {0U};
    executor1.ProcessProcessorInitEvent(event, 0);
    EXPECT_FALSE(executor1.running_);

    FlowFuncExecutor executor2;
    executor2.running_ = true;
    executor2.dev_input_queue_map_[0][0U] = false;
    executor2.ProcessProcessorInitEvent(event, 0);
    EXPECT_FALSE(executor2.running_);
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_SubscribeInvokeModelEvent_failed)
{
    MOCKER(halEschedSubscribeEvent).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_InvokeModel_halEschedWaitEventSubscribe_failed)
{
    MOCKER(halEschedWaitEvent).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_SubscribeFlowMsgQueueEvent_failed)
{
    MOCKER(halEschedSubscribeEvent).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_FlowMsgQueue_halEschedWaitEventSubscribe_failed)
{
    MOCKER(halEschedWaitEvent).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_halEschedSubscribeEvent_failed)
{
    MOCKER(halEschedWaitEvent)
        .stubs()
        .will(returnValue(DRV_ERROR_NONE))
        .then(returnValue(DRV_ERROR_NONE))
        .then(returnValue(DRV_ERROR_INNER_ERR));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ThreadLoop_seccomp_failed)
{
    MOCKER_CPP(&FlowFuncThreadPool::ThreadSecureCompute).stubs().will(returnValue(FLOW_FUNC_FAILED));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.ThreadLoop(0);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ProcessSingleFlowFuncInitEvent_failed)
{
    MOCKER_CPP(&FlowFuncProcessor::InitFlowFunc).stubs().will(returnValue(FLOW_FUNC_FAILED)).then(returnValue(0));
    MOCKER_CPP(&FlowFuncExecutor::ScheduleFlowFunc).stubs().will(returnValue(FLOW_FUNC_FAILED));
    std::shared_ptr<FlowFuncParams> param(new FlowFuncParams("test", 1U, 0, 0, 0));
    param->SetNeedReportStatusFlag(true);
    param->SetInstanceName("test@0_1_1@0@0");
    QueueDevInfo queueDevInfo = {0, 0, 0, 0, false};
    param->SetStatusOutputQueue(queueDevInfo);
    auto ret = param->Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::shared_ptr<FlowFuncProcessor> processor(new FlowFuncProcessor(param, "test",
        UdfTestHelper::CreateQueueDevInfos({1}),  UdfTestHelper::CreateQueueDevInfos({1}), {1U}));
    FlowFuncExecutor executor;
    executor.running_ = true;
    executor.func_processors_.emplace_back(processor);
    struct event_info event {};
    event.comm.subevent_id = 0U;
    event.comm.event_id = static_cast<EVENT_ID>(UdfEvent::kEventIdFlowFuncReportStatus);
    // InitFlowFunc failed
    executor.ProcessSingleFlowFuncInitEvent(event, 0U);
    EXPECT_FALSE(executor.running_);
    executor.running_ = true;
    // ScheduleFlowFunc failed
    executor.ProcessSingleFlowFuncInitEvent(event, 0U);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, ProcessRaiseExceptionEvent_failed)
{
    FlowFuncExecutor executor;
    event_info event;
    event.comm.event_id = static_cast<EVENT_ID>(UdfEvent::kEventIdProcessorInit);
    event.comm.subevent_id = 0;
    uint64_t *trans_id = reinterpret_cast<uint64_t *>(event.priv.msg);
    *trans_id = 1;
    event.priv.msg_len = sizeof(uint64_t);
    executor.running_ = true;
    executor.ProcessRaiseExceptionEvent(event, 0);
    EXPECT_EQ(executor.running_, false);

    executor.running_ = true;
    std::shared_ptr<FlowFuncParams> param(new FlowFuncParams("test", 1U, 0, 0, 0));
    param->SetNeedReportStatusFlag(true);
    param->SetInstanceName("test@0_1_1@0@0");
    QueueDevInfo queueDevInfo = {0, 0, 0, 0, false};
    param->SetStatusOutputQueue(queueDevInfo);
    auto ret = param->Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::shared_ptr<FlowFuncProcessor> processor(new FlowFuncProcessor(param, "test",
        UdfTestHelper::CreateQueueDevInfos({1}),  UdfTestHelper::CreateQueueDevInfos({1}), {1U}));
    executor.func_processors_.emplace_back(processor);
    event.priv.msg_len = sizeof(uint32_t);
    executor.ProcessRaiseExceptionEvent(event, 0);
    EXPECT_EQ(executor.running_, false);
}

TEST_F(FlowFuncExecutorSTest, ProcessReportStatusEvent_failed)
{
    MOCKER_CPP(&FlowFuncExecutor::ReportStatus).stubs().will(returnValue(FLOW_FUNC_FAILED));
    FlowFuncExecutor executor;
    executor.running_ = true;
    struct event_info event {};
    event.comm.subevent_id = 0U;
    event.comm.event_id = static_cast<EVENT_ID>(UdfEvent::kEventIdFlowFuncReportStatus);
    executor.ProcessReportStatusEvent(event, 0U);
    EXPECT_FALSE(executor.running_);
    
    executor.running_ = true;
    std::shared_ptr<FlowFuncParams> param(new FlowFuncParams("test", 1U, 0, 0, 0));
    param->SetNeedReportStatusFlag(true);
    param->SetInstanceName("test@0_1_1@0@0");
    QueueDevInfo queueDevInfo = {0, 0, 0, 0, false};
    param->SetStatusOutputQueue(queueDevInfo);
    auto ret = param->Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::shared_ptr<FlowFuncProcessor> processor(new FlowFuncProcessor(param, "test",
        UdfTestHelper::CreateQueueDevInfos({1}),  UdfTestHelper::CreateQueueDevInfos({1}), {1U}));
    executor.func_processors_.emplace_back(processor);
    executor.ProcessReportStatusEvent(event, 0U);
    EXPECT_FALSE(executor.running_);
}

TEST_F(FlowFuncExecutorSTest, basic_test_invoked_model_success)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateModelWithInvoke(inputQueues, outputQueues, "scope/model_key", "scope/");
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncExecutorSTest, basic_test_invoked_model_error)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateModelWithInvoke(inputQueues, outputQueues, "model_key", "scope/");
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}


TEST_F(FlowFuncExecutorSTest, basic_invoke_model_test_with_exception_msg)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateModelWithInvoke(inputQueues, outputQueues, "model_key", "");
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    batchModels[0]->model_param_.exception_catch = true;
    batchModels[0]->input_align_attrs_.align_max_cache_num = 2;
    batchModels[0]->input_align_attrs_.align_timeout = 20;
    batchModels[0]->input_align_attrs_.drop_when_not_align = false;

    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    executor.status_output_queue_map_[0] = {statusQueueId};
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    
    const uint32_t privSize = 256;
    uint8_t privInfo[privSize];
    ff::deployer::ExecutorRequest_DataflowExceptionNotify expMsg;
    expMsg.set_type(0);
    expMsg.set_trans_id(100);
    expMsg.set_scope("scope/");
    expMsg.set_user_context_id(101);
    expMsg.set_exception_context(&privInfo[0], privSize);
    expMsg.set_exception_code(-1);
    ret = executor.ProcessExceptionMsg(expMsg);
    expMsg.set_type(1);
    ret = executor.ProcessExceptionMsg(expMsg);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}
}

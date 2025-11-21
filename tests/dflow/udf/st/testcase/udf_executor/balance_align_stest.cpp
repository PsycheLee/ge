/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include <condition_variable>
#include "gtest/gtest.h"
#include "securec.h"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "flow_func/meta_multi_func.h"
#include "flow_func/flow_func_log.h"
#include "config/global_config.h"

namespace FlowFunc {
namespace {
class BalanceFlowFunc : public MetaMultiFunc {
public:
    virtual int32_t Init(const std::shared_ptr<MetaParams> &params)
    {
        int64_t rowNum = 0;
        if (params->GetAttr("_TEST_ATTR_ROW_NUM", rowNum) == FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_INFO("_TEST_ATTR_ROW_NUM value=%ld", rowNum);
            rowNum_ = static_cast<int32_t>(rowNum);
        }
        int64_t colNum = 0;
        if (params->GetAttr("_TEST_ATTR_COL_NUM", colNum) == FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_INFO("_TEST_ATTR_COL_NUM value=%ld", colNum);
            colNum_ = static_cast<int32_t>(colNum);
        }
        int64_t policy = 0;
        if (params->GetAttr("_TEST_ATTR_POLICY", policy) == FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_INFO("_TEST_ATTR_POLICY value=%ld", policy);
            policy_ = static_cast<AffinityPolicy>(policy);
        }
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Balance(const std::shared_ptr<MetaRunContext> &runContext,
        const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        int32_t returnRet = FLOW_FUNC_SUCCESS;
        for (size_t i = 0; i < inputFlowMsgs.size(); ++i) {
            const auto tensor = inputFlowMsgs[i]->GetTensor();
            if (tensor == nullptr) {
                FLOW_FUNC_LOG_ERROR("GetTensor nullptr.");
                return FLOW_FUNC_FAILED;
            }
            if (tensor->GetDataSize() != sizeof(int32_t) * 2) {
                FLOW_FUNC_LOG_ERROR("data size is invalid, data size=%zu.", tensor->GetDataSize());
                return FLOW_FUNC_FAILED;
            }
            int32_t *dataPos = reinterpret_cast<int32_t *>(tensor->GetData());
            OutOptions options;
            auto balanceConfig = options.MutableBalanceConfig();
            balanceConfig->SetAffinityPolicy(policy_);
            balanceConfig->SetDataPos({{dataPos[0], dataPos[1]}});
            BalanceWeight weight;
            weight.rowNum = rowNum_;
            weight.colNum = colNum_;
            balanceConfig->SetBalanceWeight(weight);
            int32_t ret = runContext->SetOutput(i, inputFlowMsgs[i], options);
            if (ret != FLOW_FUNC_SUCCESS) {
                returnRet = ret;
                FLOW_FUNC_LOG_ERROR("set output failed, ret=%d.", ret);
            }
        }
        return returnRet;
    }

private:
    int32_t rowNum_ = 0;
    int32_t colNum_ = 0;
    AffinityPolicy policy_ = AffinityPolicy::NO_AFFINITY;
};

class AssignFlowFunc : public MetaMultiFunc {
public:
    int32_t Init()
    {
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc(const std::shared_ptr<MetaRunContext> &runContext,
        const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs)
    {
        OutOptions options;
        for (size_t i = 0; i < inputMsgs.size(); ++i) {
            runContext->SetOutput(i, inputMsgs[i], options);
        }
        return FLOW_FUNC_SUCCESS;
    }
};
FLOW_FUNC_REGISTRAR(BalanceFlowFunc)
    .RegProcFunc("BalanceFlowFunc", &BalanceFlowFunc::Balance);
FLOW_FUNC_REGISTRAR(AssignFlowFunc)
    .RegProcFunc("AssignFlowFunc", &AssignFlowFunc::Proc);
}

class BalanceAlignSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        ClearStubEschedEvents();
        for (int32_t i = 0; i < 9; ++i) {
            allQueueIds.emplace_back(CreateQueue());
        }
        CreateModelDir();
        reqQueueId = CreateQueue();
        rspQueueId = CreateQueue();
        GlobalConfig::Instance().SetMessageQueueIds(reqQueueId, rspQueueId);
    }

    virtual void TearDown()
    {
        DeleteModelDir();
        for (auto qid:allQueueIds) {
            DestroyQueue(qid);
        }
        allQueueIds.clear();
        DestroyQueue(reqQueueId);
        DestroyQueue(rspQueueId);
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
    }

    void CreateBalanceModel(ff::deployer::ExecutorRequest_BatchLoadModelMessage &batchLoadModelReq,
        const std::vector<uint32_t> &inputQueues, const std::vector<uint32_t> &outputQueues,
        int32_t rowNum, int32_t colNum, AffinityPolicy policy, const std::string &ppName)
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "BalanceFlowFunc", ppName, {}, true);
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        ff::udf::AttrValue rowValue;
        rowValue.set_i(rowNum);
        protoAttrs->insert({"_TEST_ATTR_ROW_NUM", rowValue});
        ff::udf::AttrValue colValue;
        colValue.set_i(colNum);
        protoAttrs->insert({"_TEST_ATTR_COL_NUM", colValue});
        ff::udf::AttrValue policyValue;
        policyValue.set_i(static_cast<int32_t>(policy));
        protoAttrs->insert({"_TEST_ATTR_POLICY", policyValue});

        ff::udf::AttrValue balanceValue;
        balanceValue.set_b(true);
        if (policy == AffinityPolicy::NO_AFFINITY) {
            protoAttrs->insert({"_balance_scatter", balanceValue});
        } else {
            protoAttrs->insert({"_balance_gather", balanceValue});
        }

        auto protoPath = WriteProto(modelDef, "Balance.pb");
        AddModelToBatchModel(batchLoadModelReq, protoPath, inputQueues, outputQueues);
        auto *input_align_attrs = batchLoadModelReq.mutable_models(0)->mutable_input_align_attrs();
        input_align_attrs->set_align_max_cache_num(100);
        input_align_attrs->set_align_timeout(10000);
        input_align_attrs->set_drop_when_not_align(false);
    }

    void CreateAssignModel(ff::deployer::ExecutorRequest_BatchLoadModelMessage &batchLoadModelReq,
        const std::vector<uint32_t> &inputQueues, const std::vector<uint32_t> &outputQueues, const std::string &ppName)
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "AssignFlowFunc", ppName, {}, true);
        auto protoPath = WriteProto(modelDef, "assign.pb");
        AddModelToBatchModel(batchLoadModelReq, protoPath, inputQueues, outputQueues);
        auto *input_align_attrs = batchLoadModelReq.mutable_models(
            batchLoadModelReq.models_size() - 1)->mutable_input_align_attrs();
        input_align_attrs->set_align_max_cache_num(100);
        input_align_attrs->set_align_timeout(10000);
        input_align_attrs->set_drop_when_not_align(false);
    }

    std::string CreateModel(int32_t rowNum, int32_t colNum, AffinityPolicy policy, const std::string &ppName)
    {
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        CreateBalanceModel(batchLoadModelReq, {allQueueIds[0], allQueueIds[1], allQueueIds[2]},
            {allQueueIds[3], allQueueIds[4], allQueueIds[5]}, rowNum, colNum, policy, ppName + "_balance");

        CreateAssignModel(batchLoadModelReq, {allQueueIds[3], allQueueIds[4], allQueueIds[5]},
            {allQueueIds[6], allQueueIds[7], allQueueIds[8]}, ppName + "_assign");
        return WriteProto(batchLoadModelReq, "balance_align.pb");
    }

protected:
    std::vector<uint32_t> allQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(BalanceAlignSTest, test_scatter)
{
    int32_t rowNum = 4;
    int32_t colNum = 5;
    AffinityPolicy policy = AffinityPolicy::NO_AFFINITY;
    std::string batchModelPath = CreateModel(rowNum, colNum, policy, "test_scatter" + std::to_string(__LINE__));

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {2};
    std::vector<std::pair<int32_t, int32_t>> queueData1 = {{0, 0}, {0, 1}, {1, 0}, {1, 2}};
    std::vector<std::pair<int32_t, int32_t>> queueData2 = {{0, 0}, {1, 0}, {0, 1}, {1, 2}};
    std::vector<std::pair<int32_t, int32_t>> queueData3 = {{0, 0}, {1, 2}, {1, 0}, {0, 1}};
    size_t dataGroupNum = queueData1.size();
    MbufHeadMsg headMsg = {};
    for (size_t i = 0; i < dataGroupNum; ++i) {
        int32_t buf1[] = {queueData1[i].first, queueData1[i].second};
        DataEnqueue(allQueueIds[0], shape, TensorDataType::DT_INT32, headMsg, buf1);
        int32_t buf2[] = {queueData2[i].first, queueData2[i].second};
        DataEnqueue(allQueueIds[1], shape, TensorDataType::DT_INT32, headMsg, buf2);
        int32_t buf3[] = {queueData3[i].first, queueData3[i].second};
        DataEnqueue(allQueueIds[2], shape, TensorDataType::DT_INT32, headMsg, buf3);
    }

    constexpr uint32_t maxWaitSecond = 60;
    std::vector<uint32_t> outputQueues = {allQueueIds[6], allQueueIds[7], allQueueIds[8]};

    for (int j = 0; j < dataGroupNum; ++j) {
        std::set<std::pair<int32_t, int32_t>> groupValues;
        std::set<std::pair<uint64_t, uint32_t>> transIdAndDataLabels;
        for (size_t i = 0; i < outputQueues.size(); i++) {
            void *outMbufPtr = nullptr;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
                if (drvRet == DRV_ERROR_NONE) {
                    break;
                } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                    sleep(1);
                    waitSecond++;
                    continue;
                } else {
                    break;
                }
            }
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            const int32_t *data = nullptr;
            uint32_t dataNum = 0;
            GetMbufDataAndLen(outMbuf, data, dataNum);
            EXPECT_EQ(dataNum, 2);
            groupValues.emplace(data[0], data[1]);
            const MbufHeadMsg *headMsg = GetMbufHeadMsg(outMbuf);
            transIdAndDataLabels.emplace(headMsg->trans_id, headMsg->data_label);
            halMbufFree(outMbuf);
        }
        // data check align
        EXPECT_EQ(groupValues.size(), 1);
        // data label align
        EXPECT_EQ(transIdAndDataLabels.size(), 1);
    }

    executor.Stop();
    executor.WaitForStop();
}

TEST_F(BalanceAlignSTest, test_gather_row)
{
    int32_t rowNum = 4;
    int32_t colNum = 5;
    AffinityPolicy policy = AffinityPolicy::ROW_AFFINITY;
    std::string batchModelPath = CreateModel(rowNum, colNum, policy, "test_gather_row" + std::to_string(__LINE__));

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {2};
    std::vector<std::pair<int32_t, int32_t>> queueData1 = {{0, 0}, {0, 1}, {1, 0}, {1, 2}};
    std::vector<std::pair<int32_t, int32_t>> queueData2 = {{0, 0}, {1, 0}, {0, 1}, {1, 2}};
    std::vector<std::pair<int32_t, int32_t>> queueData3 = {{0, 0}, {1, 2}, {1, 0}, {0, 1}};
    size_t dataGroupNum = queueData1.size();
    MbufHeadMsg headMsg = {};
    for (size_t i = 0; i < dataGroupNum; ++i) {
        int32_t buf1[] = {queueData1[i].first, queueData1[i].second};
        DataEnqueue(allQueueIds[0], shape, TensorDataType::DT_INT32, headMsg, buf1);
        int32_t buf2[] = {queueData2[i].first, queueData2[i].second};
        DataEnqueue(allQueueIds[1], shape, TensorDataType::DT_INT32, headMsg, buf2);
        int32_t buf3[] = {queueData3[i].first, queueData3[i].second};
        DataEnqueue(allQueueIds[2], shape, TensorDataType::DT_INT32, headMsg, buf3);
    }

    constexpr uint32_t maxWaitSecond = 60;
    std::vector<uint32_t> outputQueues = {allQueueIds[6], allQueueIds[7], allQueueIds[8]};

    for (int j = 0; j < dataGroupNum; ++j) {
        std::set<std::pair<int32_t, int32_t>> groupValues;
        std::set<std::pair<uint64_t, uint32_t>> transIdAndDataLabels;
        for (size_t i = 0; i < outputQueues.size(); i++) {
            void *outMbufPtr = nullptr;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
                if (drvRet == DRV_ERROR_NONE) {
                    break;
                } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                    sleep(1);
                    waitSecond++;
                    continue;
                } else {
                    break;
                }
            }
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            const int32_t *data = nullptr;
            uint32_t dataNum = 0;
            GetMbufDataAndLen(outMbuf, data, dataNum);
            EXPECT_EQ(dataNum, 2);
            groupValues.emplace(data[0], data[1]);
            const MbufHeadMsg *headMsg = GetMbufHeadMsg(outMbuf);
            transIdAndDataLabels.emplace(headMsg->trans_id, headMsg->data_label);
            halMbufFree(outMbuf);
        }
        // data check align
        EXPECT_EQ(groupValues.size(), 1);
        // data label align
        EXPECT_EQ(transIdAndDataLabels.size(), 1);
    }

    executor.Stop();
    executor.WaitForStop();
}


TEST_F(BalanceAlignSTest, test_gather_col)
{
    int32_t rowNum = 4;
    int32_t colNum = 5;
    AffinityPolicy policy = AffinityPolicy::COL_AFFINITY;
    std::string batchModelPath = CreateModel(rowNum, colNum, policy, "test_gather_col" + std::to_string(__LINE__));

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {2};
    std::vector<std::pair<int32_t, int32_t>> queueData1 = {{0, 0}, {0, 1}, {1, 0}, {1, 2}};
    std::vector<std::pair<int32_t, int32_t>> queueData2 = {{0, 0}, {1, 0}, {0, 1}, {1, 2}};
    std::vector<std::pair<int32_t, int32_t>> queueData3 = {{0, 0}, {1, 2}, {1, 0}, {0, 1}};
    size_t dataGroupNum = queueData1.size();
    MbufHeadMsg headMsg = {};
    for (size_t i = 0; i < dataGroupNum; ++i) {
        int32_t buf1[] = {queueData1[i].first, queueData1[i].second};
        DataEnqueue(allQueueIds[0], shape, TensorDataType::DT_INT32, headMsg, buf1);
        int32_t buf2[] = {queueData2[i].first, queueData2[i].second};
        DataEnqueue(allQueueIds[1], shape, TensorDataType::DT_INT32, headMsg, buf2);
        int32_t buf3[] = {queueData3[i].first, queueData3[i].second};
        DataEnqueue(allQueueIds[2], shape, TensorDataType::DT_INT32, headMsg, buf3);
    }

    constexpr uint32_t maxWaitSecond = 60;
    std::vector<uint32_t> outputQueues = {allQueueIds[6], allQueueIds[7], allQueueIds[8]};

    for (int j = 0; j < dataGroupNum; ++j) {
        std::set<std::pair<int32_t, int32_t>> groupValues;
        std::set<std::pair<uint64_t, uint32_t>> transIdAndDataLabels;
        for (size_t i = 0; i < outputQueues.size(); i++) {
            void *outMbufPtr = nullptr;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
                if (drvRet == DRV_ERROR_NONE) {
                    break;
                } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                    sleep(1);
                    waitSecond++;
                    continue;
                } else {
                    break;
                }
            }
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            const int32_t *data = nullptr;
            uint32_t dataNum = 0;
            GetMbufDataAndLen(outMbuf, data, dataNum);
            EXPECT_EQ(dataNum, 2);
            groupValues.emplace(data[0], data[1]);
            const MbufHeadMsg *headMsg = GetMbufHeadMsg(outMbuf);
            transIdAndDataLabels.emplace(headMsg->trans_id, headMsg->data_label);
            halMbufFree(outMbuf);
        }
        // data check align
        EXPECT_EQ(groupValues.size(), 1);
        // data label align
        EXPECT_EQ(transIdAndDataLabels.size(), 1);
    }

    executor.Stop();
    executor.WaitForStop();
}
}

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
#include "mmpa/mmpa_api.h"
#include "common/data_utils.h"
#include "common/scope_guard.h"
#include "config/global_config.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "config/global_config.h"
#include "execute/npu_sched_processor.h"


namespace FlowFunc {
namespace {

uint32_t MockFuncInitializeNpuSched(int32_t device_id)
{
    return 0;
}

NpuSchedModelHandler MockFuncCreateNpuSchedModelHandler()
{
    return new int64_t;
}

uint32_t MockFuncLoadNpuSchedModel(NpuSchedModelHandler handler, NpuSchedLoadParam *loadParam)
{
    loadParam->req_msg_queue_id = 111;
    loadParam->resp_msg_queue_id = 222;
    return 0;
}

uint32_t MockFuncUnloadNpuSchedModel(NpuSchedModelHandler handler)
{
    return 0;
}

uint32_t MockFuncDestroyNpuSchedModelHandler(NpuSchedModelHandler handler)
{
    delete (int64_t *)handler;
    return 0;
}

uint32_t MockFuncFinalizeNpuSched(int32_t device_id)
{
    return 0;
}

constexpr const char *FUNC_NAME_INITIALIZE_NPU_SCHED = "InitializeNpuSched";
constexpr const char *FUNC_NAME_CREATE_NPU_SCHED_MODEL_HANDLER = "CreateNpuSchedModelHandler";
constexpr const char *FUNC_NAME_LOAD_NPU_SCHED_MODEL = "LoadNpuSchedModel";
constexpr const char *FUNC_NAME_UNLOAD_NPU_SCHED_MODEL = "UnloadNpuSchedModel";
constexpr const char *FUNC_NAME_DESTROY_NPU_SCHED_MODEL_HANDLER = "DestroyNpuSchedModelHandler";
constexpr const char *FUNC_NAME_FINALIZE_NPU_SCHED = "FinalizeNpuSched";

VOID *MockmmDlsym(VOID *handle, const CHAR *func_name)
{
    if (std::string(FUNC_NAME_INITIALIZE_NPU_SCHED) == func_name) {
        return MockFuncInitializeNpuSched;
    } else if (std::string(FUNC_NAME_CREATE_NPU_SCHED_MODEL_HANDLER) == func_name) {
        return MockFuncCreateNpuSchedModelHandler;
    } else if (std::string(FUNC_NAME_LOAD_NPU_SCHED_MODEL) == func_name) {
        return MockFuncLoadNpuSchedModel;
    } else if (std::string(FUNC_NAME_DESTROY_NPU_SCHED_MODEL_HANDLER) == func_name) {
        return MockFuncDestroyNpuSchedModelHandler;
    } else if (std::string(FUNC_NAME_FINALIZE_NPU_SCHED) == func_name) {
        return MockFuncFinalizeNpuSched;
    } else if (std::string(FUNC_NAME_UNLOAD_NPU_SCHED_MODEL) == func_name) {
        return MockFuncUnloadNpuSchedModel;
    }
    return nullptr;
}
}
class FlowFuncExecutorWithNpuSchedModelSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        MOCKER(mmDlsym).defaults().will(invoke(MockmmDlsym));
        ClearStubEschedEvents();
        CreateModelDir();
        reqQueueId = CreateQueue();
        rspQueueId = CreateQueue();
        GlobalConfig::Instance().SetMessageQueueIds(reqQueueId, rspQueueId);
        GlobalConfig::Instance().SetNpuSched(true);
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
        GlobalConfig::Instance().SetNpuSched(false);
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

TEST_F(FlowFuncExecutorWithNpuSchedModelSTest, basic_test)
{
    MOCKER(drvQueryProcessHostPid).stubs().will(repeat(DRV_ERROR_NO_PROCESS, 10)).then(returnValue(DRV_ERROR_NONE));
    ff::deployer::ExecutorRequest executorRequest;
    executorRequest.set_type(ff::deployer::ExecutorRequestType::kNotify);
    EnqueueControlMsg(reqQueueId, executorRequest);

    uint32_t inputQid = 0;
    uint32_t outputQid = 0;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputQid, outputQid);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    ScopeGuard executorGuard([&executor]() {
        executor.Stop();
        executor.WaitForStop();
        executor.Destroy();
    });
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}
}

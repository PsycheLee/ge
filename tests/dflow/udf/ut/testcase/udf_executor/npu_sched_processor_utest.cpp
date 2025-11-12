/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "mmpa/mmpa_api.h"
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
    if (!loadParam->model_queue_param.input_queues.empty()) {

        loadParam->req_msg_queue_id = 100 + loadParam->model_queue_param.input_queues[0];
    }
    if (!loadParam->model_queue_param.output_queues.empty()) {

        loadParam->resp_msg_queue_id = 100 + loadParam->model_queue_param.output_queues[0];
    }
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

VOID *MockmmDlopen(const CHAR *fileName, INT32 mode)
{
    return new int32_t;
}

INT32 MockmmDlclose(VOID *handle)
{
    delete (int32_t *)handle;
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
class NpuSchedProcessorUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        MOCKER(mmDlopen).defaults().will(invoke(MockmmDlopen));
        MOCKER(mmDlclose).defaults().will(invoke(MockmmDlclose));
        MOCKER(mmDlsym).defaults().will(invoke(MockmmDlsym));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }
};


TEST_F(NpuSchedProcessorUTest, InitializeAndFinalize)
{
    void *handle = nullptr;
    MOCKER(mmDlopen).stubs().will(returnValue(handle)).then(invoke(&MockmmDlopen));
    NpuSchedProcessor npuSchedProcessor;
    int32_t initRet = npuSchedProcessor.Initialize(1);
    EXPECT_EQ(initRet, FLOW_FUNC_FAILED);
    void *stubNotFound = nullptr;
    MOCKER(mmDlsym).stubs().will(returnValue(stubNotFound)).then(invoke(MockmmDlsym));
    initRet = npuSchedProcessor.Initialize(1);
    EXPECT_EQ(initRet, FLOW_FUNC_FAILED);
    npuSchedProcessor.Finalize();

    initRet = npuSchedProcessor.Initialize(1);
    EXPECT_EQ(initRet, FLOW_FUNC_SUCCESS);
    npuSchedProcessor.Finalize();
}

TEST_F(NpuSchedProcessorUTest, LoadAndUnload)
{
    NpuSchedProcessor npuSchedProcessor;
    int32_t initRet = npuSchedProcessor.Initialize(1);
    EXPECT_EQ(initRet, FLOW_FUNC_SUCCESS);
    FlowFuncModelParam flowFuncModelParam{};
    QueueDevInfo tmpQueue{};
    tmpQueue.queue_id = 1;
    tmpQueue.device_type = 0;
    tmpQueue.device_id = 1;
    tmpQueue.logic_queue_id = 10;
    tmpQueue.is_proxy_queue = true;
    flowFuncModelParam.input_queues.emplace_back(tmpQueue);
    tmpQueue.queue_id = 2;
    flowFuncModelParam.output_queues.emplace_back(tmpQueue);
    FlowFuncModel flowModel(flowFuncModelParam);
    ModelQueueInfos modelQueueInfos;

    int32_t loadRet = npuSchedProcessor.LoadNpuSchedModel(flowModel, modelQueueInfos);
    EXPECT_EQ(loadRet, FLOW_FUNC_SUCCESS);
    ASSERT_EQ(modelQueueInfos.input_queues.size(), 1);
    EXPECT_EQ(modelQueueInfos.input_queues[0].queue_id, 100 + 1);
    ASSERT_EQ(modelQueueInfos.output_queues.size(), 1);
    EXPECT_EQ(modelQueueInfos.output_queues[0].queue_id, 100 + 2);
    npuSchedProcessor.Finalize();
}
}
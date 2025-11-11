/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <thread>
#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#define private public

#include "flow_func/flow_func_processor.h"
#include "flow_func/flow_func_config_manager.h"

#undef private
#include "flow_func/meta_flow_func.h"
#include "flow_func/meta_multi_func.h"
#include "flow_func/flow_func_manager.h"
#include "flow_func/flow_func_log.h"
#include "config/global_config.h"
#include "model/attr_value_impl.h"

#include "mmpa/mmpa_api.h"
#include "mockcpp/mockcpp.hpp"
#include "execute/flow_model_impl.h"
#include "common/inner_error_codes.h"
#include "utils/udf_test_helper.h"
#include "common/data_utils.h"
#include "common/scope_guard.h"
#include "toolchain/dump/udf_dump_manager.h"

namespace FlowFunc {
namespace {
class SingleFlowFuncStub : public MetaFlowFunc {
public:
    SingleFlowFuncStub() = default;

    ~SingleFlowFuncStub() override = default;

    int32_t Init() override
    {
        int64_t intValue = 0;
        auto ret = context_->GetAttr("not_exits_attr", intValue);
        EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_NOT_EXITS);
        FLOW_FUNC_RUN_LOG_INFO("SingleFlowFuncStub init");
        (void)context_->GetAttr("need_re_init_attr", needReInit_);
        if (needReInit_ && initTimes_ == 0) {
            ++initTimes_;
            FLOW_FUNC_RUN_LOG_ERROR("test need reinit");
            return FLOW_FUNC_ERR_INIT_AGAIN;
        }

        (void)context_->GetAttr("need_proc_pend_attr", needProcPend_);
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc(const std::vector<std::shared_ptr<FlowMsg>> &inputTensors) override
    {
        if (needProcPend_ && (procTimes_ == 0)) {
            ++procTimes_;
            context_->SetOutput(100, nullptr);
            return FLOW_FUNC_ERR_PROC_PENDING;
        }
        auto output = context_->AllocTensorMsgWithAlign({1}, TensorDataType::DT_INT64, 256);
        context_->SetOutput(0, output);
        return FLOW_FUNC_SUCCESS;
    }
private:
    bool needReInit_ = false;
    bool needProcPend_ = false;
    uint32_t initTimes_ = 0;
    uint32_t procTimes_ = 0;
};

class TestProcSlow : public MetaFlowFunc {
public:
    TestProcSlow() = default;

    ~TestProcSlow() override = default;

    int32_t Init() override
    {
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc(const std::vector<std::shared_ptr<FlowMsg>> &inputTensors) override
    {
        sleep(5);
        return FLOW_FUNC_ERR_PROC_PENDING;
    }
};

class MultiFlowFuncStub : public MetaMultiFunc {
public:
    MultiFlowFuncStub() = default;
    ~MultiFlowFuncStub() override = default;

    virtual int32_t Init(const std::shared_ptr<MetaParams> &params)
    {
        (void)params->GetAttr("need_re_init_attr", needReInit_);
        if (needReInit_ && initTimes_ == 0) {
            ++initTimes_;
            return FLOW_FUNC_ERR_INIT_AGAIN;
        }
        (void)params->GetAttr("need_proc_pend_attr", needProcPend_);
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc1(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs)
    {
        if (needProcPend_ && (procTimes_ == 0)) {
            ++procTimes_;
            return FLOW_FUNC_ERR_PROC_PENDING;
        }
        auto output = runContext->AllocTensorMsg({1}, TensorDataType::DT_INT64);
        runContext->SetOutput(0, output);
        procTimes_ = 0;
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc2(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs)
    {
        if (needProcPend_ && (procTimes_ == 0)) {
            ++procTimes_;
            return FLOW_FUNC_ERR_PROC_PENDING;
        }
        auto output = runContext->AllocTensorMsg({1}, TensorDataType::DT_INT64);
        runContext->SetOutput(0, output);
        procTimes_ = 0;
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc3(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsgQueue>> &inputMsgQueues)
    {
        if (needProcPend_ && (procTimes_ == 0)) {
            ++procTimes_;
            return FLOW_FUNC_ERR_PROC_PENDING;
        }
        auto output = runContext->AllocTensorMsg({1}, TensorDataType::DT_INT64);
        runContext->SetOutput(0, output);
        return FLOW_FUNC_SUCCESS;
    }

private:
    bool needReInit_ = false;
    bool needProcPend_ = false;
    uint32_t initTimes_ = 0;
    uint32_t procTimes_ = 0;
};

REGISTER_FLOW_FUNC("TestProcSlow", TestProcSlow);
REGISTER_FLOW_FUNC("flow_func_for_ut_normal", SingleFlowFuncStub);
FLOW_FUNC_REGISTRAR(MultiFlowFuncStub)
    .RegProcFunc("processor_ut_Proc1", &MultiFlowFuncStub::Proc1)
    .RegProcFunc("processor_ut_Proc2", &MultiFlowFuncStub::Proc2)
    .RegProcFunc("processor_ut_Proc3", &MultiFlowFuncStub::Proc3);

struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256];
    RuntimeTensorDesc tensorDesc;
    uint8_t data[1024];
};

int halMbufAllocExStub(uint64_t size, unsigned int align, unsigned long flag, int grp_id, Mbuf **mbuf)
{
    MbufImpl *mbufImpl = new (std::nothrow) MbufImpl();
    memset_s(mbufImpl, sizeof(MbufImpl), 0, sizeof(MbufImpl));
    mbufImpl->mbufSize = size;
    *mbuf = reinterpret_cast<Mbuf *>(mbufImpl);
    return DRV_ERROR_NONE;
}

int halMbufFreeStub(Mbuf *mbuf)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    delete mbufImpl;
    return DRV_ERROR_NONE;
}

int halMbufCopyRefStub(Mbuf *mbuf, Mbuf **newMbuf)
{
    MbufImpl *srcMbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    MbufImpl *newMbufImpl = new (std::nothrow) MbufImpl();
    memcpy_s(newMbufImpl, sizeof(MbufImpl), srcMbufImpl, sizeof(MbufImpl));
    *newMbuf = reinterpret_cast<Mbuf *>(newMbufImpl);
    return DRV_ERROR_NONE;
}

int halMbufGetBuffAddrStub(Mbuf *mbuf, void **buf)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *buf = &(mbufImpl->tensorDesc);
    return DRV_ERROR_NONE;
}

int halMbufGetBuffSizeStub(Mbuf *mbuf, uint64_t *totalSize)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *totalSize = mbufImpl->mbufSize;
    return DRV_ERROR_NONE;
}

int halMbufSetDataLenStub(Mbuf *mbuf, uint64_t len)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    mbufImpl->mbufSize = len;
    return DRV_ERROR_NONE;
}

int halMbufGetPrivInfoStub(Mbuf *mbuf, void **priv, unsigned int *size)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    // start from first byte.
    *priv = &mbufImpl->reserveHead;
    *size = 256;
    return DRV_ERROR_NONE;
}

int halMbufGetDataLenStub(Mbuf *mbuf, uint64_t *len)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *len = mbufImpl->mbufSize;
    return DRV_ERROR_NONE;
}

drvError_t halQueueDeQueueStub(unsigned int devId, unsigned int qid, void **mbuf)
{
    Mbuf *buf = nullptr;
    (void)halMbufAllocExStub(sizeof(RuntimeTensorDesc) + 1024, 0, 0, 0, &buf);
    *mbuf = buf;
    void *dataBuf = nullptr;
    halMbufGetBuffAddrStub(buf, &dataBuf);
    auto tensorDesc = static_cast<RuntimeTensorDesc *>(dataBuf);
    tensorDesc->dtype = static_cast<int64_t>(TensorDataType::DT_INT8);
    tensorDesc->shape[0] = 1;
    tensorDesc->shape[1] = 1024;
    return DRV_ERROR_NONE;
}

drvError_t halQueueEnQueueStub(unsigned int devId, unsigned int qid, void *mbuf)
{
    halMbufFreeStub(static_cast<Mbuf *>(mbuf));
    return DRV_ERROR_NONE;
}

int halMbufAllocStub(uint64_t size, Mbuf **mbuf)
{
    MbufImpl *mbufImpl = new (std::nothrow) MbufImpl();
    memset_s(mbufImpl, sizeof(MbufImpl), 0, sizeof(MbufImpl));
    mbufImpl->mbufSize = size;
    *mbuf = reinterpret_cast<Mbuf *>(mbufImpl);
    return DRV_ERROR_NONE;
}

drvError_t halQueueDeQueueBuffStub(unsigned int devId, unsigned int qid, struct buff_iovec *vector, int timeout)
{
    auto tensorDesc = static_cast<RuntimeTensorDesc *>(vector->ptr[0].iovec_base);
    tensorDesc->dtype = static_cast<int64_t>(TensorDataType::DT_INT8);
    tensorDesc->shape[0] = 1;
    tensorDesc->shape[1] = 1024;
    return DRV_ERROR_NONE;
}

drvError_t halQueuePeekStub(unsigned int devId, unsigned int qid, uint64_t *buf_len, int timeout)
{
    *buf_len = sizeof(RuntimeTensorDesc) + 1024;
    return DRV_ERROR_NONE;
}
}  // namespace
class FlowFuncProcessorUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        MOCKER(halMbufAllocEx).defaults().will(invoke(halMbufAllocExStub));
        MOCKER(halMbufFree).defaults().will(invoke(halMbufFreeStub));
        MOCKER(halMbufGetBuffAddr).defaults().will(invoke(halMbufGetBuffAddrStub));
        MOCKER(halMbufGetBuffSize).defaults().will(invoke(halMbufGetBuffSizeStub));
        MOCKER(halMbufSetDataLen).defaults().will(invoke(halMbufSetDataLenStub));
        MOCKER(halMbufGetPrivInfo).defaults().will(invoke(halMbufGetPrivInfoStub));
        MOCKER(halMbufGetDataLen).defaults().will(invoke(halMbufGetDataLenStub));
        MOCKER(halMbufCopyRef).defaults().will(invoke(halMbufCopyRefStub));
        MOCKER(halQueueDeQueue).defaults().will(invoke(halQueueDeQueueStub));
        MOCKER(halQueueEnQueue).defaults().will(invoke(halQueueEnQueueStub));
        MOCKER(halMbufAlloc).defaults().will(invoke(halMbufAllocStub));
        MOCKER(halQueuePeek).defaults().will(invoke(halQueuePeekStub));
        MOCKER(halQueueDeQueueBuff).defaults().will(invoke(halQueueDeQueueBuffStub));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        FlowFuncManager::Instance().Reset();
    }
};

TEST_F(FlowFuncProcessorUTest, flow_func_processor_lib_load_failed)
{
    std::string flowFuncName = "flow_func_processor_lib_load_failed";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    std::vector<QueueDevInfo> inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    std::vector<QueueDevInfo> allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    void *hanlde = nullptr;
    MOCKER(mmDlopen).stubs().will(returnValue(hanlde));
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    processor.SetInputAlignAttrs(100, 10000, false);

    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncProcessorUTest, flow_func_proecssor_not_register)
{
    std::string flowFuncName = "flow_func_proecssor_not_register";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), outputQueueIndexes.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncProcessorUTest, normal_test)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName2 = "processor_ut_Proc2";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2});
    std::vector<uint32_t> output1QueueIndexes = {0};
    std::vector<uint32_t> output2QueueIndexes = {1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, output1QueueIndexes);
    processor1.SetInputAlignAttrs(100, 10000, false);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    FlowFuncProcessor processor2(params, flowFuncName2, input2QueueInfos, allOutputQueueInfos, output2QueueIndexes);
    processor1.SetInputAlignAttrs(100, 10000, true);
    ret = processor2.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor2.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
    schRet = processor2.Schedule(0U);
    EXPECT_TRUE(schRet);
}

TEST_F(FlowFuncProcessorUTest, normal_stream_input_test)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName3 = "processor_ut_Proc3";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2});
    std::vector<uint32_t> output1QueueIndexes = {0};
    std::vector<uint32_t> output2QueueIndexes = {1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetStreamInputFuncNames({flowFuncName3});
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, output1QueueIndexes);
    processor1.SetInputAlignAttrs(100, 10000, false);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    FlowFuncProcessor processor2(params, flowFuncName3, input2QueueInfos, allOutputQueueInfos, output2QueueIndexes);
    ret = processor2.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor2.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
    schRet = processor2.Schedule(0U);
    EXPECT_TRUE(schRet);
    FlowFuncConfigManager::config_ = nullptr;
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetWorkerSchedGroupId(), 0);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetCurrentSchedGroupId(), 0);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetCurrentSchedThreadIdx(), 0);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetFlowMsgQueueSchedGroupId(), 0);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetWorkerNum(), 0);
    GlobalConfig::Instance().SetWorkerNum(2);
    FlowFuncConfigManager::SetConfig(
        std::shared_ptr<FlowFuncConfig>(&GlobalConfig::Instance(), [](FlowFuncConfig *) {}));
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetWorkerNum(), 2);
    schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
    schRet = processor2.Schedule(0U);
    EXPECT_TRUE(schRet);
}

TEST_F(FlowFuncProcessorUTest, normal_test_dummy_q)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> output1QueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({UINT32_MAX});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, output1QueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
}

TEST_F(FlowFuncProcessorUTest, single_func_re_init_and_proc_pend_test)
{
    std::string flowFuncName1 = "flow_func_for_ut_normal";
    std::string ppName = "re_init_and_proc_pend_pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto outputQueueInfos = UdfTestHelper::CreateQueueDevInfos({4});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size(), outputQueueInfos.size(), 0, 0));
    ff::udf::AttrValue protoAttr;
    protoAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(protoAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("need_re_init_attr", attrImpl);
    attrMap.emplace("need_proc_pend_attr", attrImpl);

    params->SetAttrMap(attrMap);
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, outputQueueInfos, outputQueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_ERR_INIT_AGAIN);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_FALSE(schRet);
    schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
}

TEST_F(FlowFuncProcessorUTest, multi_func_re_init_and_proc_pend_test)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName2 = "processor_ut_Proc2";
    std::string ppName = "re_init_and_proc_pend_pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2});
    std::vector<uint32_t> outputQueueIndexes = {4};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    ff::udf::AttrValue protoAttr;
    protoAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(protoAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("need_re_init_attr", attrImpl);
    attrMap.emplace("need_proc_pend_attr", attrImpl);

    params->SetAttrMap(attrMap);
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_ERR_INIT_AGAIN);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    FlowFuncProcessor processor2(params, flowFuncName2, input2QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    ret = processor2.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor2.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_FALSE(schRet);
    schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);

    schRet = processor2.Schedule(0U);
    EXPECT_FALSE(schRet);
    schRet = processor2.Schedule(0U);
    EXPECT_TRUE(schRet);
}

namespace {
int halMbufGetPrivInfoStubInvalid(Mbuf *mbuf, void **priv, unsigned int *size)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    // start from first byte.
    *priv = &mbufImpl->reserveHead;
    *size = 256 + 1;
    return DRV_ERROR_NONE;
}
}

TEST_F(FlowFuncProcessorUTest, copy_head_msg_failed)
{
    MOCKER(halMbufGetPrivInfo).stubs().will(invoke(halMbufGetPrivInfoStubInvalid));
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    void *buf = nullptr;
    halQueueDeQueue(0, 0, &buf);
    Mbuf *mbuf = static_cast<Mbuf *>(buf);
    std::vector<Mbuf *> data = {mbuf};
    processor.SetInputData(data);
    EXPECT_NE(processor.current_trans_id_, UINT64_MAX);
    EXPECT_FALSE(processor.status_ == FlowFuncProcessorStatus::kCallFlowFunc);
    if (data[0] != nullptr) {
        halMbufFreeStub(data[0]);
    }
}

TEST_F(FlowFuncProcessorUTest, set_output_null_tensor)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::vector<int64_t> shape = {0};
    TensorDataType dataType = TensorDataType::DT_INT32;
    auto mbufFlowMsg = MbufFlowMsg::AllocEmptyTensorMsg(0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto mbufTensor = mbufFlowMsg->GetTensor();
    EXPECT_EQ(mbufTensor, nullptr);
    processor.SetOutput(0, mbufFlowMsg);
    // for coverage
    processor.is_stream_input_ = true;
    auto mbufFlowMsg1 = MbufFlowMsg::AllocEmptyTensorMsg(0, {});
    EXPECT_NE(mbufFlowMsg1, nullptr);
    processor.SetOutput(0, mbufFlowMsg1);
}

TEST_F(FlowFuncProcessorUTest, set_input_null_tensor)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::vector<int64_t> shape = {0};
    TensorDataType dataType = TensorDataType::DT_INT32;
    auto mbufFlowMsg = MbufFlowMsg::AllocEmptyTensorMsg(0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto mbufTensor = mbufFlowMsg->GetTensor();
    EXPECT_EQ(mbufTensor, nullptr);
    Mbuf *mbuf = nullptr;
    halMbufCopyRef(mbufFlowMsg->GetMbuf(), &mbuf);
    std::vector<Mbuf *> data = {mbuf};
    processor.SetInputData(data);
}

TEST_F(FlowFuncProcessorUTest, publish_failed_republish_failed)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);

    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MOCKER(halQueueEnQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_FULL)).then(invoke(halQueueEnQueueStub));
    bool schRet = processor.Schedule(0U);
    EXPECT_TRUE(schRet);
}

TEST_F(FlowFuncProcessorUTest, dequeue_empty)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
}

TEST_F(FlowFuncProcessorUTest, dequeue_failed)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_FALSE(processor.IsOk());
}

TEST_F(FlowFuncProcessorUTest, publish_full)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MOCKER(halQueueEnQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_FULL));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
}

TEST_F(FlowFuncProcessorUTest, publish_failed)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MOCKER(halQueueEnQueue).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_FALSE(processor.IsOk());
}

// first wait not full, not full event come need reschedule
TEST_F(FlowFuncProcessorUTest, full_to_not_full_test_need_reschedule)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {0, 1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // first clear;
    processor.ClearNotFullEventFlag();
    auto needRetry = processor.CheckAndSetWaitNotFull();
    EXPECT_FALSE(needRetry);
    auto needReschedule = processor.FullToNotFull();
    EXPECT_TRUE(needReschedule);
}

// after clear not full event, then not full event come, check not full need retry
TEST_F(FlowFuncProcessorUTest, full_to_not_full_test_need_retry)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {0, 1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // first clear;
    processor.ClearNotFullEventFlag();
    auto needReschedule = processor.FullToNotFull();
    EXPECT_FALSE(needReschedule);
    auto needRetry = processor.CheckAndSetWaitNotFull();
    EXPECT_TRUE(needRetry);
}

TEST_F(FlowFuncProcessorUTest, full_to_not_full_test_no_need_retry)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {0, 1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // first clear;
    processor.ClearNotFullEventFlag();
    auto needRetry = processor.CheckAndSetWaitNotFull();
    EXPECT_FALSE(needRetry);
}

TEST_F(FlowFuncProcessorUTest, empty_to_not_empty_test_need_retry)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {0, 1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // first clear;
    processor.ClearNotEmptyEventFlag();
    auto needRetry = processor.CheckAndSetWaitNotEmpty();
    EXPECT_FALSE(needRetry);
}

TEST_F(FlowFuncProcessorUTest, empty_to_not_empty_test_no_need_retry)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {0, 1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // first clear;
    processor.ClearNotEmptyEventFlag();
    auto needReschedule = processor.EmptyToNotEmpty();
    EXPECT_FALSE(needReschedule);
    auto needRetry = processor.CheckAndSetWaitNotEmpty();
    EXPECT_TRUE(needRetry);
}

TEST_F(FlowFuncProcessorUTest, empty_to_not_empty_test_need_reschedule)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {0, 1};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3, 4});
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // first clear;
    processor.ClearNotEmptyEventFlag();
    auto needRetry = processor.CheckAndSetWaitNotEmpty();
    EXPECT_FALSE(needRetry);
    auto needReschedule = processor.EmptyToNotEmpty();
    EXPECT_TRUE(needReschedule);
}

TEST_F(FlowFuncProcessorUTest, with_invoked_model)
{
    std::string flowFuncName = "Proc2";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    std::unique_ptr<FlowModelImpl> impl(new(std::nothrow) FlowModelImpl(UdfTestHelper::CreateQueueDevInfos({3}),
        UdfTestHelper::CreateQueueDevInfos({4})));
    params->AddFlowModel("model_key", std::move(impl));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncProcessorUTest, scedule_parall_test)
{
    std::string flowFuncName1 = "TestProcSlow";
    std::string ppName = "TestProcSlow";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({4});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    ff::udf::AttrValue protoAttr;
    protoAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(protoAttr);
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::thread t1([&processor1](){
        bool schRet = processor1.Schedule(0U);
        EXPECT_TRUE(schRet);
    });

    std::thread t2([&processor1](){
        sleep(1);
        bool schRet = processor1.Schedule(0U);
        EXPECT_FALSE(schRet);
    });
    t1.join();
    t2.join();
}

TEST_F(FlowFuncProcessorUTest, normal_test_proxy)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName2 = "processor_ut_Proc2";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1}, Common::kDeviceTypeNpu, 1, true);
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2}, Common::kDeviceTypeNpu, 2, true);
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3}, Common::kDeviceTypeNpu, 3, true);

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
}

TEST_F(FlowFuncProcessorUTest, normal_test_proxy_dequeue_error)
{
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName2 = "processor_ut_Proc2";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1}, Common::kDeviceTypeNpu, 1, true);
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_FALSE(processor1.IsOk());
}

TEST_F(FlowFuncProcessorUTest, dump_data_with_null_executor_failed)
{
    UdfDumpManager::Instance().SetHostPid(9999);
    UdfDumpManager::Instance().EnableDump();
    UdfDumpManager::Instance().SetDumpPath("./");
    UdfDumpManager::Instance().SetDeviceId(0);
    EXPECT_EQ(UdfDumpManager::Instance().Init(), FLOW_FUNC_SUCCESS);
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName2 = "processor_ut_Proc2";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1}, Common::kDeviceTypeNpu, 1, true);
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2}, Common::kDeviceTypeNpu, 2, true);
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3}, Common::kDeviceTypeNpu, 3, true);

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
    UdfDumpManager::Instance().ClearDumpInfo();
}

TEST_F(FlowFuncProcessorUTest, dump_data_with_valid_executor_success)
{
    UdfDumpManager::Instance().SetHostPid(9999);
    UdfDumpManager::Instance().EnableDump();
    UdfDumpManager::Instance().SetDumpPath("./");
    UdfDumpManager::Instance().SetDeviceId(0);
    EXPECT_EQ(UdfDumpManager::Instance().Init(), FLOW_FUNC_SUCCESS);
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string flowFuncName2 = "processor_ut_Proc2";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1}, Common::kDeviceTypeNpu, 1, true);
    auto input2QueueInfos = UdfTestHelper::CreateQueueDevInfos({2}, Common::kDeviceTypeNpu, 2, true);
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3}, Common::kDeviceTypeNpu, 3, true);
    auto asyncExecutor = std::make_shared<AsyncExecutor>("test_th_", 1);
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size() + input2QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos,
                                 outputQueueIndexes, asyncExecutor);
    auto ret = processor1.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor1.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    bool schRet = processor1.Schedule(0U);
    EXPECT_TRUE(schRet);
    processor1.DumpOutputData("name", 0, nullptr, 0);
    asyncExecutor.reset();
    UdfDumpManager::Instance().ClearDumpInfo();
}

TEST_F(FlowFuncProcessorUTest, set_input_not_aligned)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {3};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    processor1.CreateRunContext(0);
    std::vector<Mbuf *> data(2);
    ScopeGuard guard([&data]() {
        for (auto &buf:data) {
            if (buf != nullptr) {
                halMbufFree(buf);
                buf = nullptr;
            }
        }
    });

    halMbufAlloc(1028, &data[0]);
    halMbufSetDataLen(data[0], 1028);
    MbufImpl *mbufImpl = (MbufImpl *)data[0];
    processor1.SetInputData(data);
    ASSERT_NE(processor1.input_data_[1], nullptr);
    EXPECT_EQ(processor1.input_data_[1]->GetRetCode(), FLOW_FUNC_ERR_DATA_ALIGN_FAILED);
    processor1.SendEventToExecutor(UdfEvent::kEventIdFlowFuncReportStatus, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncProcessorUTest, NeedReplenishSchedule_status_check)
{
    std::string flowFuncName1 = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto input1QueueInfos = UdfTestHelper::CreateQueueDevInfos({1, 2});
    std::vector<uint32_t> outputQueueIndexes = {3};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, input1QueueInfos.size(),
            allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor1(params, flowFuncName1, input1QueueInfos, allOutputQueueInfos, outputQueueIndexes);
    processor1.CreateRunContext(0);
    EXPECT_FALSE(processor1.NeedReplenishSchedule());
    processor1.status_ = FlowFuncProcessorStatus::kPrepareInputData;
    EXPECT_FALSE(processor1.NeedReplenishSchedule());
    auto overTime = std::chrono::milliseconds(100);
    processor1.last_schedule_time_ = std::chrono::steady_clock::now() - overTime;
    EXPECT_FALSE(processor1.NeedReplenishSchedule());
    overTime = std::chrono::milliseconds(3000);
    processor1.last_schedule_time_ = std::chrono::steady_clock::now() - overTime;
    EXPECT_TRUE(processor1.NeedReplenishSchedule());
}

TEST_F(FlowFuncProcessorUTest, schedule_when_suspend)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    processor.SetClearAndSuspend();
    EXPECT_TRUE(processor.try_clear_and_suspend_);

    processor.status_ = FlowFuncProcessorStatus::kReady;
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
    EXPECT_TRUE(processor.cache_output_data_.empty());
    processor.ReleaseFuncWrapper();
    EXPECT_EQ(processor.func_wrapper_, nullptr);

    EXPECT_TRUE(processor.input_data_.empty());
    EXPECT_EQ(processor.wait_schedule_flag_, false);
    EXPECT_EQ(processor.input_ready_times_, 0);
    EXPECT_EQ(processor.call_flow_func_times_, 0);
    EXPECT_EQ(processor.schedule_finish_times_, 0);
    EXPECT_FALSE(processor.try_clear_and_suspend_);
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kSuspend);

    schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
    status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kSuspend);
}

TEST_F(FlowFuncProcessorUTest, stream_input_processor_schedule_when_suspend)
{
    std::string flowFuncName = "processor_ut_Proc3";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetStreamInputFuncNames({flowFuncName});
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    processor.SetClearAndSuspend();
    EXPECT_TRUE(processor.try_clear_and_suspend_);

    processor.status_ = FlowFuncProcessorStatus::kReady;
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kSuspend);
}

TEST_F(FlowFuncProcessorUTest, schedule_when_recover_not_support_reset_state)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // not support reset state, func wrapper will be set null after suspend.
    // status will change to init flow func after recover
    processor.ReleaseFuncWrapper();
    processor.SetClearAndRecover();
    EXPECT_TRUE(processor.try_clear_and_recover_);
    processor.status_ = FlowFuncProcessorStatus::kSuspend;
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kInitFlowFunc);
    EXPECT_FALSE(processor.try_clear_and_recover_);
}

TEST_F(FlowFuncProcessorUTest, schedule_when_recover_support_reset_state)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // support reset state, status will change to ready
    processor.SetClearAndRecover();
    EXPECT_TRUE(processor.try_clear_and_recover_);
    processor.status_ = FlowFuncProcessorStatus::kSuspend;
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_TRUE(processor.IsOk());
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kReady);
    EXPECT_FALSE(processor.try_clear_and_recover_);
}
TEST_F(FlowFuncProcessorUTest, pre_check_failed)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});

    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    processor.SetClearAndRecover();
    EXPECT_TRUE(processor.try_clear_and_recover_);
    processor.status_ = FlowFuncProcessorStatus::kSuspend;
    processor.SetClearAndSuspend();
    EXPECT_TRUE(processor.try_clear_and_recover_);
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    bool schRet = processor.Schedule(0U);
    EXPECT_FALSE(schRet);
    EXPECT_FALSE(processor.IsOk());
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kProcError);
}

TEST_F(FlowFuncProcessorUTest, proc_call_func_err)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    processor.ProcCallFlowFuncFailed();
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kProcError);
    processor.SetClearAndSuspend();
    processor.ProcCallFlowFuncFailed();
    status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kSuspend);
    EXPECT_EQ(processor.try_clear_and_suspend_, false);
}

TEST_F(FlowFuncProcessorUTest, call_flow_func_proc_exp)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetScope("World");
    params->SetEnableRaiseException(true);
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    processor.align_max_cache_num_ = 10;
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    processor.status_ == FlowFuncProcessorStatus::kCallFlowFunc;
    processor.CallFlowFuncProcExp();

    UdfExceptionInfo exceptionInfo{};
    const uint32_t privSize = 256;
    MbufHeadMsg *headMsg = reinterpret_cast<MbufHeadMsg *>(exceptionInfo.exp_context + privSize - sizeof(MbufHeadMsg));
    headMsg->trans_id = 1;
    exceptionInfo.exp_code = -1;
    exceptionInfo.exp_context_size = privSize;
    exceptionInfo.trans_id = headMsg->trans_id;
    exceptionInfo.user_context_id = 100;
    processor.RecordExceptionInfo(exceptionInfo);

    UdfExceptionInfo exceptionInfo2{};
    MbufHeadMsg *headMsg1 = reinterpret_cast<MbufHeadMsg *>(exceptionInfo2.exp_context + privSize - sizeof(MbufHeadMsg));
    headMsg1->trans_id = 100;
    exceptionInfo2.exp_code = -1;
    exceptionInfo2.exp_context_size = privSize;
    exceptionInfo2.trans_id = headMsg1->trans_id;
    exceptionInfo2.user_context_id = 100;
    processor.RecordExceptionInfo(exceptionInfo2);

    processor.RecordDeleteException(0);
    processor.RecordDeleteException(1);
    processor.RecordDeleteException(2);
    processor.CallFlowFuncProcExp();
    EXPECT_EQ(processor.trans_id_to_exception_infos_.size(), 0);
}

TEST_F(FlowFuncProcessorUTest, call_flow_func_proc_exp_failed_head_invalid)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetScope("World");
    params->SetEnableRaiseException(true);
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    processor.align_max_cache_num_ = 10;
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    processor.status_ == FlowFuncProcessorStatus::kCallFlowFunc;

    UdfExceptionInfo exceptionInfo{};
    const uint32_t privSize = 256;
    MbufHeadMsg *headMsg = reinterpret_cast<MbufHeadMsg *>(exceptionInfo.exp_context + privSize - sizeof(MbufHeadMsg));
    headMsg->trans_id = 1;
    exceptionInfo.exp_code = -1;
    // invalid length
    exceptionInfo.exp_context_size = 1024;
    exceptionInfo.trans_id = headMsg->trans_id;
    exceptionInfo.user_context_id = 100;
    processor.RecordExceptionInfo(exceptionInfo);

    processor.CallFlowFuncProcExp();
    EXPECT_EQ(processor.trans_id_to_exception_infos_.size(), 1);
    auto status = processor.status_;
    EXPECT_EQ(status, FlowFuncProcessorStatus::kProcError);
}

TEST_F(FlowFuncProcessorUTest, write_status_queue_failed_no_enable)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetScope("World");
    params->SetEnableRaiseException(false);
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ReportExceptionMbufGenFunc  mbufGenFunc = [this](const std::string &currentScope, 
                                                     const UdfExceptionInfo &exceptionInfo,
                                                     Mbuf *&mbufToGenerate) -> int32_t {
        return FLOW_FUNC_SUCCESS;
    };
    ret = processor.WriteStatusOutputQueue(1, mbufGenFunc);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncProcessorUTest, write_status_queue_failed_without_input)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, 0, allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetScope("World");
    params->SetEnableRaiseException(true);
    FlowFuncProcessor processor(params, flowFuncName, {}, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ReportExceptionMbufGenFunc  mbufGenFunc = [this](const std::string &currentScope, 
                                                     const UdfExceptionInfo &exceptionInfo,
                                                     Mbuf *&mbufToGenerate) -> int32_t {
        return FLOW_FUNC_SUCCESS;
    };
    ret = processor.WriteStatusOutputQueue(1, mbufGenFunc);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncProcessorUTest, write_status_queue_failed_get_empty_exp)
{
    std::string flowFuncName = "processor_ut_Proc1";
    std::string ppName = "pp0";
    std::string libPath = "/xxx";
    auto inputQueueInfos = UdfTestHelper::CreateQueueDevInfos({1});
    std::vector<uint32_t> outputQueueIndexes = {0};
    auto allOutputQueueInfos = UdfTestHelper::CreateQueueDevInfos({2, 3});
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufFree).defaults().will(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowFuncParams> params(
        new(std::nothrow) FlowFuncParams(ppName, inputQueueInfos.size(), allOutputQueueInfos.size(), 0, 0));
    params->SetInstanceName(ppName + "@0_1_1@0@0");
    params->SetScope("World");
    params->SetEnableRaiseException(true);
    FlowFuncProcessor processor(params, flowFuncName, inputQueueInfos, allOutputQueueInfos, outputQueueIndexes);
    auto ret = processor.Init(0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = processor.InitFlowFunc();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ReportExceptionMbufGenFunc  mbufGenFunc = [this](const std::string &currentScope, 
                                                     const UdfExceptionInfo &exceptionInfo,
                                                     Mbuf *&mbufToGenerate) -> int32_t {
        return FLOW_FUNC_SUCCESS;
    };
    ret = processor.WriteStatusOutputQueue(1, mbufGenFunc);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}
}  // namespace FlowFunc

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "flow_func/flow_func_manager.h"
#include "flow_func/flow_func_params.h"
#include "flow_func/flow_func_run_context.h"
#include "model/attr_value_impl.h"
#include "utils/udf_utils.h"

namespace FlowFunc {
namespace {
class FlowFuncStub : public MetaFlowFunc {
public:
    FlowFuncStub() = default;

    ~FlowFuncStub() override = default;

    int32_t Init() override
    {
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc(const std::vector<std::shared_ptr<FlowMsg>> &inputTensors) override
    {
        return FLOW_FUNC_SUCCESS;
    }
};

class MultiFlowFuncStub : public MetaMultiFunc {
public:
    MultiFlowFuncStub() = default;
    ~MultiFlowFuncStub() override = default;

    int32_t Proc1(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs)
    {
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc2(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs)
    {
        return FLOW_FUNC_SUCCESS;
    }
};

REGISTER_FLOW_FUNC("Register_success_stub", FlowFuncStub);
FLOW_FUNC_REGISTRAR(MultiFlowFuncStub)
    .RegProcFunc("Proc1", &MultiFlowFuncStub::Proc1)
    .RegProcFunc("Proc2", &MultiFlowFuncStub::Proc2);
}
class FlowFuncManagerSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
    }

    virtual void TearDown()
    {
    }
};

TEST_F(FlowFuncManagerSTest, register_func_name_null)
{
    auto func = []() -> std::shared_ptr<MetaFlowFunc> {
        return nullptr;
    };
    auto ret = RegisterFlowFunc(nullptr, func);
    EXPECT_FALSE(ret);
}

TEST_F(FlowFuncManagerSTest, register_func_null)
{
    auto ret = RegisterFlowFunc("test_func_null", nullptr);
    EXPECT_FALSE(ret);
}

TEST_F(FlowFuncManagerSTest, not_register)
{
    FlowFuncManager &instance = FlowFuncManager::Instance();
    std::string instanceName = "pp0";
    auto flowFuncWrapper = instance.GetFlowFuncWrapper("not_exit_flow_func", instanceName);
    EXPECT_EQ(flowFuncWrapper, nullptr);
}

TEST_F(FlowFuncManagerSTest, Register_success)
{
    FlowFuncManager &instance = FlowFuncManager::Instance();
    std::string instanceName = "pp0";
    auto flowFuncWrapper = instance.GetFlowFuncWrapper("Register_success_stub", instanceName);
    EXPECT_NE(flowFuncWrapper, nullptr);
}

TEST_F(FlowFuncManagerSTest, single_func_register_failed)
{
    FlowFuncManager &instance = FlowFuncManager::Instance();
    std::string instanceName = "pp0";
    auto singleFuncWrapper = instance.GetFlowFuncWrapper("non_exist_success_stub", instanceName);
    EXPECT_EQ(singleFuncWrapper, nullptr);
}

TEST_F(FlowFuncManagerSTest, single_func_register_success)
{
    FlowFuncManager &instance = FlowFuncManager::Instance();
    std::string instanceName = "pp0";
    auto singleFuncWrapper = instance.GetFlowFuncWrapper("Register_success_stub", instanceName);
    EXPECT_NE(singleFuncWrapper, nullptr);
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams(instanceName, 1, 1, 0, 0));
    std::shared_ptr<FlowFuncRunContext> runContext(new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    int32_t ret = singleFuncWrapper->Init(flowFuncParam, runContext);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    const std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    ret = singleFuncWrapper->Proc({inputMsgs});
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncManagerSTest, MultiFuncRegister_success)
{
    FlowFuncManager &instance = FlowFuncManager::Instance();
    std::string instanceName = "pp0";
    auto multiFuncWrapper = instance.GetFlowFuncWrapper("Proc1", instanceName);
    EXPECT_NE(multiFuncWrapper, nullptr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    ff::udf::AttrValue dataType;
    dataType.set_type((uint32_t)TensorDataType::DT_UINT32);
    auto dataTypeAttr = std::make_shared<AttrValueImpl>(dataType);
    attrs["out_type"] = dataTypeAttr;
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams(instanceName, 1, 1, 0, 0));
    flowFuncParam->SetAttrMap(attrs);
    std::shared_ptr<FlowFuncRunContext> runContext(new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    int32_t ret = multiFuncWrapper->Init(flowFuncParam, runContext);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}
}
/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#define private public
#include "model/flow_func_model.h"
#undef private
#include "ff_udf_def.pb.h"
#include "ff_deployer.pb.h"
#include "utils/udf_utils.h"
#include "mmpa/mmpa_api.h"
#include "config/global_config.h"

namespace FlowFunc {
class FlowFuncModelSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        CreateModelDir();
        std::string cmd =
            "cd " + GetUdfModelPath() + "; mkdir release; cd release; touch libudf.so; tar -zcf release.tar.gz *";
        (void)system(cmd.c_str());
    }

    virtual void TearDown()
    {
        DeleteModelDir();
        GlobalMockObject::verify();
    }
};

TEST_F(FlowFuncModelSTest, normal)
{
    std::map<AscendString, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue attrStr;
    AscendString attrVal("attrValue");
    attrStr.set_s(attrVal.GetString());
    attrs["attrName"] = attrStr;
    std::string batchModelPath = CreateBatchModels(2, "flow_func", attrs);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 2);
    for (auto &model:models) {
        EXPECT_FALSE(model->GetFlowFuncName().empty());
        EXPECT_FALSE(model->GetLibPath().empty());
        EXPECT_FALSE(model->GetNodeAttrMap().empty());
        EXPECT_FALSE(model->GetInputQueues().empty());
        EXPECT_FALSE(model->GetOutputQueues().empty());
        EXPECT_EQ(model->model_esched_process_priority_, kUserUnsetESchedPriority);
        EXPECT_EQ(model->model_esched_event_priority_, kUserUnsetESchedPriority);
        const auto &attrMap = model->GetNodeAttrMap();
        EXPECT_FALSE(attrMap.empty());
        auto attrIter = attrMap.find("attrName");
        EXPECT_TRUE(attrIter != attrMap.end());
        AscendString sVal;
        auto ret = attrIter->second->GetVal(sVal);
        EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
        EXPECT_EQ(sVal, attrVal);
        int64_t intVal = 0;
        ret = attrIter->second->GetVal(intVal);
        EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
    }
}

TEST_F(FlowFuncModelSTest, invalid_buf_cfg)
{
    std::map<AscendString, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue attrStr;
    AscendString attrVal("attrValue");
    attrStr.set_s(attrVal.GetString());
    attrs["attrName"] = attrStr;
    // 配置中size有0值
    BufferConfigItem cfg0 = {2 * 1024 * 1024, 0, 8 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // totalSize小于maxBufferSize
    cfg0 = {2 * 1024 * 1024, 0, 8 * 1024, "normal"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // normal类型totalSize不是4K的倍数
    cfg0 = {2 * 1024, 256, 256, "normal"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // huge类型totalsize不是2M的倍数
    cfg0 = {1 * 1024 * 1024, 256, 8 * 1024, "huge"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // pageType不在有效范围内
    cfg0 = {64 * 1024 * 1024, 256, 8 * 1024, "dvpp"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // blksize不是2^n
    cfg0 = {64 * 1024 * 1024, 258, 8 * 1024, "normal"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // blksize超过2M
    cfg0 = {64 * 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024, "normal"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // blksize不能被total size 整除
    cfg0 = {64 * 1024 * 1024 + 4 * 1024, 8 * 1024, 8 * 1024 * 1024, "normal"};
    batchModelPath = CreateBatchModels(2, "flow_func", attrs, false, {}, {}, {cfg0});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelSTest, normal_built_in)
{
    std::map<AscendString, ff::udf::AttrValue> modelAttrs;
    ff::udf::AttrValue attrStr;
    AscendString attrName("attrName");
    AscendString attrVal("attrValue");
    attrStr.set_s(attrVal.GetString());
    modelAttrs[attrName] = attrStr;
    ff::udf::AttrValue visibleAttr;
    visibleAttr.set_b(false);
    modelAttrs["_dflow_visible_device_enable"] = visibleAttr;
    ff::udf::AttrValue visibleAttr1;
    visibleAttr1.set_s("test_df_scope");
    modelAttrs["_dflow_data_flow_scope"] = visibleAttr1;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateBatchModels(2, "flow_func", modelAttrs, true, attrs);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 2);
    for (auto &model:models) {
        EXPECT_FALSE(model->GetFlowFuncName().empty());
        EXPECT_FALSE(model->GetLibPath().empty());
        EXPECT_FALSE(model->GetNodeAttrMap().empty());
        EXPECT_FALSE(model->GetInputQueues().empty());
        EXPECT_FALSE(model->GetOutputQueues().empty());
        EXPECT_EQ(model->model_esched_process_priority_, 0);
        EXPECT_EQ(model->model_esched_event_priority_, 2);
        const auto &attrMap = model->GetNodeAttrMap();
        EXPECT_FALSE(attrMap.empty());
        auto attrIter = attrMap.find("attrName");
        EXPECT_TRUE(attrIter != attrMap.end());
        AscendString sVal;
        auto ret = attrIter->second->GetVal(sVal);
        EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
        EXPECT_EQ(sVal, attrVal);
        int64_t intVal = 0;
        ret = attrIter->second->GetVal(intVal);
        EXPECT_EQ(ret, FLOW_FUNC_ERR_ATTR_TYPE_MISMATCH);
    }
}

TEST_F(FlowFuncModelSTest, file_not_exit)
{
    auto models = FlowFuncModel::ParseModels("./not_exit_path");
    EXPECT_TRUE(models.empty());
}

TEST_F(FlowFuncModelSTest, parse_process_priority_failed)
{
    std::map<AscendString, ff::udf::AttrValue> modelAttrs;
    ff::udf::AttrValue attrStr;
    AscendString attrName("attrName");
    AscendString attrVal("attrValue");
    attrStr.set_s(attrVal.GetString());
    modelAttrs[attrName] = attrStr;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = std::to_string(INT64_MAX);
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateBatchModels(2, "flow_func", modelAttrs, true, attrs);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelSTest, parse_event_priority_failed)
{
    std::map<AscendString, ff::udf::AttrValue> modelAttrs;
    ff::udf::AttrValue attrStr;
    AscendString attrName("attrName");
    AscendString attrVal("attrValue");
    attrStr.set_s(attrVal.GetString());
    modelAttrs[attrName] = attrStr;
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "afdasdfa;lk";
    std::string batchModelPath = CreateBatchModels(2, "flow_func", modelAttrs, true, attrs);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelSTest, normal_function_compile)
{
    std::string withReleasePkgModelPath = CreateModelsWithReleasePkg(1, "flow_func", GetUdfModelPath());
    auto models = FlowFuncModel::ParseModels(withReleasePkgModelPath);
    EXPECT_EQ(models.size(), 1);
    EXPECT_EQ(models[0]->GetWorkPath(), GetUdfModelPath() + "flow_func_0.proto_dir");
}

TEST_F(FlowFuncModelSTest, visible_device_enable_success)
{
    std::map<AscendString, ff::udf::AttrValue> modelAttrs;
    ff::udf::AttrValue visibleAttr;
    visibleAttr.set_b(true);
    modelAttrs["_dflow_visible_device_enable"] = visibleAttr;
    std::string batchModelPath = CreateBatchModels(2, "flow_func", modelAttrs, true, {});
    auto phyDeviceIdBk = GlobalConfig::Instance().GetPhyDeviceId();
    GlobalConfig::Instance().SetPhyDeviceId(0);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 2);
    auto visibleDevices = getenv("ASCEND_RT_VISIBLE_DEVICES");
    EXPECT_NE(visibleDevices, nullptr);
    unsetenv("ASCEND_RT_VISIBLE_DEVICES");
    GlobalConfig::Instance().SetPhyDeviceId(phyDeviceIdBk);
}

TEST_F(FlowFuncModelSTest, visible_device_enable_failed)
{
    std::map<AscendString, ff::udf::AttrValue> modelAttrs;
    ff::udf::AttrValue visibleAttr;
    visibleAttr.set_b(true);
    modelAttrs["_dflow_visible_device_enable"] = visibleAttr;
    std::string batchModelPath = CreateBatchModels(2, "flow_func", modelAttrs, true, {});
    // not support -1
    auto phyDeviceIdBk = GlobalConfig::Instance().GetPhyDeviceId();
    GlobalConfig::Instance().SetPhyDeviceId(-1);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // invalid type
    visibleAttr.set_s("true");
    modelAttrs["_dflow_visible_device_enable"] = visibleAttr;
    batchModelPath = CreateBatchModels(2, "flow_func", modelAttrs, true, {});
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
    GlobalConfig::Instance().SetPhyDeviceId(phyDeviceIdBk);
}

TEST_F(FlowFuncModelSTest, set_data_flow_scope_failed)
{
    std::map<AscendString, ff::udf::AttrValue> attrMap;
    ff::udf::AttrValue visibleAttr;

    // invalid type
    visibleAttr.set_b(true);
    attrMap["_dflow_data_flow_scope"] = visibleAttr;
    std::string batchModelPath = CreateBatchModels(2, "flow_func", attrMap, true, {});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}
}
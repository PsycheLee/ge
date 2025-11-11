/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "ascend_hal.h"
#include "fstream"
#include "mmpa/mmpa_api.h"
#define private public
#include "model/flow_func_model.h"
#include "config/global_config.h"
#undef private
#include "ff_udf_def.pb.h"
#include "ff_deployer.pb.h"
#include "flow_func/mbuf_flow_msg.h"

extern int32_t FlowFuncTestMain(int32_t argc, char *argv[]);
namespace FlowFunc {
namespace {
const std::string g_udfModelPath = "./udf_models/";
struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256];
    RuntimeTensorDesc tensorDesc;
    uint8_t data[1024];
};
int halMbufAllocStub(uint64_t size, Mbuf **mbuf)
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
int halMbufGetBuffAddrStub(Mbuf *mbuf, void **buf)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *buf = &(mbufImpl->tensorDesc);
    return DRV_ERROR_NONE;
}
int halMbufGetBuffSizeStub(Mbuf *mbuf, uint64_t *total_size)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *total_size = mbufImpl->mbufSize;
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

int halMbufAllocExStub(uint64_t size, unsigned int align, unsigned long flag, int grp_id, Mbuf **mbuf)
{
    MbufImpl *mbufImpl = new (std::nothrow) MbufImpl();
    memset_s(mbufImpl, sizeof(MbufImpl), 0, sizeof(MbufImpl));
    mbufImpl->mbufSize = size;
    *mbuf = reinterpret_cast<Mbuf *>(mbufImpl);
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
}
class FlowFuncModelUTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        mmMkdir(g_udfModelPath.c_str(), 0700);
        std::string cmd =
            "cd " + g_udfModelPath + "; mkdir release; cd release; touch libudf.so; tar -zcf release.tar.gz *";
        (void)system(cmd.c_str());
    }

    static void TearDownTestCase()
    {
        mmRmdir(g_udfModelPath.c_str());
    }

    virtual void SetUp()
    {
        backIsOnDevice_ = GlobalConfig::Instance().IsOnDevice();
        MOCKER(halMbufFree).defaults().will(invoke(halMbufFreeStub));
        MOCKER(halMbufGetBuffAddr).defaults().will(invoke(halMbufGetBuffAddrStub));
        MOCKER(halMbufGetBuffSize).defaults().will(invoke(halMbufGetBuffSizeStub));
        MOCKER(halMbufSetDataLen).defaults().will(invoke(halMbufSetDataLenStub));
        MOCKER(halMbufGetPrivInfo).defaults().will(invoke(halMbufGetPrivInfoStub));
        MOCKER(halMbufGetDataLen).defaults().will(invoke(halMbufGetDataLenStub));
        MOCKER(halMbufAlloc).defaults().will(invoke(halMbufAllocStub));
        MOCKER(halQueueEnQueue).defaults().will(invoke(halQueueEnQueueStub));
    }

    virtual void TearDown()
    {
        for (const auto &delFile : delFileList) {
            unlink(delFile.c_str());
        }
        delFileList.clear();
        GlobalMockObject::verify();
        GlobalConfig::on_device_ = backIsOnDevice_;
    }

    std::string CreateBatchModelsWithAttr(int32_t modelNum,
                                          std::map<std::string, ff::udf::AttrValue> attrMap,
                                          const bool isBuiltIn = false,
                                          const std::map<std::string, std::string> attrs = {},
                                          const std::string scope = "", const bool enableExp = false,
                                          const std::vector<BufferConfigItem> &bufCfg = {},
                                          bool stream_input = false)
    {
        uint32_t groupIdx = 0;
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        std::vector<std::string> modelList;
        modelList.reserve(modelNum);
        for (int32_t i = 0; i < modelNum; ++i) {
            ff::udf::UdfModelDef modelDef;
            std::string flowFuncName("flow_func_");
            flowFuncName.append(std::to_string(i));
            CreateUdfModel(modelDef, flowFuncName, attrMap, isBuiltIn, bufCfg, stream_input);
            std::string path(g_udfModelPath + flowFuncName + ".proto");
            WriteProto(modelDef, path);
            modelList.emplace_back(path);

            auto model = batchLoadModelReq.add_models();
            model->set_model_path(path);
            model->set_scope(scope);
            model->set_enable_exception_catch(enableExp);
            auto model_queues_attr = model->mutable_model_queues_attrs();
            auto input_queue_attr = model_queues_attr->add_input_queues_attrs();
            input_queue_attr->set_device_id(0);
            input_queue_attr->set_device_type(0);
            input_queue_attr->set_queue_id(groupIdx++);

            auto output_queue_attr = model_queues_attr->add_output_queues_attrs();
            output_queue_attr->set_device_id(0);
            output_queue_attr->set_device_type(0);
            output_queue_attr->set_queue_id(groupIdx++);
            auto modelAttrs = model->mutable_attrs();
            for (const auto &attr : attrs) {
                (*modelAttrs)[attr.first] = attr.second;
            }
            auto input_align_attr = model->mutable_input_align_attrs();
            input_align_attr->set_align_max_cache_num(100);
            input_align_attr->set_align_timeout(3000);
            input_align_attr->set_drop_when_not_align(false);
            delFileList.emplace_back(path);
            if (enableExp) {
                auto status_queues = model->mutable_status_queues();
                auto status_output_queue_attr = status_queues->add_output_queues_attrs();
                status_output_queue_attr->set_device_id(0);
                status_output_queue_attr->set_device_type(0);
                status_output_queue_attr->set_queue_id(groupIdx++);
            }
        }

        std::string batchModelPath(g_udfModelPath + "batch_model.proto");
        WriteProto(batchLoadModelReq, batchModelPath);
        delFileList.emplace_back(batchModelPath);
        return batchModelPath;
    }

    std::string CreateBatchModels(int32_t modelNum, const bool isBuiltIn = false,
                                  const std::map<std::string, std::string> attrs = {},
                                  const std::string scope = "", const bool enableExp = false,
                                  const std::vector<BufferConfigItem> &bufCfg = {},
                                  bool stream_input = false)
    {
        std::map<std::string, ff::udf::AttrValue> attrMap;
        ff::udf::AttrValue attrStr;
        attrStr.set_s("attrValue");
        attrMap["attrName"] = attrStr;
        ff::udf::AttrValue visibleAttr;
        visibleAttr.set_b(false);
        attrMap["_dflow_visible_device_enable"] = visibleAttr;
        ff::udf::AttrValue visibleAttr1;
        visibleAttr1.set_s("test_scope");
        attrMap["_dflow_data_flow_scope"] = visibleAttr1;
        ff::udf::AttrValue visibleAttr2;
        visibleAttr2.mutable_array()->add_s("test_invoked_socpe");
        attrMap["_dflow_data_flow_invoked_scopes"] = visibleAttr2;
        return CreateBatchModelsWithAttr(modelNum, attrMap, isBuiltIn, attrs,
                                         scope, enableExp, bufCfg, stream_input);
    }

    std::string CreateModelWithInvokedModel(int32_t modelNum, int32_t queue_device_id = 0,
        int32_t queue_device_type = 0, bool duplicateInvokeQueue = false)
    {
        uint32_t queueId = 0;
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        std::vector<std::string> modelList;
        modelList.reserve(modelNum);
        for (int32_t i = 0; i < modelNum; ++i) {
            ff::udf::UdfModelDef modelDef;
            std::string flowFuncName("flow_func_");
            flowFuncName.append(std::to_string(i));
            std::map<std::string, ff::udf::AttrValue> attrMap;
            ff::udf::AttrValue attrStr;
            attrStr.set_s("attrValue");
            attrMap["attrName"] = attrStr;
            ff::udf::AttrValue visibleAttr;
            visibleAttr.set_b(false);
            attrMap["_dflow_visible_device_enable"] = visibleAttr;
            CreateUdfModel(modelDef, flowFuncName, attrMap, false);
            std::string path(g_udfModelPath + flowFuncName + ".proto");
            WriteProto(modelDef, path);
            modelList.emplace_back(path);

            auto model = batchLoadModelReq.add_models();
            model->set_model_path(path);
            auto model_queues_attr = model->mutable_model_queues_attrs();
            auto input_queue_attr = model_queues_attr->add_input_queues_attrs();
            input_queue_attr->set_device_id(queue_device_id);
            input_queue_attr->set_device_type(queue_device_type);
            input_queue_attr->set_queue_id(queueId++);

            auto output_queue_attr = model_queues_attr->add_output_queues_attrs();
            output_queue_attr->set_device_id(queue_device_id);
            output_queue_attr->set_device_type(queue_device_type);
            output_queue_attr->set_queue_id(queueId++);

            model->set_is_dynamic_sched(true);
            model->set_need_report_status(true);
            auto status_queues = model->mutable_status_queues();
            auto status_output_queue_attr = status_queues->add_output_queues_attrs();
            status_output_queue_attr->set_device_id(queue_device_id);
            status_output_queue_attr->set_device_type(queue_device_type);
            status_output_queue_attr->set_queue_id(queueId++);

            auto invokedModelMap = model->mutable_invoked_model_queues_attrs();
            ff::deployer::ExecutorRequest_ModelQueuesAttrs invokeModelQueueAttrs;
            int32_t invokeQueueId = 1001;
            if (!duplicateInvokeQueue) {
                for (int32_t j = 1; j <= 2; ++j) {
                    auto invokeInputAttr = invokeModelQueueAttrs.add_input_queues_attrs();
                    invokeInputAttr->set_device_id(queue_device_id);
                    invokeInputAttr->set_device_type(queue_device_type);
                    invokeInputAttr->set_queue_id(invokeQueueId++);
                }
            } else {
                auto invokeInputAttr = invokeModelQueueAttrs.add_input_queues_attrs();
                invokeInputAttr->set_device_id(queue_device_id);
                invokeInputAttr->set_device_type(queue_device_type);
                invokeInputAttr->set_queue_id(1001);
                invokeInputAttr = invokeModelQueueAttrs.add_input_queues_attrs();
                invokeInputAttr->set_device_id(queue_device_id);
                invokeInputAttr->set_device_type(queue_device_type);
                invokeInputAttr->set_queue_id(1002);
                invokeInputAttr = invokeModelQueueAttrs.add_input_queues_attrs();
                invokeInputAttr->set_device_id(queue_device_id);
                invokeInputAttr->set_device_type(queue_device_type);
                invokeInputAttr->set_queue_id(1001);     
            }
            auto invokeOutputAttr = invokeModelQueueAttrs.add_output_queues_attrs();
            invokeOutputAttr->set_device_id(queue_device_id);
            invokeOutputAttr->set_device_type(queue_device_type);
            invokeOutputAttr->set_queue_id(invokeQueueId++);

            (*invokedModelMap)["modek_key"] = invokeModelQueueAttrs;
            delFileList.emplace_back(path);
        }
        std::string batchModelPath(g_udfModelPath + "with_invoked_model.proto");
        WriteProto(batchLoadModelReq, batchModelPath);
        delFileList.emplace_back(batchModelPath);
        return batchModelPath;
    }

    void CreateUdfModelWithReleasePkg(
        ff::udf::UdfModelDef &modelDef, const std::string &flowFuncName)
    {
        auto udfDef = modelDef.add_udf_def();
        udfDef->set_name(flowFuncName);
        udfDef->set_func_name(flowFuncName);
        udfDef->set_bin_name("libudf.so");
    }

    std::string CreateReleasePkgModel(int32_t modelNum, const std::string &udfModelPath)
    {
        uint32_t groupIdx = 0;
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        std::vector<std::string> modelList;
        modelList.reserve(modelNum);
        for (int32_t i = 0; i < modelNum; ++i) {
            ff::udf::UdfModelDef modelDef;
            std::string flowFuncName("flow_func_");
            flowFuncName.append(std::to_string(i));
            CreateUdfModelWithReleasePkg(modelDef, flowFuncName);
            std::string path(udfModelPath + flowFuncName + ".proto");
            WriteProto(modelDef, path);
            modelList.emplace_back(path);

            auto model = batchLoadModelReq.add_models();
            model->set_model_path(path);
            auto model_queues_attr = model->mutable_model_queues_attrs();
            auto input_queue_attr = model_queues_attr->add_input_queues_attrs();
            input_queue_attr->set_device_id(0);
            input_queue_attr->set_device_type(0);
            input_queue_attr->set_queue_id(groupIdx++);

            auto output_queue_attr = model_queues_attr->add_output_queues_attrs();
            output_queue_attr->set_device_id(0);
            output_queue_attr->set_device_type(0);
            output_queue_attr->set_queue_id(groupIdx++);
            delFileList.emplace_back(path);
            unlink((path + ".tar.gz").c_str());
            delFileList.emplace_back(path + ".tar.gz");
        }
        std::string batchModelPath(udfModelPath + "with_release_pkg.proto");
        WriteProto(batchLoadModelReq, batchModelPath);
        delFileList.emplace_back(batchModelPath);
        return batchModelPath;
    }

    std::string CreateModelWithReleasePkg(int32_t modelNum)
    {
        return CreateReleasePkgModel(modelNum, g_udfModelPath);
    }

    void WriteProto(google::protobuf::MessageLite &protoMsg, const std::string &path)
    {
        std::ofstream outStream;
        outStream.open(path.c_str(), std::ios::out | std::ios::trunc | std::ios::binary);
        protoMsg.SerializeToOstream(&outStream);
        outStream.close();
    }

    void CreateUdfModel(ff::udf::UdfModelDef &modelDef, const std::string &flowFuncName,
        const std::map<std::string, ff::udf::AttrValue> &attrMap, bool isBuiltIn = false,
        const std::vector<BufferConfigItem> &bufCfg = {}, bool stream_input = false)
    {
        auto udfDef = modelDef.add_udf_def();
        udfDef->set_name(flowFuncName);
        if (isBuiltIn) {
            udfDef->set_func_name("_BuiltIn_TimeBatch");
            udfDef->set_bin_name("libbuilt_in_flowfunc.so");
        } else {
            udfDef->set_func_name(flowFuncName);
            udfDef->set_bin_name(flowFuncName + ".so");
        }
        if (stream_input) {
            udfDef->add_stream_input_func_name(flowFuncName);
        }
        auto protoAttrs = udfDef->mutable_attrs();
        for (auto &attr : attrMap) {
            protoAttrs->insert({attr.first, attr.second});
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
    }
protected:
    std::vector<std::string> delFileList;
    bool backIsOnDevice_ = false;
};

TEST_F(FlowFuncModelUTest, normal)
{
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true);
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
        uint32_t cpuNum = 0U;
        bool isAttrGet = false;
        EXPECT_EQ(model->GetCpuNumFromAttr(cpuNum, isAttrGet), FLOW_FUNC_SUCCESS);
        EXPECT_EQ(isAttrGet, true);
        EXPECT_EQ(cpuNum, 2U);
        EXPECT_EQ(model->GetScope(), "world");
        EXPECT_EQ(model->GetEnableRaiseException(), true);
    }
}

TEST_F(FlowFuncModelUTest, normal_with_stream_input)
{
    std::string batchModelPath = CreateBatchModels(1, false, {}, "world", false, {}, true);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 1);
    EXPECT_FALSE(models[0]->GetFlowFuncName().empty());
    EXPECT_FALSE(models[0]->GetLibPath().empty());
    EXPECT_FALSE(models[0]->GetNodeAttrMap().empty());
    EXPECT_FALSE(models[0]->GetInputQueues().empty());
    EXPECT_FALSE(models[0]->GetOutputQueues().empty());
    EXPECT_FALSE(models[0]->GetStreamInputFuncNames().empty());
    EXPECT_EQ(models[0]->model_esched_process_priority_, kUserUnsetESchedPriority);
    EXPECT_EQ(models[0]->model_esched_event_priority_, kUserUnsetESchedPriority);
    uint32_t cpuNum = 0U;
    bool isAttrGet = false;
    EXPECT_EQ(models[0]->GetCpuNumFromAttr(cpuNum, isAttrGet), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(isAttrGet, true);
    EXPECT_EQ(cpuNum, 2U);
    EXPECT_EQ(models[0]->GetScope(), "world");
    EXPECT_EQ(models[0]->GetEnableRaiseException(), false);
}

TEST_F(FlowFuncModelUTest, normal_with_correct_buf_cfg)
{
    BufferConfigItem cfg0 = {2 * 1024 * 1024, 256, 8 * 1024, "normal"};
    BufferConfigItem cfg1 = {32 * 1024 * 1024, 8 * 1024, 8 * 1024 * 1024, "normal"};
    BufferConfigItem cfg2 = {2 * 1024 * 1024, 256, 8 * 1024, "huge"};
    BufferConfigItem cfg3 = {52 * 1024 * 1024, 8 * 1024, 50 * 1024 * 1024, "huge"};
    BufferConfigItem cfg4 = {66 * 1024 * 1024, 8 * 1024, 64 * 1024 * 1024, "huge"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0, cfg1, cfg2, cfg3, cfg4});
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
        uint32_t cpuNum = 0U;
        bool isAttrGet = false;
        EXPECT_EQ(model->GetCpuNumFromAttr(cpuNum, isAttrGet), FLOW_FUNC_SUCCESS);
        EXPECT_EQ(isAttrGet, true);
        EXPECT_EQ(cpuNum, 2U);
        EXPECT_EQ(model->GetScope(), "world");
        EXPECT_EQ(model->GetEnableRaiseException(), true);
    }
    std::vector<BufferConfigItem> bufCfg = GlobalConfig::Instance().GetBufCfg();
    EXPECT_EQ(bufCfg.size(), 5);
    EXPECT_EQ(bufCfg[0].total_size, cfg0.total_size);
    EXPECT_EQ(bufCfg[1].blk_size, cfg1.blk_size);
    EXPECT_EQ(bufCfg[2].max_buf_size, cfg2.max_buf_size);
    EXPECT_EQ(bufCfg[3].page_type, cfg3.page_type);
    EXPECT_EQ(bufCfg[4].total_size, cfg4.total_size);
    GlobalConfig::Instance().SetBufCfg({});
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_size_zero)
{
    // 配置中size有0值
    BufferConfigItem cfg0 = {2 * 1024 * 1024, 0, 8 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_total_blk_err)
{
    // 配置中size有0值
    BufferConfigItem cfg0 = {2 * 1024 * 1024 + 4 * 1024, 8 * 1024, 16 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_total_error)
{
    // totalSize小于maxBufferSize
    BufferConfigItem cfg0 = {2 * 1024 * 1024, 256, 8 * 1024 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_normal_not_sorted)
{
    // 配置项没有按照totalSize排序
    BufferConfigItem cfg0 = {64 * 1024 * 1024, 256, 8 * 1024 * 1024, "normal"};
    BufferConfigItem cfg1 = {32 * 1024 * 1024, 8 * 1024, 4 * 1024 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0, cfg1});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_normal_total_error)
{
    // normal类型totalSize不是4K的倍数
    BufferConfigItem cfg0 = {2 * 1024, 256, 256, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_huge_not_sorted)
{
    // huge类型没有按照totalSize排序
    BufferConfigItem cfg0 = {64 * 1024 * 1024, 256, 8 * 1024, "normal"};
    BufferConfigItem cfg1 = {64 * 1024 * 1024, 256, 8 * 1024 * 1024, "huge"};
    BufferConfigItem cfg2 = {32 * 1024 * 1024, 8 * 1024, 4 * 1024 * 1024, "huge"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0, cfg1, cfg2});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_huge_total_error)
{
    // huge类型totalsize不是2M的倍数
    BufferConfigItem cfg0 = {64 * 1024 * 1024, 256, 8 * 1024, "normal"};
    BufferConfigItem cfg1 = {1 * 1024 * 1024, 256, 8 * 1024, "huge"};
    BufferConfigItem cfg2 = {32 * 1024 * 1024, 8 * 1024, 8 * 1024 * 1024, "huge"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0, cfg1, cfg2});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_type_invalid)
{
    // pageType不在有效范围内
    BufferConfigItem cfg0 = {64 * 1024 * 1024, 256, 8 * 1024, "dvpp"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_blk_error)
{
    // blksize不是2^n
    BufferConfigItem cfg0 = {64 * 1024 * 1024, 258, 8 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, normal_with_incorrect_buf_cfg_blk_over_limit)
{
    // blksize超过2M
    BufferConfigItem cfg0 = {64 * 1024 * 1024, 4 * 1024 * 1024, 8 * 1024 * 1024, "normal"};
    std::string batchModelPath = CreateBatchModels(2, false, {}, "world", true, {cfg0});
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, with_invoked_models)
{
    int32_t queueDeviceId = GlobalConfig::Instance().GetDeviceId();
    int32_t queueDeviceType = Common::kDeviceTypeCpu;
    std::string withInvokedModelPath = CreateModelWithInvokedModel(2, queueDeviceId, queueDeviceType);
    auto models = FlowFuncModel::ParseModels(withInvokedModelPath);
    EXPECT_EQ(models.size(), 2);
    for (auto &model : models) {
        EXPECT_FALSE(model->GetFlowFuncName().empty());
        EXPECT_FALSE(model->GetLibPath().empty());
        EXPECT_FALSE(model->GetNodeAttrMap().empty());
        EXPECT_FALSE(model->GetInputQueues().empty());
        for (const auto &input : model->GetInputQueues()) {
            EXPECT_EQ(input.device_id, queueDeviceId);
            EXPECT_EQ(input.device_type, queueDeviceType);
            EXPECT_FALSE(input.is_proxy_queue);
        }
        EXPECT_FALSE(model->GetOutputQueues().empty());
        for (const auto &output : model->GetOutputQueues()) {
            EXPECT_EQ(output.device_id, queueDeviceId);
            EXPECT_EQ(output.device_type, queueDeviceType);
            EXPECT_FALSE(output.is_proxy_queue);
        }
        EXPECT_EQ(model->model_esched_process_priority_, kUserUnsetESchedPriority);
        EXPECT_EQ(model->model_esched_event_priority_, kUserUnsetESchedPriority);
        EXPECT_FALSE(model->GetInvokedModelQueueInfos().empty());
        for (const auto &invokeModelQueueInfo : model->GetInvokedModelQueueInfos()) {
            for (const auto &feedQueue : invokeModelQueueInfo.second.feed_queue_infos) {
                EXPECT_EQ(feedQueue.device_id, queueDeviceId);
                EXPECT_EQ(feedQueue.device_type, queueDeviceType);
                EXPECT_FALSE(feedQueue.is_proxy_queue);
            }
            for (const auto &fetchQueue : invokeModelQueueInfo.second.fetch_queue_infos) {
                EXPECT_EQ(fetchQueue.device_id, queueDeviceId);
                EXPECT_EQ(fetchQueue.device_type, queueDeviceType);
                EXPECT_FALSE(fetchQueue.is_proxy_queue);
            }
        }
        EXPECT_EQ(model->GetScope(), "");
        EXPECT_EQ(model->GetEnableRaiseException(), false);
    }
}

TEST_F(FlowFuncModelUTest, with_invoked_models_duplicate_feed_queues)
{
    int32_t queueDeviceId = GlobalConfig::Instance().GetDeviceId();
    int32_t queueDeviceType = Common::kDeviceTypeCpu;
    std::string withInvokedModelPath = CreateModelWithInvokedModel(1, queueDeviceId, queueDeviceType, true);
    auto models = FlowFuncModel::ParseModels(withInvokedModelPath);
    EXPECT_EQ(models.size(), 1);
    for (auto &model : models) {
        EXPECT_FALSE(model->GetFlowFuncName().empty());
        EXPECT_FALSE(model->GetLibPath().empty());
        EXPECT_FALSE(model->GetNodeAttrMap().empty());
        EXPECT_FALSE(model->GetInputQueues().empty());
        for (const auto &input : model->GetInputQueues()) {
            EXPECT_EQ(input.device_id, queueDeviceId);
            EXPECT_EQ(input.device_type, queueDeviceType);
            EXPECT_FALSE(input.is_proxy_queue);
        }
        EXPECT_FALSE(model->GetOutputQueues().empty());
        for (const auto &output : model->GetOutputQueues()) {
            EXPECT_EQ(output.device_id, queueDeviceId);
            EXPECT_EQ(output.device_type, queueDeviceType);
            EXPECT_FALSE(output.is_proxy_queue);
        }
        EXPECT_EQ(model->model_esched_process_priority_, kUserUnsetESchedPriority);
        EXPECT_EQ(model->model_esched_event_priority_, kUserUnsetESchedPriority);
        EXPECT_FALSE(model->GetInvokedModelQueueInfos().empty());
        for (const auto &invokeModelQueueInfo : model->GetInvokedModelQueueInfos()) {
            EXPECT_EQ(invokeModelQueueInfo.second.feed_queue_infos.size(), 2);
        }
    }
}

TEST_F(FlowFuncModelUTest, invalid_as_device_use_cpu_queue)
{
    GlobalConfig::Instance().on_device_ = true;
    int32_t currentDeviceId = GlobalConfig::Instance().GetDeviceId();
    int32_t queueDeviceId = 4;
    int32_t queueDeviceType = Common::kDeviceTypeCpu;
    std::string withInvokedModelPath = CreateModelWithInvokedModel(2, queueDeviceId, queueDeviceType);
    auto models = FlowFuncModel::ParseModels(withInvokedModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, with_invoked_models_on_device)
{
    GlobalConfig::Instance().on_device_ = true;
    int32_t currentDeviceId = GlobalConfig::Instance().GetDeviceId();
    int32_t queueDeviceId = 4;
    int32_t queueDeviceType = Common::kDeviceTypeNpu;
    std::string withInvokedModelPath = CreateModelWithInvokedModel(2, queueDeviceId, queueDeviceType);
    auto models = FlowFuncModel::ParseModels(withInvokedModelPath);
    EXPECT_EQ(models.size(), 2);
    for (auto &model : models) {
        EXPECT_FALSE(model->GetFlowFuncName().empty());
        EXPECT_FALSE(model->GetLibPath().empty());
        EXPECT_FALSE(model->GetNodeAttrMap().empty());
        EXPECT_FALSE(model->GetInputQueues().empty());
        for (const auto &input : model->GetInputQueues()) {
            EXPECT_EQ(input.device_id, currentDeviceId);
            EXPECT_EQ(input.device_type, queueDeviceType);
            EXPECT_FALSE(input.is_proxy_queue);
        }
        EXPECT_FALSE(model->GetOutputQueues().empty());
        for (const auto &output : model->GetOutputQueues()) {
            EXPECT_EQ(output.device_id, currentDeviceId);
            EXPECT_EQ(output.device_type, queueDeviceType);
            EXPECT_FALSE(output.is_proxy_queue);
        }
        EXPECT_EQ(model->model_esched_process_priority_, kUserUnsetESchedPriority);
        EXPECT_EQ(model->model_esched_event_priority_, kUserUnsetESchedPriority);
        EXPECT_FALSE(model->GetInvokedModelQueueInfos().empty());
        for (const auto &invokeModelQueueInfo : model->GetInvokedModelQueueInfos()) {
            for (const auto &feedQueue : invokeModelQueueInfo.second.feed_queue_infos) {
                EXPECT_EQ(feedQueue.device_id, currentDeviceId);
                EXPECT_EQ(feedQueue.device_type, queueDeviceType);
                EXPECT_FALSE(feedQueue.is_proxy_queue);
            }
            for (const auto &fetchQueue : invokeModelQueueInfo.second.fetch_queue_infos) {
                EXPECT_EQ(fetchQueue.device_id, currentDeviceId);
                EXPECT_EQ(fetchQueue.device_type, queueDeviceType);
                EXPECT_FALSE(fetchQueue.is_proxy_queue);
            }
        }
    }
}

TEST_F(FlowFuncModelUTest, with_invoked_models_with_proxy)
{
    int32_t queueDeviceId = 2;
    int32_t queueDeviceType = Common::kDeviceTypeNpu;
    std::string withInvokedModelPath = CreateModelWithInvokedModel(2, queueDeviceId, queueDeviceType);
    auto models = FlowFuncModel::ParseModels(withInvokedModelPath);
    EXPECT_EQ(models.size(), 2);
    for (auto &model : models) {
        EXPECT_FALSE(model->GetFlowFuncName().empty());
        EXPECT_FALSE(model->GetLibPath().empty());
        EXPECT_FALSE(model->GetNodeAttrMap().empty());
        EXPECT_FALSE(model->GetInputQueues().empty());
        for (const auto &input : model->GetInputQueues()) {
            EXPECT_EQ(input.device_id, queueDeviceId);
            EXPECT_EQ(input.device_type, queueDeviceType);
            EXPECT_TRUE(input.is_proxy_queue);
        }
        EXPECT_FALSE(model->GetOutputQueues().empty());
        for (const auto &output : model->GetOutputQueues()) {
            EXPECT_EQ(output.device_id, queueDeviceId);
            EXPECT_EQ(output.device_type, queueDeviceType);
            EXPECT_TRUE(output.is_proxy_queue);
        }
        EXPECT_EQ(model->model_esched_process_priority_, kUserUnsetESchedPriority);
        EXPECT_EQ(model->model_esched_event_priority_, kUserUnsetESchedPriority);
        EXPECT_FALSE(model->GetInvokedModelQueueInfos().empty());
        for (const auto &invokeModelQueueInfo : model->GetInvokedModelQueueInfos()) {
            for (const auto &feedQueue : invokeModelQueueInfo.second.feed_queue_infos) {
                EXPECT_EQ(feedQueue.device_id, queueDeviceId);
                EXPECT_EQ(feedQueue.device_type, queueDeviceType);
                EXPECT_TRUE(feedQueue.is_proxy_queue);
            }
            for (const auto &fetchQueue : invokeModelQueueInfo.second.fetch_queue_infos) {
                EXPECT_EQ(fetchQueue.device_id, queueDeviceId);
                EXPECT_EQ(fetchQueue.device_type, queueDeviceType);
                EXPECT_TRUE(fetchQueue.is_proxy_queue);
            }
        }
    }
}

TEST_F(FlowFuncModelUTest, with_release_pkg)
{
    std::string withReleasePkgModelPath = CreateModelWithReleasePkg(1);
    auto models = FlowFuncModel::ParseModels(withReleasePkgModelPath);
    EXPECT_EQ(models.size(), 1);
    EXPECT_EQ(models[0]->GetWorkPath(), "./udf_models/flow_func_0.proto_dir");
    EXPECT_FALSE(models[0]->GetFlowFuncName().empty());
    EXPECT_EQ(models[0]->GetLibPath(), "./udf_models/flow_func_0.proto_dir/libudf.so");
    EXPECT_FALSE(models[0]->GetInputQueues().empty());
    EXPECT_FALSE(models[0]->GetOutputQueues().empty());
}

TEST_F(FlowFuncModelUTest, normal_built_in)
{
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateBatchModels(2, true, attrs);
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
    }
}

TEST_F(FlowFuncModelUTest, test_from_main)
{
    std::string batchModelPath = CreateBatchModels(1);

    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramReqQueueId[] = "--req_queue_id=100";
    char paramRspQueueId[] = "--rsp_queue_id=101";
    char paramGrpNameOk[] = "--group_name=Grp1";
    char paramLoadPathOk[1024] = "--load_path=";
    strcat(paramLoadPathOk, batchModelPath.c_str());

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk,
                    paramGrpNameOk, paramReqQueueId, paramRspQueueId};
    int32_t argc = 6;
    MOCKER(halQueueDeQueue).defaults().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_EQ(ret, 0);
}

TEST_F(FlowFuncModelUTest, file_not_exit)
{
    auto models = FlowFuncModel::ParseModels("./not_exit_path");
    EXPECT_TRUE(models.empty());
}

TEST_F(FlowFuncModelUTest, parse_process_priority_failed)
{
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = std::to_string(INT64_MAX);
    attrs["_eschedEventPriority"] = "2";
    std::string batchModelPath = CreateBatchModels(2, false, attrs);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, parse_event_priority_failed)
{
    std::map<std::string, std::string> attrs;
    attrs["_eschedProcessPriority"] = "0";
    attrs["_eschedEventPriority"] = "afdasdfa;lk";
    std::string batchModelPath = CreateBatchModels(2, false, attrs);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, visible_device_enable_success)
{
    std::map<std::string, ff::udf::AttrValue> attrMap;
    ff::udf::AttrValue visibleAttr;
    visibleAttr.set_b(true);
    attrMap["_dflow_visible_device_enable"] = visibleAttr;
    std::string batchModelPath = CreateBatchModelsWithAttr(2, attrMap, true);
    auto phyDeviceIdBk = GlobalConfig::Instance().GetPhyDeviceId();
    GlobalConfig::Instance().SetPhyDeviceId(0);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 2);
    auto visibleDevices = getenv("ASCEND_RT_VISIBLE_DEVICES");
    EXPECT_NE(visibleDevices, nullptr);
    unsetenv("ASCEND_RT_VISIBLE_DEVICES");
    GlobalConfig::Instance().SetPhyDeviceId(phyDeviceIdBk);
}

TEST_F(FlowFuncModelUTest, visible_device_enable_failed)
{
    std::map<std::string, ff::udf::AttrValue> attrMap;
    ff::udf::AttrValue visibleAttr;
    visibleAttr.set_b(true);
    attrMap["_dflow_visible_device_enable"] = visibleAttr;
    std::string batchModelPath = CreateBatchModelsWithAttr(2, attrMap, true);
    // not support -1
    auto phyDeviceIdBk = GlobalConfig::Instance().GetPhyDeviceId();
    GlobalConfig::Instance().SetPhyDeviceId(-1);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);

    // invalid type
    visibleAttr.set_s("true");
    attrMap["_dflow_visible_device_enable"] = visibleAttr;
    batchModelPath = CreateBatchModelsWithAttr(2, attrMap, true);
    models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
    GlobalConfig::Instance().SetPhyDeviceId(phyDeviceIdBk);
}

TEST_F(FlowFuncModelUTest, set_data_flow_scope_failed)
{
    std::map<std::string, ff::udf::AttrValue> attrMap;
    ff::udf::AttrValue visibleAttr;

    // invalid type
    visibleAttr.set_b(true);
    attrMap["_dflow_data_flow_scope"] = visibleAttr;
    std::string batchModelPath = CreateBatchModelsWithAttr(2, attrMap, true);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}

TEST_F(FlowFuncModelUTest, set_data_flow_invoked_scopes_failed)
{
    std::map<std::string, ff::udf::AttrValue> attrMap;
    ff::udf::AttrValue visibleAttr;

    // invalid type
    visibleAttr.set_s("scope");
    attrMap["_dflow_data_flow_invoked_scopes"] = visibleAttr;
    std::string batchModelPath = CreateBatchModelsWithAttr(2, attrMap, true);
    auto models = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(models.size(), 0);
}
}